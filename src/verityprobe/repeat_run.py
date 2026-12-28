"""Bound the optional repeat to the same endpoint and report it separately."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from verityprobe import repeat_check
from verityprobe.models import FingerprintProfile, LLMResponse, VerificationReport
from verityprobe.providers import ReferenceSettingsError

COUNTERS = ("total_calls", "prompt_tokens", "completion_tokens", "error_count", "empty_count")


class EndRepeat(Exception):
    """A failed observation ends this supplemental round, retaining the first report."""


@dataclass
class Observation:
    ids: set[str] = field(default_factory=set)
    repeated: bool = False
    settings: dict = field(default_factory=dict)
    changed: bool = False
    deltas: dict[str, int] | None = None
    totals: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))

    def record(self, reply: LLMResponse, settings: dict) -> None:
        if settings != self.settings:
            self.changed = True
        if reply.response_id:
            if reply.response_id in self.ids:
                self.repeated = True
            self.ids.add(reply.response_id)
        if self.deltas is None:
            return
        self.totals["total_calls"] += 1
        self.totals["prompt_tokens"] += reply.prompt_tokens or 0
        self.totals["completion_tokens"] += reply.completion_tokens or 0
        if reply.raw_error or reply.truncated:
            self.totals["error_count"] += 1
            raise EndRepeat("quality")
        if not reply.text.strip():
            self.totals["empty_count"] += 1
            raise EndRepeat("quality")
        if self.changed:
            raise EndRepeat("settings")
        if self.repeated:
            raise EndRepeat("replay")


def require_claim(profiles: list[FingerprintProfile], name: str, provider: str) -> None:
    refs = [r for r in profiles if r.model_id.casefold() == name.strip().casefold()]
    if (
        len(refs) != 1
        or refs[0].family not in ("openai", "google")
        or provider not in ("openai", "openai_compat", "gemini")
        or (provider == "gemini" and refs[0].family != "google")
    ):
        raise ReferenceSettingsError(
            "双轮复核只支持 V3 中的 GPT 或 Gemini 声明，请核对型号与协议。"
        )


def _finish(report: VerificationReport, reason: str, extra: Observation, started: float) -> None:
    n = extra.totals["total_calls"]
    stats = report.probe_stats
    info = report.reference_info
    info["repeat_check"] = {
        "reason": reason,
        "extra_calls": n,
        "original_verdict": report.verdict,
        "triggered": reason == "replicated",
        "limit": repeat_check.EXTRA,
    }
    stats["duration_s"] = round(time.perf_counter() - started, 2)
    if not n:
        return
    stats["repeat_usage"] = dict(extra.totals)
    for k, v in extra.totals.items():
        stats[k] = stats.get(k, 0) + v
    if reason == "replicated":
        report.verdict = "FAKE_SPOOFED"
        report.confidence = 0.0
        report.composite_similarity = None
        report.summary_zh = (
            "疑似整体替换。两轮各 180 条短答均偏离全部 12 份签名参考，两轮的 12 项分词增量完全一致，"
            "且与参考库有明显差异。推理设置不同，无法给出可比相似度或确认实际型号。"
            "请排查协议转换、固定模板和计量规则，并用原生协议对齐设置核验。"
        )
        report.summary_en = (
            "Possible whole-model substitution. Both sets of 180 short answers differed from all 12 signed references."
            " All 12 token deltas matched across rounds and diverged from the library. Reasoning settings differ."
            " No comparable score or identity is available. Check protocol conversion, prompt templates and metering,"
            " then verify using the native protocol and matching settings."
        )
    else:
        report.summary_zh += " 第二轮未能确认相同偏移，保留证据不足。"
        report.summary_en += (
            " The second round did not corroborate the shift. The result remains inconclusive."
        )
    report.summary_zh += f" 本次追加 {n} 次探针。"
    report.summary_en += f" This scan used {n} additional probes."


async def run(engine, endpoint, report, first, stats, refs, observer, callback, started):
    """The first screen controls cost. A second failure never promotes a verdict."""
    extra = Observation(
        ids=observer.ids, deltas=first.tokenizer.deltas.copy(), settings=first.sampling_settings
    )
    lead = report.reference_info.get("settings_review", {})
    if (
        report.mode != "registry"
        or report.verdict != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or lead.get("reason") not in ("priority", "unconfirmed")
        or report.identification is None
        or report.identification.level != "unknown"
        or report.identification.model_id is not None
    ):
        reason = "not_needed"
    elif observer.repeated:
        reason = "replay"
    elif observer.changed or first.sampling_settings != engine.client.sampling_settings(endpoint):
        reason = "settings"
    else:
        reason = await asyncio.to_thread(repeat_check.screen, first, stats, refs, first=True)
    if reason == "eligible":
        with engine.client.repeat_settings(endpoint) as repeat:
            if engine.client.sampling_settings(repeat) != first.sampling_settings:
                reason = "settings"
            else:
                try:
                    second, seen = await engine.collect_fingerprint(
                        repeat,
                        depth="standard",
                        label="双轮复核",
                        progress_cb=callback,
                        progress_offset=203,
                        progress_total_override=203 + repeat_check.EXTRA,
                        observation=extra,
                    )
                except EndRepeat as error:
                    reason = str(error)
                else:
                    if extra.totals["total_calls"] != repeat_check.EXTRA:
                        reason = "quality"
                    else:
                        reason = await asyncio.to_thread(
                            repeat_check.compare, first, second, seen, refs
                        )
    _finish(report, reason, extra, started)
    if callback:
        total = report.probe_stats["total_calls"]
        callback(
            {"stage": "single_token", "done": total, "total": total, "message": "双轮复核流程结束"}
        )
