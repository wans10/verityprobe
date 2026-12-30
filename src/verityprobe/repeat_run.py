"""Bound the optional repeat to the same endpoint and report it separately."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from verityprobe import repeat_check
from verityprobe.models import FingerprintProfile, LLMResponse, VerificationReport
from verityprobe.providers import ReferenceSettingsError

COUNTERS = ("total_calls", "prompt_tokens", "completion_tokens", "error_count", "empty_count")


# A false match could authorize a billable round. Keep this set small and
# prompt-specific. These expressions are never treated as valid short answers.
_COMPOUNDS = {
    "animal_en": frozenset(
        [
            "red panda",
            "giant panda",
            "polar bear",
            "brown bear",
            "black bear",
            "grizzly bear",
            "snow leopard",
            "arctic fox",
            "red fox",
            "giant anteater",
            "african elephant",
            "blue whale",
            "killer whale",
            "humpback whale",
            "sea otter",
            "sea lion",
            "sea turtle",
            "whale shark",
            "great white shark",
            "bald eagle",
            "golden eagle",
            "monarch butterfly",
            "praying mantis",
            "guinea pig",
            "emperor penguin",
            "king cobra",
            "komodo dragon",
            "flying squirrel",
            "mountain lion",
            "honey badger",
            "tasmanian devil",
        ]
    ),
    "fruit_en": frozenset(
        [
            "dragon fruit",
            "passion fruit",
            "star fruit",
            "kiwi fruit",
            "jack fruit",
            "blood orange",
            "mandarin orange",
            "custard apple",
            "green apple",
            "red apple",
            "prickly pear",
            "honeydew melon",
            "grape fruit",
            "asian pear",
            "water melon",
            "sugar apple",
        ]
    ),
    "color_en": frozenset(
        [
            "sky blue",
            "navy blue",
            "royal blue",
            "light blue",
            "dark blue",
            "baby blue",
            "deep blue",
            "ocean blue",
            "midnight blue",
            "light sky blue",
            "forest green",
            "olive green",
            "lime green",
            "mint green",
            "emerald green",
            "sea green",
            "dark green",
            "light green",
            "hot pink",
            "light pink",
            "deep red",
            "dark red",
            "bright red",
            "golden yellow",
            "burnt orange",
            "dark purple",
            "light purple",
            "rose gold",
            "light gray",
            "light grey",
        ]
    ),
}


class EndRepeat(Exception):
    """A failed observation ends this supplemental round, retaining the first report."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(reason)
        self.detail = detail


@dataclass
class Observation:
    ids: set[str] = field(default_factory=set)
    repeated: bool = False
    missing_id: bool = False
    compound_prompt: str | None = None
    review_one_missing: bool = False
    settings: dict = field(default_factory=dict)
    changed: bool = False
    deltas: dict[str, int] | None = None
    short_rejections: dict[str, dict[str, int]] = field(default_factory=dict)
    totals: dict[str, int] = field(default_factory=lambda: dict.fromkeys(COUNTERS, 0))

    def check_format(self, key: str, raw: str) -> None:
        """Record only the matching prompt ID, never the rejected phrase."""
        if raw.isascii() and raw.strip(" \t").lower() in _COMPOUNDS.get(key, ()):
            self.compound_prompt = key

    def reject(self, key: str, reason: str) -> bool:
        """Keep the first rejected draw if a second one forces an early stop."""
        allow = (
            self.review_one_missing
            and self.compound_prompt == key
            and not self.missing_id
            and not self.short_rejections
            and reason == "multiple_words"
            and key in repeat_check.OPEN_WORDS
        )
        counts = self.short_rejections.setdefault(key, {})
        counts[reason] = counts.get(reason, 0) + 1
        return allow

    def record(self, reply: LLMResponse, settings: dict) -> None:
        if settings != self.settings:
            self.changed = True
        rid = reply.response_id
        # Distinct receipts are necessary, but cannot prove independence.
        if not rid or not rid.isprintable() or " " in rid:
            self.missing_id = True
        elif rid in self.ids:
            self.repeated = True
        else:
            self.ids.add(rid)
        if self.deltas is None:
            return
        self.totals["total_calls"] += 1
        self.totals["prompt_tokens"] += reply.prompt_tokens or 0
        self.totals["completion_tokens"] += reply.completion_tokens or 0
        if reply.raw_error or reply.truncated:
            self.totals["error_count"] += 1
            raise EndRepeat("quality", "truncated" if reply.truncated else "request_error")
        if not reply.text.strip():
            self.totals["empty_count"] += 1
            raise EndRepeat("quality", "empty")
        if self.changed:
            raise EndRepeat("settings")
        if self.repeated:
            raise EndRepeat("replay")
        if self.missing_id:
            raise EndRepeat("quality", "missing_id")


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
    if extra.short_rejections:
        stats["repeat_usage"]["short_rejections"] = extra.short_rejections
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
    elif reason == "partial_retest":
        report.composite_similarity = None
        report.summary_zh += " 排除缺答题后，两轮各 170 条短答仍偏离参考。证据不足，建议对齐设置另行复测，可能产生费用。"
        report.summary_en += (
            " Both sets of 170 retained answers still differ from the references."
            " Evidence is inconclusive. A separate retest with aligned settings may incur charges."
        )
    else:
        report.summary_zh += " 双轮证据未达到换模告警条件，保留证据不足。"
        report.summary_en += (
            " The repeat check did not meet the warning criteria. The result remains inconclusive."
        )
    report.summary_zh += f" 本次追加 {n} 次探针。"
    report.summary_en += f" This scan used {n} additional probes."


async def run(engine, endpoint, report, first, stats, refs, observer, callback, started):
    """The first screen controls cost. A second failure never promotes a verdict."""
    lead = report.reference_info.get("settings_review", {})
    enabled = observer.review_one_missing
    missing = repeat_check.missing_prompt(stats) if enabled else None
    extra = Observation(
        ids=observer.ids,
        deltas=first.tokenizer.deltas.copy(),
        settings=first.sampling_settings,
        review_one_missing=enabled and missing is None,
    )
    diagnostic: dict = {}
    if (
        report.mode != "registry"
        or report.verdict != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or (missing is None and lead.get("reason") not in ("priority", "unconfirmed"))
        or (
            missing is not None
            and (observer.compound_prompt != missing or not repeat_check.partial_candidate(report))
        )
        or report.identification is None
        or report.identification.level != "unknown"
        or report.identification.model_id is not None
    ):
        reason = "not_needed"
    elif observer.repeated:
        reason = "replay"
    elif observer.missing_id or len(observer.ids) != 203:
        reason = "quality"
        diagnostic["detail"] = "first_missing_id"
    elif observer.changed or first.sampling_settings != engine.client.sampling_settings(endpoint):
        reason = "settings"
    elif missing:
        reason = await asyncio.to_thread(
            repeat_check.retained_screen, first, stats, refs, missing, first=True
        )
    else:
        reason = await asyncio.to_thread(repeat_check.screen, first, stats, refs, first=True)
    valid = stats.get("usable_answers")
    if (
        reason == "not_needed"
        and report.verdict == "INCONCLUSIVE"
        and type(valid) is int
        and 0 <= valid < 180
    ):
        diagnostic["detail"] = "first_incomplete"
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
                    if error.detail:
                        diagnostic["detail"] = error.detail
                else:
                    if extra.totals["total_calls"] != repeat_check.EXTRA:
                        reason = "quality"
                    elif extra.missing_id or len(extra.ids) != 203 + repeat_check.EXTRA:
                        reason = "quality"
                        diagnostic["detail"] = "missing_id"
                    elif missing or extra.short_rejections or seen.get("short_rejections"):
                        gap = missing or repeat_check.missing_prompt(seen)
                        if not enabled or not gap or (not missing and extra.compound_prompt != gap):
                            reason = "quality"
                        else:
                            reason = await asyncio.to_thread(
                                repeat_check.retained_review, first, second, stats, seen, refs
                            )
                            if reason == "partial_retest":
                                diagnostic.update(
                                    omitted_probe=gap,
                                    missing_round=1 if missing else 2,
                                    retained_prompts=17,
                                    paired_answers=170,
                                )
                    else:
                        reason = await asyncio.to_thread(
                            repeat_check.compare, first, second, seen, refs, diagnostic=diagnostic
                        )
                        if (
                            reason == "margin"
                            and diagnostic.get("review") == "aligned_retest"
                            and lead.get("reason") == "priority"
                            and lead.get("corroboration") == "supported"
                        ):
                            confirmed = await asyncio.to_thread(
                                repeat_check.control_support, first, second, refs
                            )
                            diagnostic["control_check"] = (
                                "supported" if confirmed else "unconfirmed"
                            )
                    if seen.get("short_rejections"):
                        extra.short_rejections = seen["short_rejections"]
    _finish(report, reason, extra, started)
    if observer.review_one_missing:
        report.reference_info["repeat_check"]["review_one_missing"] = True
    if diagnostic:
        report.reference_info["repeat_check"].update(diagnostic)
    if callback:
        total = report.probe_stats["total_calls"]
        callback(
            {"stage": "single_token", "done": total, "total": total, "message": "双轮复核流程结束"}
        )
