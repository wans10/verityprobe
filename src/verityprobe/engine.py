"""Core orchestration engine for collecting, enrolling, verifying, and identifying models."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Callable, Coroutine
from contextlib import nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TypeVar

from verityprobe import native_usage, reasoning, repeat_run, single_pass
from verityprobe.answer_review import attach_answer_review
from verityprobe.bursts import Rounds, burst_test
from verityprobe.coded import CodedRow, align, coded, signed_version
from verityprobe.config import find_secret_value, infer_family_from_model_name, sanitize_payload
from verityprobe.count_conflict import attach_count_conflict
from verityprobe.cross_provider import _original_panel, attach_cross_provider
from verityprobe.direct_substitution import attach_direct_substitution
from verityprobe.directional_shift import attach_directional_shift
from verityprobe.family_hint import with_family_hint
from verityprobe.family_review import attach_family_review, metering_review
from verityprobe.fixed_contrast import attach_fixed_contrast
from verityprobe.models import (
    PROBE_PACK_VERSION,
    EndpointConfig,
    FingerprintProfile,
    HardProbeProfile,
    HardProbeResult,
    IdentificationDecision,
    LayerScore,
    LLMResponse,
    ModelFamily,
    OutputExclusion,
    ScanDepth,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
    VerificationReport,
)
from verityprobe.pair_coverage import describe_overlap, reference_overlap
from verityprobe.pair_id import pair_candidate, pair_summary, select_pair
from verityprobe.pair_review import attach_pair_consistency, attach_pair_review
from verityprobe.probes.behavior_checks import check_behavior, exclusion_reason
from verityprobe.probes.behavioral import (
    BEHAVIORAL_PROBES,
    extract_protocol_dna,
    extract_stylometry_features,
)
from verityprobe.probes.hard_probes import evaluate_hard_probe, get_hard_probes_for_depth
from verityprobe.probes.single_token import (
    PROBE_BY_ID,
    get_probes_for_depth,
    is_service_message,
    parse_single_token_answer,
)
from verityprobe.probes.tokenizer import (
    BASELINE_PROMPT,
    TOKENIZER_PAYLOADS,
    build_tokenizer_prompt,
    compute_local_tiktoken_profile,
)
from verityprobe.profile_health import profile_health
from verityprobe.prompt_shift import attach_prompt_shift
from verityprobe.providers import (
    DIRECT_LONG_LIMIT,
    MOCK_PERSONAS,
    MockLLMBackend,
    ReferenceSettingsError,
    UnifiedLLMClient,
    initial_capabilities,
    reference_controls,
)
from verityprobe.registry import FingerprintRegistry, enrollment_id
from verityprobe.retest_contrast import attach_retest_contrast
from verityprobe.routing import (
    FOLLOWUP_LIMIT,
    FOLLOWUP_REPEATS,
    Answers,
    ContrastError,
    confirm_routing,
    family_counts,
    followup_probes,
    historical_answers,
    pooled_history_check,
    precision_note,
    recorded_decoding,
    registry_precision,
    routing_test,
    select_contrast,
    within_scan_drift,
)
from verityprobe.schedule import MAX_SPLIT_DELAY, SplitSchedule, reference_guard, window_quality
from verityprobe.settings_review import attach_settings_review
from verityprobe.sibling import identification_comparison, sibling_check
from verityprobe.sibling_retest import attach_sibling_retest, sibling_retest
from verityprobe.stats import (
    assess_identification,
    compare_hard_probe_profiles,
    compare_single_token_profiles,
    compare_stylometry_profiles,
    compare_tokenizer_profiles,
    compute_api_tail_audit,
    compute_self_split_half_jsd,
    fuse_verification_verdict,
    rank_candidate_models,
    registry_permutations,
    sampling_settings_differ,
    select_references,
)
from verityprobe.task_coverage import MIN_BEHAVIOR, MIN_HARD, task_coverage
from verityprobe.task_routing import TaskObservations, attach_task_routing, task_routing
from verityprobe.within_provider import attach_retest_detail, attach_within_provider

ProgressCallback = Callable[[dict[str, Any]], None]
_T = TypeVar("_T")


# Forward fatal errors across directly awaited probe groups (both sides of
# live A/B). A detached task may inherit a context but must not stop its creator.
_Stop = Callable[[BaseException, asyncio.Task[Any] | None], None]
_parent_stop: ContextVar[tuple[asyncio.Task[Any] | None, _Stop] | None] = ContextVar(
    "verityprobe_parent_stop", default=None
)


async def _gather(*jobs: Coroutine[Any, Any, _T]) -> list[_T]:
    """Drain all siblings before propagating a failed or cancelled probe.

    Plain gather leaves its siblings running on an exception. Apply this at
    both levels so neither queued probes nor a peer at a barrier outlive a scan.
    """
    # Cancel from the failing child. By the time gather wakes the parent,
    # a released semaphore can already have admitted queued HTTP calls.
    pending = dict(enumerate(jobs))
    tasks: list[asyncio.Task[_T]] = []
    failure: BaseException | None = None

    parent = asyncio.current_task()
    outer = _parent_stop.get()

    def stop(exc: BaseException, source: asyncio.Task[Any] | None) -> None:
        nonlocal failure
        if failure is not None:
            return
        failure = exc
        for sibling in tasks:
            if sibling is not source and not sibling.done() and not sibling.cancelling():
                sibling.cancel()
        if outer is not None and outer[0] is parent:
            outer[1](exc, parent)

    async def run(index: int) -> _T:
        if failure is not None:
            raise asyncio.CancelledError
        current = asyncio.current_task()
        token = _parent_stop.set((current, stop))
        try:
            return await pending.pop(index)
        except BaseException as exc:
            stop(exc, current)
            raise
        finally:
            _parent_stop.reset(token)

    try:
        for index in range(len(jobs)):
            tasks.append(asyncio.create_task(run(index)))
        return await asyncio.gather(*tasks)
    except BaseException as exc:
        for task in tasks:
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # A sibling's cancellation callback can arrive before the root error.
        if failure is not None and isinstance(exc, asyncio.CancelledError) and not (
            parent and parent.cancelling()
        ):
            raise failure from None
        raise
    finally:
        # A wrapper may be cancelled before its first instruction.
        for job in pending.values():
            job.close()


def _emit(cb: ProgressCallback | None, event: dict[str, Any]) -> None:
    if cb is not None:
        cb(event)


_RE_DYNAMIC_TEMPLATE = re.compile(r"\b[0-9a-f]{8,}(?:-[0-9a-f]{4,}){0,4}\b|\d+", re.IGNORECASE)


def _canonical_template_key(text: str) -> str:
    """Collapse dynamic countdowns, hex/UUID tokens, and request IDs into a template key."""
    raw_key = " ".join(text.strip().lower().split())
    if not raw_key:
        return ""
    return _RE_DYNAMIC_TEMPLATE.sub("<#>", raw_key)


def _sampling_differs(target: FingerprintProfile, reference: FingerprintProfile) -> bool:
    """Only compare settings both profiles actually recorded."""
    return sampling_settings_differ(target.sampling_settings, reference.sampling_settings)


def _sanitize_report(
    report: VerificationReport, *endpoints: EndpointConfig | None
) -> VerificationReport:
    extra = [ep.api_key for ep in endpoints if ep is not None and ep.api_key]
    return VerificationReport.model_validate(sanitize_payload(report.model_dump(), extra_secrets=extra))


def _defer_attribution(short: dict[str, Any], verdict: str) -> bool:
    """Avoid a single-family claim while a mixed-routing warning is unresolved."""
    if short.get("within_scan", {}).get("suspect") or short.get("reference_window", {}).get("suspect"):
        return True
    burst = short.get("burst", {})
    if burst.get("available") and any(burst[k]["suspect"] for k in ("target", "reference")):
        return True
    route = short.get("routing", {})
    if route.get("followup") and not route["followup"].get("available"):
        return True
    return verdict == "SUSPICIOUS_MODIFIED" and bool(
        route.get("suspect") or route.get("followup", {}).get("suspect")
        or route.get("supplement", {}).get("suspect")
        or route.get("supplement", {}).get("joint", {}).get("suspect")
        or route.get("history_pool", {}).get("suspect")
    )


def _compare_layers(
    target: FingerprintProfile, reference: FingerprintProfile,
    candidates: list[FingerprintProfile],
    *,
    registry: bool = False,
    history: Answers | None = None,
    contrast: FingerprintProfile | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply the same measurements and sample requirements in every verification mode."""
    short = compare_single_token_profiles(
        target.single_token, reference.single_token, is_live_ab=not registry,
        n_permutations=registry_permutations(target, reference) if registry else 999,
    )
    if target.protocol_dna.constant_template_suspect or reference.protocol_dna.constant_template_suspect:
        short.update(sufficient_data=False, template_suspect=True)
    mismatch = _sampling_differs(target, reference)
    compatible = contrast is not None and all(
        recorded_decoding(side.sampling_settings) and not _sampling_differs(side, contrast)
        for side in (target, reference)
    )
    if short["sufficient_data"] and not mismatch and not reference.protocol_dna.mixed_backend_suspect:
        short["routing"] = routing_test(
            target.single_token, reference.single_token, family_counts(reference, candidates),
            supplemental=True, history=history or None, registry=registry,
            contrast=contrast.single_token if contrast is not None and compatible else None,
        )
    if contrast is not None:
        route = short.setdefault("routing", {"available": False})
        if "contrast" not in route:
            reason = "insufficient_data"
            if reference.protocol_dna.mixed_backend_suspect:
                reason = "unstable_reference"
            elif mismatch or not compatible:
                reason = "sampling_mismatch"
            route["contrast"] = {"available": False, "reason": reason}
        route["contrast"]["profile_id"] = contrast.profile_id
    tokenizer = compare_tokenizer_profiles(target.tokenizer, reference.tokenizer)
    style = compare_stylometry_profiles(target.stylometry, reference.stylometry)
    hard = compare_hard_probe_profiles(target.hard_probes, reference.hard_probes)
    tail = (
        compute_api_tail_audit(target.single_token, reference.single_token, is_live_ab=not registry)
        if short["sufficient_data"] else {"available": False}
    )
    return short, tokenizer, style, hard, tail


def require_direct_panel(refs: list[FingerprintProfile]) -> None:
    """Validate before preflight, including every entry in an enqueued batch."""
    if not _original_panel(refs) or any(signed_version(p) != 3 for p in refs):
        raise ReferenceSettingsError("直接替换核验需要完整的 12 份 V3 签名参考，本次未调用目标接口。")


class VerityProbeEngine:
    """Collect and compare fingerprints for verification and attribution."""

    def __init__(
        self,
        registry: FingerprintRegistry | None = None,
        client: UnifiedLLMClient | None = None,
        concurrency: int = 8,
    ) -> None:
        self.registry = registry or FingerprintRegistry()
        self.client = client or UnifiedLLMClient()
        self.concurrency = max(1, concurrency)

    async def collect_fingerprint(
        self,
        endpoint: EndpointConfig,
        *,
        depth: ScanDepth = "standard",
        family: ModelFamily | None = None,
        display_name: str | None = None,
        label: str = "target",
        official_models_set: set[str] | None = None,
        progress_cb: ProgressCallback | None = None,
        progress_offset: int = 0,
        progress_total_override: int | None = None,
        tokenizer_only: bool = False,
        observation: repeat_run.Observation | None = None,
        followup_ids: list[str] | None = None,
        ordered_answers: Rounds | None = None,
        schedule: SplitSchedule | None = None,
        focused: bool = False,
        capture_panel: bool = False,
    ) -> tuple[FingerprintProfile, dict[str, Any]]:
        """Collect short answers, usage, style and task results without querying identity."""
        t_start = time.perf_counter()
        if focused and (followup_ids is not None or tokenizer_only):
            raise ValueError("The focused panel is only for the initial short-answer batch")
        st_probes, trials_per_probe = get_probes_for_depth(depth, focused=focused)
        tok_ids = list(TOKENIZER_PAYLOADS.keys())
        beh_probes = BEHAVIORAL_PROBES
        hard_probes = get_hard_probes_for_depth(depth)

        repeating = observation is not None and observation.deltas is not None
        if repeating:
            beh_probes, hard_probes = [], []
        if followup_ids is not None:
            st_probes = [PROBE_BY_ID[pid] for pid in followup_ids]
            trials_per_probe = FOLLOWUP_REPEATS
            tok_ids, beh_probes, hard_probes = [], [], []

        local_total = len(st_probes) * trials_per_probe + (1 + len(tok_ids)) + len(beh_probes) + len(hard_probes)
        if followup_ids is not None:
            local_total = len(st_probes) * trials_per_probe
        overall_total = progress_total_override or (1 + len(tok_ids) if tokenizer_only else local_total)
        done_count = progress_offset
        if tokenizer_only:
            st_probes, beh_probes, hard_probes = [], [], []
            trials_per_probe = 0

        sem = asyncio.Semaphore(1 if repeating else self.concurrency)
        all_responses: list[LLMResponse] = []
        task_observations = TaskObservations(capture_panel=capture_panel)
        total_prompt_tokens = 0
        total_completion_tokens = 0
        error_count = 0
        empty_count = 0
        sample_errors: list[str] = []

        def _record(resp: LLMResponse) -> None:
            nonlocal total_prompt_tokens, total_completion_tokens, error_count, empty_count, done_count
            if observation is not None:
                observation.record(resp, self.client.sampling_settings(endpoint))
            all_responses.append(resp)
            if resp.raw_error:
                error_count += 1
                err_snip = resp.raw_error[:240]
                if err_snip not in sample_errors and len(sample_errors) < 3:
                    sample_errors.append(err_snip)
            elif not resp.text.strip():
                empty_count += 1
            if resp.prompt_tokens:
                total_prompt_tokens += resp.prompt_tokens
            if resp.completion_tokens:
                total_completion_tokens += resp.completion_tokens
            done_count += 1

        # Run low-count, high-value probes FIRST (Tokenizer, Stylometry, Hard Anti-Routing)
        # so strict RPM rate limits on relays never starve them before the larger Single-Token batch!

        # 1) Layer 2: Differential tokenizer probing
        tok_prompt_counts: dict[str, int | None] = {}
        truncated_counts: dict[str, int | None] = {}

        async def _run_tok(key: str, prompt: str) -> None:
            async with sem:
                resp = await self.client.complete(
                    endpoint,
                    prompt,
                    max_tokens=16,
                    temperature=0.0,
                    probe_id=key,
                    probe_kind="tokenizer",
                )
            _record(resp)
            count = resp.prompt_tokens
            if repeating and (
                type(count) is not int or count <= 0
                or (key != "__baseline__" and count - tok_prompt_counts["__baseline__"] != observation.deltas[key])
            ):
                raise repeat_run.EndRepeat("meter")
            if resp.truncated and resp.raw_error:
                measured = resp._measured_tokenizer_input
                truncated_counts[key] = measured if measured == count else None
            tok_prompt_counts[key] = count if not resp.raw_error and (count or 0) > 0 else None
            _emit(
                progress_cb,
                {
                    "stage": "tokenizer",
                    "target": label,
                    "done": done_count,
                    "total": overall_total,
                    "message": f"[{label}] Tokenizer 差分探针 ({done_count}/{overall_total})",
                },
            )

        tok_tasks = [] if followup_ids is not None else [_run_tok("__baseline__", BASELINE_PROMPT)] + [
            _run_tok(pid, build_tokenizer_prompt(pid)) for pid in tok_ids
        ]
        await _gather(*tok_tasks)

        # Accept a single metered input only in an otherwise complete panel.
        # The baseline affects all deltas. Reject inconsistent or partial panels.
        retained = False
        if len(truncated_counts) == 1 and len(tok_ids) == len(TOKENIZER_PAYLOADS):
            combined = {**tok_prompt_counts, **truncated_counts}
            base = combined.get("__baseline__")
            if (
                type(base) is int and 0 < base <= 10_000_000
                and all(type(combined[k]) is int and base < combined[k] <= 10_000_000 for k in tok_ids)
            ):
                tok_prompt_counts = combined
                retained = True
        baseline_pt = tok_prompt_counts.get("__baseline__")
        deltas: dict[str, int] = {}
        if baseline_pt is not None and baseline_pt >= 0:
            for pid in tok_ids:
                val = tok_prompt_counts.get(pid)
                if val is not None:
                    deltas[pid] = val - baseline_pt
        tokenizer_profile = TokenizerProfile(
            baseline_prompt_tokens=baseline_pt,
            deltas=deltas,
            available=baseline_pt is not None and len(deltas) >= 6 and len(set(deltas.values())) > 1,
        )

        # 2) Layer 3: Behavioral stylometry
        beh_outputs: dict[str, str] = {}
        excluded: dict[str, OutputExclusion] = {}

        async def _run_beh(probe_id: str, prompt: str, max_t: int, temp: float) -> None:
            async with sem:
                resp = await self.client.complete(
                    endpoint,
                    prompt,
                    max_tokens=max_t,
                    temperature=temp,
                    probe_id=probe_id,
                    probe_kind="behavioral",
                )
            _record(resp)
            if reason := exclusion_reason(resp):
                excluded[probe_id] = reason
            else:
                beh_outputs[probe_id] = resp.text
                task_observations.add("behavior", probe_id, resp)
            _emit(
                progress_cb,
                {
                    "stage": "stylometry",
                    "target": label,
                    "done": done_count,
                    "total": overall_total,
                    "message": f"[{label}] 行为风格探针 ({done_count}/{overall_total})",
                },
            )

        beh_tasks = [_run_beh(bp.probe_id, bp.prompt, bp.max_tokens, bp.temperature) for bp in beh_probes]
        await _gather(*beh_tasks)

        stylometry_profile = StylometryProfile(
            checks={
                p.probe_id: excluded.get(p.probe_id) or check_behavior(p.probe_id, beh_outputs[p.probe_id])
                for p in beh_probes
            },
            features=extract_stylometry_features(beh_outputs),
            sample_outputs={k: v.strip()[:280] for k, v in beh_outputs.items()},
        )

        # 3) Layer 4: Hard anti-routing & capability-signature probes
        hard_results: dict[str, HardProbeResult] = {}
        long_ctx_tokens: int | None = None

        async def _run_hard(hp_id: str, prompt: str, max_t: int, temp: float, is_long: bool) -> None:
            nonlocal long_ctx_tokens
            async with sem:
                resp = await self.client.complete(
                    endpoint,
                    prompt,
                    max_tokens=max_t,
                    temperature=temp,
                    probe_id=hp_id,
                    probe_kind="hard",
                )
            _record(resp)
            if reason := exclusion_reason(resp):
                excluded[hp_id] = reason
            else:
                task_observations.add("hard", hp_id, resp)
                hard_results[hp_id] = evaluate_hard_probe(
                    hp_id,
                    resp.text,
                    prompt_tokens=resp.prompt_tokens,
                    latency_ms=resp.latency_ms,
                )
                if is_long and resp.prompt_tokens:
                    long_ctx_tokens = resp.prompt_tokens
            _emit(
                progress_cb,
                {
                    "stage": "hard_probes",
                    "target": label,
                    "done": done_count,
                    "total": overall_total,
                    "message": f"[{label}] 高难度防分流探针 ({done_count}/{overall_total})",
                },
            )

        hard_tasks = [
            _run_hard(hp.probe_id, hp.prompt, hp.max_tokens, hp.temperature, hp.is_long_context)
            for hp in hard_probes
        ]
        await _gather(*hard_tasks)

        hard_avg = (
            round(sum(r.score for r in hard_results.values()) / len(hard_results), 4)
            if hard_results
            else 0.0
        )
        hard_profile = HardProbeProfile(
            scoring_version=2,
            excluded={p.probe_id: excluded[p.probe_id] for p in hard_probes if p.probe_id in excluded},
            results=hard_results,
            avg_score=hard_avg,
            long_context_prompt_tokens=long_ctx_tokens,
            available=bool(hard_results),
        )

        # 4) Layer 1: Single-token distribution probes (largest batch runs last)
        st_counts: dict[str, dict[str, int]] = {p.probe_id: {} for p in st_probes}
        st_errors: dict[str, int] = {p.probe_id: 0 for p in st_probes}
        st_prompt_tokens: dict[str, set[int]] = {p.probe_id: set() for p in st_probes}
        rounds: dict[str, list[str]] = {p.probe_id: [] for p in st_probes}
        st_raw_records: list[tuple[str, str, str]] = []  # (probe_id, raw_key, normalized_ans)

        # Per-question, bounded reason counts only. Never put rejected text in this map.
        rejections: dict[str, dict[str, int]] = {}

        def reject(probe_id: str, reason: str) -> None:
            st_errors[probe_id] += 1
            counts = rejections.setdefault(probe_id, {})
            counts[reason] = counts.get(reason, 0) + 1

        async def _run_st(probe_id: str, prompt: str) -> None:
            async with sem:
                resp = await self.client.complete(
                    endpoint,
                    prompt,
                    max_tokens=16,
                    temperature=1.0,
                    probe_id=probe_id,
                    probe_kind="single_token",
                )
            try:
                _record(resp)
            except repeat_run.EndRepeat as exc:
                if exc.detail in ("empty", "request_error", "truncated"):
                    observation.reject(probe_id, exc.detail)
                raise
            ans = ""
            if resp.raw_error or resp.truncated:
                reject(probe_id, "truncated" if resp.truncated else "request_error")
            else:
                if resp.prompt_tokens is not None and resp.prompt_tokens > 0:
                    st_prompt_tokens[probe_id].add(int(resp.prompt_tokens))
                raw_key = " ".join(resp.text.strip().lower().split())
                ans, reason = parse_single_token_answer(probe_id, resp.text)
                if observation is not None and observation.review_one_missing and reason == "multiple_words":
                    observation.check_format(probe_id, resp.text)
                if repeating and not ans and not observation.reject(probe_id, reason):
                    raise repeat_run.EndRepeat("quality", "invalid_answer")
                if ans:
                    st_counts[probe_id][ans] = st_counts[probe_id].get(ans, 0) + 1
                    task_observations.add("short", probe_id, resp)
                    st_raw_records.append((probe_id, raw_key, ans))
                else:
                    reject(probe_id, reason)
                    if raw_key:
                        st_raw_records.append((probe_id, raw_key, ""))
            rounds[probe_id].append(ans)
            _emit(
                progress_cb,
                {
                    "stage": "single_token",
                    "target": label,
                    "done": done_count,
                    "total": overall_total,
                    "message": f"[{label}] 单Token探针 ({done_count}/{overall_total})",
                },
            )

        # Never have two identical short prompts in flight on one endpoint.
        # A gateway may otherwise coalesce requests, inflating the sample size.
        for index in range(trials_per_probe):
            if schedule is not None:
                await schedule.checkpoint(index, trials_per_probe)
            await _gather(*(_run_st(p.probe_id, p.prompt) for p in st_probes))

        protocol_dna = extract_protocol_dna(
            all_responses,
            claimed_model=endpoint.model,
            official_models_set=official_models_set,
        )

        # Reject cross-prompt constant or dynamic raw templates (e.g., HTTP-200 error/queue banners)
        if st_raw_records:
            total_non_empty = len(st_raw_records)
            sig_counts: dict[str, int] = {}
            sig_probes: dict[str, set[str]] = {}
            sig_types: dict[str, set[str]] = {}
            record_sigs: list[tuple[str, str, tuple[str, ...]]] = []
            for pid, raw_key, ans in st_raw_records:
                if not raw_key:
                    record_sigs.append((pid, ans, ()))
                    continue
                canon_key = _canonical_template_key(raw_key)
                sigs: list[str] = [f"exact:{raw_key}"]
                if not ans and is_service_message(raw_key):
                    # Rotating gateway states may share neither prefix nor suffix.
                    sigs.append("service_status")
                if canon_key and canon_key != "<#>":
                    sigs.append(f"dyn:{canon_key}")
                    if len(canon_key) >= 12:
                        sigs.append(f"pref:{canon_key[:12]}")
                        sigs.append(f"suff:{canon_key[-12:]}")
                sig_tuple = tuple(dict.fromkeys(sigs))
                record_sigs.append((pid, ans, sig_tuple))
                p_meta = PROBE_BY_ID.get(pid)
                for sig in sig_tuple:
                    sig_counts[sig] = sig_counts.get(sig, 0) + 1
                    sig_probes.setdefault(sig, set()).add(pid)
                    if p_meta is not None:
                        sig_types.setdefault(sig, set()).add(p_meta.answer_type)
            flagged_sigs = {
                sig
                for sig, cnt in sig_counts.items()
                if (len(sig_probes.get(sig, ())) >= 4 and cnt / total_non_empty >= 0.40)
                or (len(sig_types.get(sig, ())) >= 3 and cnt / total_non_empty >= 0.30)
            }
            if flagged_sigs:
                protocol_dna.constant_template_suspect = True
                for pid, ans, sig_tuple in record_sigs:
                    if ans and any(sig in flagged_sigs for sig in sig_tuple):
                        st_counts[pid][ans] = st_counts[pid].get(ans, 0) - 1
                        if st_counts[pid][ans] <= 0:
                            st_counts[pid].pop(ans, None)
                        reject(pid, "template")
                protocol_dna.red_flags.append(
                    "检测到跨题重复固定/动态模板回复（疑似网关错误页或排队提示），已拒绝将其计为有效模型指纹。"
                )

        st_distributions = {
            p.probe_id: SingleTokenDistribution(
                probe_id=p.probe_id,
                counts=st_counts[p.probe_id],
                total_trials=trials_per_probe,
                error_count=st_errors[p.probe_id],
                prompt_token_variants=sorted(st_prompt_tokens[p.probe_id]),
            )
            for p in st_probes
        }

        oscillating_probes = sum(1 for d in st_distributions.values() if len(d.prompt_token_variants) > 1)
        if oscillating_probes >= 2:
            protocol_dna.mixed_backend_suspect = True
            protocol_dna.same_prompt_token_oscillations = oscillating_probes
            protocol_dna.red_flags.append(
                f"疑似同题多后端抖动。{oscillating_probes} 道相同输入的 prompt_tokens 不稳定，请排查动态模板、计量规则或混合路由。"
            )

        inferred_family = family or infer_family_from_model_name(endpoint.model)
        simulated = endpoint.provider == "mock" or endpoint.base_url.startswith("mock://")
        settings = self.client.sampling_settings(endpoint)
        profile_id = enrollment_id(inferred_family, endpoint.model, depth)
        if focused:
            profile_id += "_focused"
        profile = FingerprintProfile(
            profile_id=profile_id,
            provider=endpoint.provider,
            family=inferred_family,
            model_id=endpoint.model,
            display_name=display_name or endpoint.model,
            depth=depth,
            single_token=st_distributions,
            self_jsd_baseline={},
            tokenizer=tokenizer_profile,
            stylometry=stylometry_profile,
            hard_probes=hard_profile,
            protocol_dna=protocol_dna,
            source="demo" if simulated else "user",
            sampling_settings=settings,
        )

        usable_answers = sum(sum(c.values()) for c in st_counts.values())
        stats = {
            "total_calls": len(all_responses),
            "error_count": error_count,
            "sampling_settings": settings,
            "usable_answers": usable_answers,
            "rejected_answers": sum(st_errors.values()),
            "empty_count": empty_count,
            "excluded_outputs": excluded,
            "sample_errors": sample_errors,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "duration_s": round(time.perf_counter() - t_start, 2),
        }
        if rejections:
            stats["short_rejections"] = rejections
        if truncated_counts:
            stats["tokenizer_truncation"] = {
                "probes": sorted(truncated_counts),
                "input_retained": retained,
                "measured_deltas": len(deltas),
            }
        if not protocol_dna.constant_template_suspect:
            if not tokenizer_only and followup_ids is None:
                stats["_task_observations"] = task_observations.summary()
            stats["within_scan"] = within_scan_drift(rounds, spaced=schedule is not None)
            if ordered_answers is not None:
                # Separate transient buffer. Never put ordered answers into stats or profiles.
                ordered_answers.update(rounds)
        return profile, stats

    async def enroll_official(
        self,
        endpoint: EndpointConfig,
        *,
        family: ModelFamily | None = None,
        display_name: str | None = None,
        depth: ScanDepth = "standard",
        save_dir: Path | None = None,
        progress_cb: ProgressCallback | None = None,
        notes: str = "",
    ) -> tuple[FingerprintProfile, Path]:
        """Collect an official reference fingerprint, calibrate split-half JSD, and save."""
        family = family or infer_family_from_model_name(endpoint.model)
        destination = FingerprintProfile(
            profile_id=enrollment_id(family, endpoint.model, depth),
            provider=endpoint.provider, family=family, depth=depth,
            model_id=endpoint.model, display_name=display_name or endpoint.model,
            source="demo" if endpoint.provider == "mock" or endpoint.base_url.startswith("mock://") else "user",
        )
        self.registry.check_destination(destination, save_dir)
        _emit(progress_cb, {"stage": "preflight", "done": 0, "total": 100, "message": f"正在预检官方模型 {endpoint.model}..."})
        pf = await self.client.preflight(endpoint)
        if not pf["ok"]:
            raise RuntimeError(f"连接/调用官方模型失败: {pf['error']}")

        official_models = await self.client.list_models(endpoint)
        profile, _stats = await self.collect_fingerprint(
            endpoint,
            depth=depth,
            family=family,
            display_name=display_name,
            label=endpoint.model,
            official_models_set=official_models,
            progress_cb=progress_cb,
        )
        quality = compare_single_token_profiles(profile.single_token, profile.single_token, n_permutations=1)
        if (
            not quality["sufficient_data"] or not profile_health(profile)["usable"]
            or _stats.get("within_scan", {}).get("suspect")
            or profile.protocol_dna.mixed_backend_suspect
            or profile.protocol_dna.constant_template_suspect
        ):
            raise RuntimeError("参考样本不足、存在固定错误模板、前后分布偏移或同题计数不稳定，已保留原指纹。请检查限流及模型设置。")
        if profile.depth in ("standard", "deep") and profile.source != "demo":
            coverage = task_coverage(profile)
            if not coverage["sufficient"]:
                raise RuntimeError(
                    f"基准任务不完整，完整行为题 {coverage['behavior_completed']}/{coverage['behavior_total']}，"
                    f"完整难题 {coverage['hard_completed']}/{coverage['hard_total']}。"
                    f"需要完整的题目记录，至少 {MIN_BEHAVIOR} 道行为题和 {MIN_HARD} 道难题可用。已保留原指纹。"
                )
        profile.self_jsd_baseline = compute_self_split_half_jsd(profile.single_token)
        profile.notes = notes
        dumped_profile = profile.model_dump_json()
        if (endpoint.api_key and len(endpoint.api_key) >= 6 and endpoint.api_key in dumped_profile) or (
            find_secret_value(dumped_profile) is not None
        ):
            raise ValueError("指纹包含请求密钥，已取消保存。")
        out_path = self.registry.save_profile(profile, save_dir=save_dir)
        return profile, out_path

    def _preflight_abort_report(
        self,
        *,
        mode: str,
        claimed_model: str,
        target_endpoint: EndpointConfig,
        depth: ScanDepth,
        diagnostics: dict[str, Any],
        red_flags: list[str],
        duration_s: float,
    ) -> VerificationReport:
        summary_zh = "预检失败，已立即中止（未浪费多余 Token）。" + "；".join(red_flags)
        summary_en = "Preflight check failed; scan aborted immediately. " + " | ".join(red_flags)
        report = VerificationReport(
            report_id=f"rep_{uuid.uuid4().hex[:10]}",
            mode=mode,  # type: ignore[arg-type]
            claimed_model=claimed_model,
            target_base_url=target_endpoint.safe_url(),
            verdict="INCONCLUSIVE",
            confidence=0.0,
            composite_similarity=None,
            layers=[],
            red_flags=red_flags,
            summary_zh=summary_zh,
            summary_en=summary_en,
            probe_stats={
                "total_calls": len(diagnostics),
                "error_count": sum(1 for v in diagnostics.values() if isinstance(v, dict) and not v.get("ok")),
                "empty_count": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "duration_s": round(duration_s, 2),
                "depth": depth,
                "diagnostics": diagnostics,
            },
            reference_info={"type": "preflight_abort"},
        )
        return _sanitize_report(report, target_endpoint)

    async def verify_live_ab(
        self,
        target_endpoint: EndpointConfig,
        official_endpoint: EndpointConfig,
        *,
        depth: ScanDepth = "standard",
        adaptive: bool = False,
        use_enrollment: bool = False,
        pool_history: bool = False,
        check_bursts: bool = False,
        split_delay: int = 0,
        focused: bool = False,
        contrast_profile: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> VerificationReport:
        """Compare a relay to the explicitly selected, independently called reference."""
        if type(split_delay) is not int or not 0 <= split_delay <= MAX_SPLIT_DELAY:
            raise ValueError(f"split_delay must be an integer from 0 to {MAX_SPLIT_DELAY} seconds")
        if split_delay and depth not in ("standard", "deep"):
            raise ValueError("Spaced sampling requires standard or deep live A/B")
        if pool_history and depth not in ("standard", "deep"):
            raise ValueError("History pooling requires standard or deep live A/B")
        if check_bursts and depth not in ("standard", "deep"):
            raise ValueError("Burst screening requires standard or deep live A/B")
        t0 = time.perf_counter()
        st_probes, trials = get_probes_for_depth(depth, focused=focused)
        candidates = contrast = None
        if contrast_profile is not None:
            if depth not in ("standard", "deep"):
                raise ContrastError("替代指纹需要标准或深度实时对照。")
            candidates = self.registry.reference_profiles()
            contrast = select_contrast(
                contrast_profile, candidates, target_endpoint, official_endpoint,
                {probe.probe_id for probe in st_probes},
            )
        hard_probes = get_hard_probes_for_depth(depth)
        per_side_calls = len(st_probes) * trials + 1 + len(TOKENIZER_PAYLOADS) + len(BEHAVIORAL_PROBES) + len(hard_probes)
        # Reserve the optional batch up front so progress never goes backwards.
        reserve = FOLLOWUP_LIMIT * FOLLOWUP_REPEATS if adaptive else 0
        total_calls = (per_side_calls + reserve) * 2

        _emit(progress_cb, {"stage": "preflight", "done": 0, "total": total_calls, "message": "正在校验官方模型列表并预检双端连通性..."})
        official_models = await self.client.list_models(official_endpoint)

        # /models is account-scoped and may be paginated or omit aliases. The
        # reference name is independent of the relay's advertised routing alias.
        listed = (
            official_endpoint.model.strip().casefold() in {m.casefold() for m in official_models}
            if official_models is not None else None
        )
        self.client.configure_alias(target_endpoint, official_endpoint)
        target_pf, official_pf = await _gather(
            self.client.preflight(target_endpoint), self.client.preflight(official_endpoint)
        )
        pf_diagnostics = {"target": target_pf, "official": official_pf}
        pf_flags: list[str] = []
        if not target_pf["ok"]:
            pf_flags.append(f"中转站预检失败：{target_pf['error']}")
        if not official_pf["ok"]:
            pf_flags.append(f"官方对照预检失败（{official_endpoint.model}）：{official_pf['error']}")
        if pf_flags:
            return self._preflight_abort_report(
                mode="live_ab",
                claimed_model=target_endpoint.model,
                target_endpoint=target_endpoint,
                depth=depth,
                diagnostics=pf_diagnostics,
                red_flags=pf_flags,
                duration_s=time.perf_counter() - t0,
            )

        # Keep the same preflight snapshot if a nomination was validated.
        if candidates is None:
            candidates = self.registry.reference_profiles()
        # The two sides can progress at very different rates. Count actual
        # completed calls for a monotonic progress display.
        completed = 0

        def on_probe(event: dict[str, Any]) -> None:
            nonlocal completed
            completed += 1
            _emit(progress_cb, {**event, "done": completed, "total": total_calls})

        target_order: Rounds = {}
        reference_order: Rounds = {}

        def notify_pause(seconds: int) -> None:
            _emit(progress_cb, {
                "stage": "single_token", "done": completed, "total": total_calls,
                "pause_seconds": seconds,
                "message": f"第一批短答已完成，等待 {seconds} 秒后两端同时继续。",
            })

        schedule = SplitSchedule(split_delay, notify_pause) if split_delay else None
        keep_order = check_bursts or schedule is not None

        async def collect(endpoint, label, order, models=None):
            return await self.collect_fingerprint(
                endpoint, depth=depth, label=label, official_models_set=models, progress_cb=on_probe,
                ordered_answers=order if keep_order else None, focused=focused, schedule=schedule,
            )

        (target_fp, t_stats), (official_fp, o_stats) = await _gather(
            collect(target_endpoint, "中转站", target_order),
            collect(official_endpoint, "官方对照", reference_order, official_models),
        )
        t_observed = t_stats.pop("_task_observations", None)
        o_observed = o_stats.pop("_task_observations", None)
        # Resolve opaque frequency keys only against these independently observed answers.
        coded_snapshot = candidates
        candidates = [align(p, target_fp, official_fp) for p in candidates]
        if contrast is not None:
            contrast = align(contrast, target_fp, official_fp)
        history = historical_answers(official_fp, candidates) if use_enrollment or pool_history else {}
        st_cmp, tok_cmp, style_cmp, hard_cmp, api_tail_cmp = _compare_layers(
            target_fp, official_fp, candidates, history=history, contrast=contrast
        )
        if focused:
            st_cmp["panel"] = {
                "name": "focused", "repeats": trials,
                "probe_ids": [p.probe_id for p in st_probes],
            }
        if use_enrollment or pool_history:
            method = st_cmp.get("routing", {}).get("supplement", {}).get("method")
            st_cmp["enrollment_weighting"] = {
                "history": "applied", "rare": "no_compatible_profile",
            }.get(method, "insufficient_data")
        sampling_mismatch = _sampling_differs(target_fp, official_fp)
        st_cmp["within_scan"] = t_stats.get("within_scan", {})
        if schedule is not None and "within_scan" in o_stats:
            o_stats["within_scan"] = reference_guard(o_stats["within_scan"])
        st_cmp["reference_window"] = o_stats.get("within_scan", {})
        if check_bursts:
            st_cmp["burst"] = (
                burst_test(target_order, reference_order, spaced=schedule is not None)
                if st_cmp.get("sufficient_data") and not sampling_mismatch
                and not official_fp.protocol_dna.mixed_backend_suspect
                else {"available": False}
            )
        if schedule is not None:
            windows = window_quality(target_order, reference_order)
            st_cmp["split"] = {
                "delay_seconds": split_delay,
                "elapsed_seconds": round(schedule.elapsed, 3),
                "windows": windows,
                "sufficient_data": len(windows) == 2 and all(w["sufficient_data"] for w in windows),
            }
        target_order.clear()
        reference_order.clear()
        if pool_history and (route := st_cmp.get("routing")):
            if (
                st_cmp["reference_window"].get("suspect")
                or st_cmp.get("burst", {}).get("reference", {}).get("suspect")
            ):
                route["history_pool"] = {"available": False, "reason": "unstable_reference"}
            else:
                route["history_pool"] = pooled_history_check(
                    target_fp.single_token, official_fp.single_token, history, route
                )
        ids = followup_probes(st_cmp) if adaptive else []
        if ids and fuse_verification_verdict(
            st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp,
            api_tail_cmp=api_tail_cmp, sampling_mismatch=sampling_mismatch,
        )[0] == "VERIFIED_GENUINE":
            total_calls = completed + 2 * len(ids) * FOLLOWUP_REPEATS
            (t2, t_extra), (r2, r_extra) = await _gather(
                self.collect_fingerprint(
                    target_endpoint, depth=depth, label="中转站复测", progress_cb=on_probe,
                    followup_ids=ids,
                ),
                self.collect_fingerprint(
                    official_endpoint, depth=depth, label="官方复测", progress_cb=on_probe,
                    followup_ids=ids,
                ),
            )
            for initial, extra in ((t_stats, t_extra), (o_stats, r_extra)):
                initial["followup_calls"] = extra["total_calls"]
                for pid, reasons in extra.get("short_rejections", {}).items():
                    merged = initial.setdefault("short_rejections", {}).setdefault(pid, {})
                    for code, count in reasons.items():
                        merged[code] = merged.get(code, 0) + count
                for key in ("total_calls", "error_count", "empty_count", "prompt_tokens",
                            "completion_tokens", "usable_answers", "rejected_answers", "duration_s"):
                    initial[key] += extra[key]
                initial["sample_errors"] = (initial["sample_errors"] + extra["sample_errors"])[:3]
            # Never pool the selected pilot answers with the confirmatory batch.
            second = compare_single_token_profiles(t2.single_token, r2.single_token, n_permutations=1)
            reason = None
            if t2.protocol_dna.constant_template_suspect or r2.protocol_dna.constant_template_suspect:
                reason = "service_template"
            elif (
                _sampling_differs(t2, r2)
                or _sampling_differs(t2, target_fp)
                or _sampling_differs(r2, official_fp)
            ):
                reason = "sampling_mismatch"
            elif r2.protocol_dna.mixed_backend_suspect:
                reason = "reference_counts"
            elif r_extra.get("within_scan", {}).get("suspect"):
                reason = "reference_drift"
            elif t2.protocol_dna.mixed_backend_suspect:
                reason = "target_counts"
            elif t_extra.get("within_scan", {}).get("suspect"):
                reason = "target_drift"
            elif not second["sufficient_data"]:
                reason = "insufficient_data"
            if reason:
                followup = {"available": False, "reason": reason}
            else:
                followup = confirm_routing(
                    t2.single_token, r2.single_token,
                    family_counts(r2, [align(p, t2, r2) for p in coded_snapshot]),
                    pilot_reference=official_fp.single_token,
                    pilot_p=st_cmp["routing"]["permutation_p"],
                )
            st_cmp["routing"]["followup"] = {
                **followup, "probe_ids": ids, "paired_answers": second["paired_answers"],
                "coverage": second["coverage"],
                "target_valid_rate": second["target_valid_rate"],
                "ref_valid_rate": second["ref_valid_rate"],
                "calls": t_extra["total_calls"] + r_extra["total_calls"],
            }
        elif adaptive:
            _emit(progress_cb, {
                "stage": "single_token", "done": completed, "total": completed,
                "message": "首轮完成，无需追加复测。",
            })
        ref_info = {
            "type": "live_official",
            "model_id": official_fp.model_id,
            "family": official_fp.family,
            "base_url": official_endpoint.safe_url(),
            "listed_for_account": listed,
            "sampling_mismatch": sampling_mismatch,
            "unstable_counts": official_fp.protocol_dna.mixed_backend_suspect,
            "unstable_answers": bool(
                st_cmp["reference_window"].get("suspect")
                or st_cmp.get("burst", {}).get("reference", {}).get("suspect")
            ),
        }
        for side, stats in (("target", t_stats), ("official", o_stats)):
            pf_diagnostics[side].update(stats["sampling_settings"])
            pf_diagnostics[side].update({
                key: stats[key] for key in (
                    "sample_errors", "total_calls", "error_count", "empty_count",
                    "usable_answers", "rejected_answers",
                )
            })
        probe_stats = {
            **{key: t_stats[key] + o_stats[key] for key in (
                "total_calls", "error_count", "empty_count", "prompt_tokens", "completion_tokens",
            )},
            "duration_s": round(time.perf_counter() - t0, 2),
            "depth": depth,
            "target": t_stats,
            "official": o_stats,
            "diagnostics": pf_diagnostics,
        }

        verdict, confidence, comp_sim, layers, red_flags, summary_zh, summary_en = fuse_verification_verdict(
            st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp, api_tail_cmp=api_tail_cmp,
            sampling_mismatch=sampling_mismatch,
        )
        if t_stats["sample_errors"]:
            red_flags.append(f"中转站部分探针失败（{t_stats['error_count']} 次）：{t_stats['sample_errors'][0]}")
        if listed is False:
            red_flags.append(f"官方账号的列表未列出 `{official_fp.model_id}`，但直连预检成功。不能据此断定模型不存在。")
        if official_fp.protocol_dna.mixed_backend_suspect:
            verdict, confidence = "INCONCLUSIVE", 0.0
            summary_zh = "官方基准的同题计数不稳定，本次对照无法判定。"
            summary_en = "Reference token counts are unstable. Repeat the comparison."
            red_flags.append(summary_zh)
        if o_stats["sample_errors"]:
            red_flags.append(f"官方对照部分探针失败（{o_stats['error_count']} 次）：{o_stats['sample_errors'][0]}")

        # A partly unusable schedule must not publish a single ID or a ranking.
        if not st_cmp.get("split", {}).get("sufficient_data", True):
            candidates = []
        closest_families, closest_models = rank_candidate_models(target_fp, candidates)

        report = VerificationReport(
            report_id=f"rep_{uuid.uuid4().hex[:10]}",
            mode="live_ab",
            claimed_model=target_endpoint.model,
            target_base_url=target_endpoint.safe_url(),
            verdict=verdict,
            confidence=confidence,
            composite_similarity=comp_sim,
            layers=layers,
            red_flags=red_flags,
            summary_zh=summary_zh,
            summary_en=summary_en,
            identification=with_family_hint(
                target_fp, candidates, closest_models,
                assess_identification(
                    closest_models,
                    mixed_backend=target_fp.protocol_dna.mixed_backend_suspect,
                    distribution_shift=_defer_attribution(st_cmp, verdict),
                    sampling_mismatch=sampling_mismatch,
                ),
            ) if candidates else None,
            closest_families=closest_families[:5],
            closest_models=closest_models[:5],
            probe_stats=probe_stats,
            per_probe_jsd=st_cmp.get("per_probe", []),
            tokenizer_comparison=tok_cmp.get("comparisons", []),
            hard_probe_comparison=hard_cmp.get("per_task", []),
            api_tail=api_tail_cmp,
            reference_info=ref_info,
        )
        attach_task_routing(report, task_routing(
            target_fp, official_fp, candidates, observed=t_observed, reference_observed=o_observed,
            stable=bool(st_cmp.get("sufficient_data")) and not sampling_mismatch
            and not ref_info["unstable_answers"] and not _defer_attribution(st_cmp, verdict),
        ))
        return _sanitize_report(report, target_endpoint, official_endpoint)

    async def verify_against_registry(
        self,
        target_endpoint: EndpointConfig,
        *,
        claimed_model: str | None = None,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
        candidate_profiles: list[FingerprintProfile] | None = None,
        mode_label: str = "registry",
        match_settings: bool = False,
        direct_check: bool = False,
        repeat_check: bool = False,
        review_one_missing: bool = False,
        recheck_siblings: bool = False,
        signed_pair: bool = False,
        reasoning_check: bool = False,
        usage_check: bool = False,
    ) -> VerificationReport:
        """Verify against an exact enrolled ID, or run identity attribution alone."""
        claimed = claimed_model or target_endpoint.model
        t0 = time.perf_counter()
        identify_only = mode_label == "identify"
        if type(usage_check) is not bool or (usage_check and (reasoning_check or signed_pair is not True)):
            raise ReferenceSettingsError("用量复核需要签名双型号比较，不能重复启用复核。")
        if type(reasoning_check) is not bool or (reasoning_check and signed_pair is not True):
            raise ReferenceSettingsError("推理用量复核需同时开启标准档签名库双型号比较。")
        if type(signed_pair) is not bool or (
            signed_pair and (not identify_only or depth != "standard" or recheck_siblings)
        ):
            raise ReferenceSettingsError("签名库双型号比较仅限标准档溯源，不能同时开启逐题复核。")
        if type(direct_check) is not bool or type(match_settings) is not bool:
            raise ReferenceSettingsError("采样开关必须为布尔值。")
        if type(review_one_missing) is not bool or (review_one_missing and repeat_check is not True):
            raise ReferenceSettingsError("缺答复核需要同时启用双轮复核。")
        if type(repeat_check) is not bool or (
            repeat_check and (depth != "standard" or mode_label != "registry" or direct_check or match_settings)
        ):
            raise ReferenceSettingsError("双轮复核仅适用于普通标准档指纹库核验，不能同时选择参数对齐。")
        match_settings = match_settings or direct_check
        if match_settings and (depth != "standard" or mode_label != "registry"):
            raise ReferenceSettingsError("对齐签名参数仅适用于标准档指纹库核验。")
        if type(recheck_siblings) is not bool or (
            recheck_siblings and (not identify_only or depth not in ("standard", "deep"))
        ):
            raise ValueError("逐题复核仅适用于标准或深度溯源识别")
        snapshot = candidate_profiles if candidate_profiles is not None else self.registry.reference_profiles()
        if repeat_check:
            snapshot = [p.model_copy(deep=True) for p in snapshot if coded(p)]
            require_direct_panel(snapshot)
            repeat_run.require_claim(snapshot, claimed, target_endpoint.provider)
        elif direct_check:
            require_direct_panel([p for p in snapshot if coded(p)])
        pair = select_pair(target_endpoint, snapshot) if signed_pair else None
        ranges = reasoning.require_ranges(pair) if reasoning_check else None
        if usage_check:
            ranges = native_usage.prepare(pair, target_endpoint)
        candidates = select_references(
            [p for p in snapshot if coded(p)] if match_settings or signed_pair else snapshot,
            probe_pack_version=PROBE_PACK_VERSION,
            simulated=target_endpoint.provider == "mock" or target_endpoint.base_url.startswith("mock://"),
        )
        exact = [p for p in candidates if p.model_id.strip().casefold() == claimed.strip().casefold()]
        ref = exact[0] if len(exact) == 1 and not identify_only else None
        if (match_settings or repeat_check) and ref is None:
            raise ReferenceSettingsError("找不到唯一的同名签名基准，本次未调用目标接口。")
        local_tok = None
        if not identify_only and ref is None and infer_family_from_model_name(claimed) == "openai":
            local_tok = compute_local_tiktoken_profile("o200k_base", allow_download=False)

        families = {p.family for p in candidates if p.family != "unknown"}
        if ref is None and local_tok is None and len(families) < 2:
            # With no baseline and no alternatives, querying a paid endpoint cannot help.
            decision = IdentificationDecision(
                recheck_siblings=recheck_siblings,
                reason="single_family" if families else "empty_registry",
                summary_zh=(
                    "仅有一个可比较家族，请先补充其他家族的基准指纹。"
                    if families else "没有可用的参考指纹，请先采集官方基准或使用实时对照。"
                ) + "本次未调用目标接口。",
                summary_en=(
                    "Enroll another family for comparison." if families
                    else "No compatible references. Enroll a baseline or use live A/B."
                ) + " No target requests were sent.",
            )
            return VerificationReport(
                report_id=f"rep_{uuid.uuid4().hex[:10]}", mode=mode_label,
                claimed_model=target_endpoint.model, target_base_url=target_endpoint.safe_url(),
                verdict="INCONCLUSIVE", confidence=0.0, composite_similarity=None,
                summary_zh=decision.summary_zh, summary_en=decision.summary_en,
                identification=decision,
                probe_stats={"total_calls": 0, "depth": depth, "duration_s": 0.0},
                reference_info={"type": "identify" if identify_only else "none", "candidates_compared": 0},
            )
        plan = None
        alias_caps = None
        if direct_check:
            _, defaults = reference_controls(target_endpoint, ref)
            plan = {
                "long_limit": DIRECT_LONG_LIMIT,
                "baseline_behavior_limit": defaults.min_tokens_beh,
                "baseline_hard_limit": defaults.min_tokens_hard,
                "different_limits": (
                    defaults.min_tokens_beh != DIRECT_LONG_LIMIT
                    or defaults.min_tokens_hard != DIRECT_LONG_LIMIT
                ),
                "long_review": False,
            }
            scope = self.client.use_reference(target_endpoint, ref, direct_check=True)
        elif pair:
            scope = self.client.use_reference(target_endpoint, pair[0], pair=True)
        elif match_settings:
            scope = self.client.use_reference(target_endpoint, ref)
        elif (
            ref is not None and ref.model_id != target_endpoint.model
            and signed_version(ref) == 3
            and (
                ref.provider == target_endpoint.provider
                or (ref.provider == "openai" and target_endpoint.provider == "openai_compat")
            )
        ):
            # Use the declared name only to look up ordinary provider defaults.
            # Keep the gateway alias, credentials, URL and explicit route on the wire.
            alias_caps = initial_capabilities(target_endpoint.model_copy(update={"model": ref.model_id}))
            scope = self.client.use_capabilities(target_endpoint, alias_caps)
        else:
            if ref and ref.model_id != target_endpoint.model:
                self.client.configure_alias(target_endpoint, ref)
            scope = nullcontext(target_endpoint)
        with scope as scan_endpoint:
            _emit(progress_cb, {"stage": "preflight", "done": 0, "total": 100, "message": "正在预检目标接口连通性..."})
            target_pf = await self.client.preflight(scan_endpoint)
            if not target_pf["ok"]:
                return self._preflight_abort_report(
                    mode=mode_label,
                    claimed_model=target_endpoint.model,
                    target_endpoint=target_endpoint,
                    depth=depth,
                    diagnostics={"target": target_pf},
                    red_flags=[f"目标接口预检失败：{target_pf['error']}"],
                    duration_s=time.perf_counter() - t0,
                )

            def on_initial(event):
                _emit(progress_cb, {**event, "total": event["total"] + reasoning.LIMIT})

            # Keep receipts and the order of normalized answers in memory only.
            check_windows = (
                not repeat_check and not match_settings and depth == "standard"
                and ref is not None and ref.family in ("openai", "google")
                and signed_version(ref) == 3
                and self.client.sampling_settings(scan_endpoint).get("reasoning_effort") in (None, "none")
            )
            order: Rounds = {}
            observation = (
                repeat_run.Observation(
                    settings=self.client.sampling_settings(scan_endpoint),
                    review_one_missing=review_one_missing,
                )
                if repeat_check or check_windows else None
            )
            target_fp, t_stats = await self.collect_fingerprint(
                scan_endpoint, depth=depth, label="目标接口",
                **({"observation": observation} if observation is not None else {}),
                **({"progress_total_override": 396} if repeat_check else {}),
                **({"ordered_answers": order} if check_windows else {}),
                progress_cb=on_initial if ranges else progress_cb,
                tokenizer_only=ref is None and len(families) < 2,
                capture_panel=bool(pair and all(p._task_panel for p in pair)),
            )
        t_observed = t_stats.pop("_task_observations", None)
        controls = pair[0] if pair else ref if match_settings else None
        if controls is not None and target_fp.sampling_settings != controls.sampling_settings:
            raise ReferenceSettingsError("最终采样设置与签名基准不符，停止判定。")
        closest_families, closest_models = rank_candidate_models(target_fp, candidates)
        # A raw personal profile may contain alternatives absent from the query.
        # Join those too so family directions use the same symbols on both sides.
        observed = [target_fp, *(p for p in candidates if not coded(p))]
        candidates = [align(p, *observed) for p in candidates]
        if ref is not None and coded(ref):
            ref = next(p for p in candidates if p.profile_id == ref.profile_id)
        ref_sampling_mismatch = _sampling_differs(target_fp, ref) if ref is not None else False
        decision = assess_identification(
            closest_models,
            mixed_backend=target_fp.protocol_dna.mixed_backend_suspect,
            sampling_mismatch=ref_sampling_mismatch,
            recheck_siblings=recheck_siblings,
            distribution_shift=bool(t_stats.get("within_scan", {}).get("suspect")),
        )
        decision = with_family_hint(target_fp, candidates, closest_models, decision)
        layers: list[LayerScore] = []
        st_cmp: dict[str, Any] = {}
        tok_cmp: dict[str, Any] = {}
        hard_cmp: dict[str, Any] = {}
        api_tail_cmp: dict[str, Any] = {}
        red_flags = list(target_fp.protocol_dna.red_flags)
        verdict, confidence = "INCONCLUSIVE", 0.0
        comp_sim: float | None = None
        ref_info: dict[str, Any] = {"type": "none", "candidates_compared": len(closest_models)}
        if identify_only:
            # Identification does not test any authenticity claim.
            summary_zh, summary_en = decision.summary_zh, decision.summary_en
            if closest_models and closest_models[0].sufficient_data:
                comp_sim = closest_models[0].composite_similarity
            ref_info["type"] = "identify"
            if pair:
                # Reuse the same observations for the ordinary verification checks
                # against the leader. Never pick the pair from the observed scores.
                leader = next((p for p in pair if closest_models and p.profile_id == closest_models[0].profile_id), None)
                clean = False
                if leader and not t_stats.get("within_scan", {}).get("suspect"):
                    short, tok, style, hard, tail = _compare_layers(
                        target_fp, align(leader, target_fp), candidates, registry=True
                    )
                    checked = fuse_verification_verdict(
                        short, tok, style, target_fp.protocol_dna, hard, tail,
                        sampling_mismatch=_sampling_differs(target_fp, leader),
                    )[0]
                    clean = checked == "VERIFIED_GENUINE"
                evidence = pair_candidate(target_fp, candidates, pair, closest_models, decision, clean=clean)
                ref_info["signed_pair"] = evidence
                ref_info["matched_settings"] = True
                ref_info["library_version"] = next(iter(pair[0].single_token.values()))._release_version
                summary_zh, summary_en = pair_summary(evidence, decision)
                # A fixed V2 pair must not shrink the ordinary ranking to its six-model seed.
                if signed_version(candidates[0]) == 3 and ref_info["library_version"] == 2:
                    ref_info["identification_library_version"] = 3
                    summary_zh += " 常规溯源使用 V3 全部 12 款，双型号复核使用 V2 固定对照。"
                    summary_en += " Ordinary attribution uses all 12 V3 references. Pair checks use the fixed V2 controls."
                if overlap := reference_overlap(*pair):
                    ref_info["pair_coverage"] = {
                        **overlap,
                        "summary_zh": describe_overlap(overlap),
                        "summary_en": describe_overlap(overlap, english=True),
                    }
            elif comparison := identification_comparison(target_fp, candidates, closest_models, decision):
                ref_info["family_comparison"] = comparison
                ref_info["library_version"] = comparison["library_version"]
                near, far = comparison["closer"], comparison["alternative"]
                summary_zh += (
                    f" 仅在 {near} 和 {far} 两款中比较，短答更接近 {near}。"
                    "实际型号可能不在库内，仍不指定模型 ID。"
                )
                summary_en += (
                    f" Between {near} and {far}, short answers are closer to {near}. "
                    "The actual model may be absent. No model ID assigned."
                )
        elif ref is not None:
            st_cmp, tok_cmp, style_cmp, hard_cmp, api_tail_cmp = _compare_layers(target_fp, ref, candidates, registry=True)
            st_cmp["within_scan"] = t_stats.get("within_scan", {})
            verdict, confidence, comp_sim, layers, red_flags, summary_zh, summary_en = fuse_verification_verdict(
                st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp, api_tail_cmp=api_tail_cmp,
                sampling_mismatch=ref_sampling_mismatch,
            )
            if plan:
                plan["tasks"] = task_coverage(target_fp)
                ref_info["direct_check"] = plan
                # A changed ceiling can affect style and hard scores. Require
                # independent short evidence before calling a substitution.
                if (plan["different_limits"] and verdict == "FAKE_SPOOFED"
                        and fuse_verification_verdict(
                            st_cmp, tok_cmp, {}, target_fp.protocol_dna, api_tail_cmp=api_tail_cmp,
                        )[0] != "FAKE_SPOOFED"):
                    plan["long_review"] = True
                    verdict, confidence = "SUSPICIOUS_MODIFIED", 0.0
                    summary_zh = "长题输出上限与原配置不同，移除长题后告警不成立。请复核短答。"
                    summary_en = (
                        "The long-task ceiling changed. The alert did not persist without "
                        "long tasks. Review the short answers."
                    )
                # A retained input may complete the panel, but must not create
                # a count-driven alarm by itself. Removing the baseline removes
                # all deltas. Preserve the separate long-ceiling guard as well.
                truncation = t_stats.get("tokenizer_truncation", {})
                if verdict == "FAKE_SPOOFED" and truncation.get("input_retained"):
                    (probe,) = truncation["probes"]
                    reduced = {}
                    if probe != "__baseline__":
                        tok = target_fp.tokenizer.model_copy(deep=True)
                        tok.deltas.pop(probe)
                        reduced = compare_tokenizer_profiles(tok, ref.tokenizer)
                    if fuse_verification_verdict(
                        st_cmp, reduced, {} if plan["different_limits"] else style_cmp,
                        target_fp.protocol_dna, None if plan["different_limits"] else hard_cmp,
                        api_tail_cmp, sampling_mismatch=ref_sampling_mismatch,
                    )[0] != "FAKE_SPOOFED":
                        plan["count_review"] = True
                        verdict, confidence = "SUSPICIOUS_MODIFIED", 0.0
                        summary_zh = "去掉截断项的输入计数后，告警证据不足。请独立复测分词计数。"
                        summary_en = (
                            "The alert depended on an input count from a truncated reply. "
                            "Check token counts in a fresh scan."
                        )
            # Confirm the strong warning needs the count layer before considering
            # any disagreement. Retain the original measurements and red flags.
            if (verdict == "FAKE_SPOOFED" and coded(ref) and not ref_sampling_mismatch
                    and not _defer_attribution(st_cmp, "SUSPICIOUS_MODIFIED")
                    and any(s.name == "tokenizer" and s.status == "fail" for s in layers)):
                without_counts = fuse_verification_verdict(
                    st_cmp, {}, style_cmp, target_fp.protocol_dna, hard_cmp, api_tail_cmp,
                )[0]
                if without_counts != "FAKE_SPOOFED" and (
                    conflict := metering_review(target_fp, ref, candidates, st_cmp)
                ):
                    ref_info["metering_review"] = {**conflict, "without_counts": without_counts}
                    verdict, confidence = "SUSPICIOUS_MODIFIED", 0.0
                    summary_zh = (
                        "短答有偏移，但逐一移除任意一道题后，仍最接近声明型号。"
                        "分词计数指向其他厂商，两项证据有分歧。建议核对网关计量并用独立样本复测，暂不判断换模。"
                    )
                    summary_en = (
                        "Short answers shifted but still favor the claim after dropping each prompt. "
                        "Token counts point to a different provider. Check gateway metering and "
                        "retest independently before inferring substitution."
                    )
            if _defer_attribution(st_cmp, verdict):
                decision = assess_identification(
                    closest_models, distribution_shift=True,
                    mixed_backend=target_fp.protocol_dna.mixed_backend_suspect,
                    sampling_mismatch=ref_sampling_mismatch,
                )
            if verdict == "SUSPICIOUS_MODIFIED" and not ref_sampling_mismatch:
                precision = registry_precision(target_fp, ref, candidates, st_cmp)
                if precision is not None:
                    ref_info["routing_precision"] = precision
                    zh, en = precision_note(precision)
                    summary_zh += zh
                    summary_en += en
            ref_tasks = task_coverage(ref)
            ref_info["tasks"] = ref_tasks
            if ref_tasks["limited"]:
                note_zh = (
                    f"参考指纹仅适合筛查差异。完整行为题 {ref_tasks['behavior_completed']}/{ref_tasks['behavior_total']}，"
                    f"完整难题 {ref_tasks['hard_completed']}/{ref_tasks['hard_total']}。请更换基准或做实时对照。"
                )
                note_en = (
                    f"The reference only supports drift screening. Complete behavior tasks "
                    f"{ref_tasks['behavior_completed']}/{ref_tasks['behavior_total']}, hard tasks "
                    f"{ref_tasks['hard_completed']}/{ref_tasks['hard_total']}. Use another reference or live A/B."
                )
                if verdict == "VERIFIED_GENUINE":
                    verdict, confidence, comp_sim = "INCONCLUSIVE", 0.0, None
                if verdict == "INCONCLUSIVE" and not ref_sampling_mismatch and st_cmp["sufficient_data"]:
                    summary_zh, summary_en = note_zh, note_en
                else:
                    summary_zh += " " + note_zh
                    summary_en += " " + note_en
            if match_settings:
                ref_info["matched_settings"] = True
            if coded(ref):
                check = sibling_check(
                    target_fp, ref, candidates,
                    unstable=bool(st_cmp["within_scan"].get("suspect")) or not st_cmp["sufficient_data"],
                )
                if check is not None:
                    ref_info["sibling_check"] = check
                ref_info["library_version"] = next(
                    row._release_version for row in ref.single_token.values() if isinstance(row, CodedRow)
                )
            ref_info.update({
                "type": "registry", "profile_id": ref.profile_id, "model_id": ref.model_id,
                "family": ref.family, "display_name": ref.display_name, "created_at": ref.created_at,
                "source": ref.source, "probe_pack_version": ref.probe_pack_version,
                "sampling_settings": ref.sampling_settings,
                "sampling_mismatch": ref_sampling_mismatch,
            })
        else:
            summary_zh = f"缺少 `{claimed}` 的唯一匹配基准，无法核验该声明。请指定官方模型做实时对照。"
            summary_en = f"No unique reference for `{claimed}`. Use a live comparison."
            if local_tok is not None:
                tok_cmp = compare_tokenizer_profiles(target_fp.tokenizer, local_tok)
                if tok_cmp["available"]:
                    comp_sim = tok_cmp["similarity"]
                    layers.append(LayerScore(
                        name="tokenizer", score=comp_sim, distance=tok_cmp["distance"], weight=1.0,
                        status="warn" if tok_cmp["rel_l1_error"] > 0.05 else "pass",
                        summary_zh="仅比较本地 o200k_base 计数，分词器差异无法单独核验身份。",
                        summary_en="Local o200k_base comparison only. Counts alone cannot verify identity.",
                        details={k: v for k, v in tok_cmp.items() if k != "comparisons"},
                    ))
                    ref_info["type"] = "local_tokenizer"

        if ranges and pair:
            initial = t_stats["total_calls"]
            native = isinstance(ranges, native_usage.Panel)
            limit = native_usage.LIMIT if native else reasoning.LIMIT
            label = "输出用量复核" if native else "推理用量复核"

            def extra_progress(count):
                _emit(progress_cb, {
                    "stage": "reasoning", "target": "目标接口", "done": initial + count,
                    "total": initial + limit,
                    "message": f"{label} ({count}/{limit})",
                })

            candidate = ref_info["signed_pair"]["candidate"]
            with self.client.use_reference(target_endpoint, pair[0], pair=True) as metered:
                check_usage = native_usage.check if native else reasoning.check
                info = await check_usage(self.client, metered, candidate, ranges, extra_progress)
            info["summary_zh"] = reasoning.describe(info)
            info["summary_en"] = reasoning.describe(info, english=True)
            ref_info["reasoning_check"] = info
            # This extra diagnostic never participates in ranking, scoring or attribution.
            t_stats["reasoning_calls"] = info["requests"]
            t_stats["total_calls"] += info["requests"]
            for key, field in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
                t_stats[key] = t_stats.get(key, 0) + info[field]
            t_stats["error_count"] += int(info["reason"] in ("request", "malformed"))
            t_stats["duration_s"] = round(time.perf_counter() - t0, 2)
            _emit(progress_cb, {
                "stage": "reasoning", "target": "目标接口", "done": t_stats["total_calls"],
                "total": t_stats["total_calls"], "message": info["summary_zh"],
            })

        report = VerificationReport(
            report_id=f"rep_{uuid.uuid4().hex[:10]}",
            mode=mode_label,  # type: ignore[arg-type]
            claimed_model=target_endpoint.model,
            target_base_url=target_endpoint.safe_url(),
            verdict=verdict,
            confidence=confidence,
            composite_similarity=comp_sim,
            layers=layers,
            red_flags=red_flags,
            summary_zh=summary_zh,
            summary_en=summary_en,
            identification=decision if closest_models or identify_only else None,
            closest_families=closest_families[:6],
            closest_models=closest_models[:6],
            probe_stats={
                **t_stats,
                "depth": depth,
                "diagnostics": {
                    "target": {
                        **target_pf,
                        **t_stats["sampling_settings"],
                        "total_calls": t_stats["total_calls"],
                        "usable_answers": t_stats["usable_answers"],
                        "rejected_answers": t_stats["rejected_answers"],
                        "sample_errors": t_stats["sample_errors"],
                        "error_count": t_stats["error_count"],
                        "empty_count": t_stats["empty_count"],
                    }
                },
            },
            per_probe_jsd=st_cmp.get("per_probe", []),
            tokenizer_comparison=tok_cmp.get("comparisons", []),
            hard_probe_comparison=hard_cmp.get("per_task", []),
            api_tail=api_tail_cmp,
            reference_info=ref_info,
        )
        anchor = ref
        stable = bool(st_cmp.get("sufficient_data")) and not _defer_attribution(st_cmp, verdict)
        if identify_only and closest_models:
            # The long answers may themselves have caused a refusal. Still show
            # the task comparison against a well supported short-answer leader.
            top = closest_models[0]
            if (top.sufficient_data and top.permutation_p is not None and 0.05 <= top.permutation_p <= 1
                and not top.conflicting_model_id and not top.sampling_mismatch
                and top.reference_gap not in ("settings", "controls", "tokenizer")
                and top.answer_overlap is not None and top.answer_overlap >= 0.5):
                anchor = next((p for p in candidates if p.profile_id == top.profile_id
                               and (not pair or p.family == pair[0].family)), None)
                stable = not t_stats.get("within_scan", {}).get("suspect")
        if anchor is not None:
            task_refs = candidates
            if pair and ref_info.get("identification_library_version") == 3:
                paired_anchor = next((p for p in pair if p.profile_id == anchor.profile_id), None)
                if paired_anchor is not None:
                    anchor, task_refs = paired_anchor, list(pair)
            attach_task_routing(report, task_routing(
                target_fp, anchor, task_refs, observed=t_observed,
                check=ref_info.get("sibling_check"), stable=stable,
            ))
        if ref is not None and coded(ref):
            attach_count_conflict(report, target_fp, ref, candidates)
            attach_family_review(report, target_fp, ref, candidates)
            if not _defer_attribution(st_cmp, "SUSPICIOUS_MODIFIED"):
                attach_cross_provider(report, target_fp, ref, candidates)
            if ref_info.get("sibling_check", {}).get("reason") == "other":
                lead = sibling_retest(
                    target_fp, ref, candidates, st_cmp, verdict,
                    compare=_compare_layers, observed=t_observed,
                )
                attach_sibling_retest(report, lead)
        if ref is not None:
            attach_prompt_shift(report, target_fp, ref)
            attach_directional_shift(
                report, target_fp, ref, candidates, compare=_compare_layers, observed=t_observed,
            )
            unstable = _defer_attribution(st_cmp, "SUSPICIOUS_MODIFIED")
            if not unstable:
                attach_within_provider(report, target_fp, ref, candidates)
            attach_retest_detail(report, target_fp, ref, candidates, unstable=unstable)
            attach_direct_substitution(report, target_fp, ref, candidates)
            attach_fixed_contrast(report, target_fp, ref, candidates)
        if ref is not None and ref_sampling_mismatch and not match_settings:
            if repeat_check:
                attach_settings_review(report, target_fp, ref, candidates, allow_repeat=True)
            else:
                attach_settings_review(report, target_fp, ref, candidates)
                if check_windows and observation is not None:
                    await asyncio.to_thread(
                        single_pass.attach, report, target_fp, snapshot, order, observation
                    )
        if repeat_check:
            repeat_scope = (
                self.client.use_capabilities(target_endpoint, alias_caps)
                if alias_caps is not None else nullcontext(target_endpoint)
            )
            with repeat_scope as repeat_target:
                await repeat_run.run(
                    self, repeat_target, report, target_fp, t_stats, snapshot, observation, progress_cb, t0
                )
        if plan:
            attach_retest_contrast(report, target_fp, ref, candidates)
            attach_answer_review(report, target_fp)
            tasks = plan["tasks"]
            report.summary_zh += (
                f" 直接替换核验使用 V3 短答参数，长题上限 {DIRECT_LONG_LIMIT:,} Token。"
                f"完整行为题 {tasks['behavior_completed']}/6、难题 {tasks['hard_completed']}/4。"
            )
            report.summary_en += (
                f" Direct check used V3 short-answer settings and {DIRECT_LONG_LIMIT:,} tokens per long task."
                f" Completed {tasks['behavior_completed']}/6 behavior and {tasks['hard_completed']}/4 hard tasks."
            )
            if plan["different_limits"]:
                report.summary_zh += " 长题上限与常规签名核验不同，可能影响评分。"
                report.summary_en += " The changed long-task limits may affect scores."
            if truncation := t_stats.get("tokenizer_truncation"):
                plan["tokenizer_truncation"] = truncation
                n = truncation["measured_deltas"]
                if truncation["input_retained"]:
                    report.summary_zh += f" 一次分词回复截断，仅使用接口实报的输入计数，已测得 {n}/12 项分词增量。"
                    report.summary_en += f" One tokenizer reply was cut short. Only its reported input count was used. Measured {n}/12 token deltas."
                else:
                    report.summary_zh += f" 分词回复截断，未采用截断项的计数，已测得 {n}/12 项分词增量。"
                    report.summary_en += f" Counts on truncated tokenizer replies were excluded. Measured {n}/12 token deltas."
        if pair:
            attach_pair_review(report)
            if ranges is not None:
                attach_pair_consistency(report, target_fp, pair)
        return _sanitize_report(report, target_endpoint)

    async def identify(
        self,
        target_endpoint: EndpointConfig,
        *,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
        candidate_profiles: list[FingerprintProfile] | None = None,
        recheck_siblings: bool = False,
        signed_pair: bool = False,
        reasoning_check: bool = False,
        usage_check: bool = False,
    ) -> VerificationReport:
        """Rank enrolled references and explicitly abstain on ambiguous identity."""
        return await self.verify_against_registry(
            target_endpoint, depth=depth, progress_cb=progress_cb,
            candidate_profiles=candidate_profiles, mode_label="identify",
            recheck_siblings=recheck_siblings, signed_pair=signed_pair, reasoning_check=reasoning_check,
            usage_check=usage_check,
        )

    async def build_demo_candidates(self, depth: ScanDepth = "standard") -> list[FingerprintProfile]:
        """Build ephemeral in-memory synthetic profiles for Demo Mode (never written to disk!)."""
        demo_client = UnifiedLLMClient(mock_backend=MockLLMBackend(seed=1001))
        demo_engine = VerityProbeEngine(registry=self.registry, client=demo_client, concurrency=16)
        profiles: list[FingerprintProfile] = []
        for persona_id, meta in MOCK_PERSONAS.items():
            ep = EndpointConfig(
                base_url=f"mock://{persona_id}",
                api_key="",
                model=persona_id,
                provider="mock",
            )
            fp, _ = await demo_engine.collect_fingerprint(
                ep,
                depth=depth,
                family=meta["family"],
                display_name=meta["display_name"],
            )
            fp.source = "demo"
            profiles.append(fp)
        return profiles

    async def run_demo(
        self,
        scenario: str = "gpt_as_deepseek",
        *,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
    ) -> VerificationReport:
        """Run a fully offline, clearly labeled simulation demonstrating all 3 stages."""
        candidates = await self.build_demo_candidates(depth=depth)
        demo_client = UnifiedLLMClient(mock_backend=MockLLMBackend(seed=2026))
        demo_engine = VerityProbeEngine(registry=self.registry, client=demo_client, concurrency=16)

        scenario_map = {
            "gpt_as_deepseek": (
                "mock://spoof-gpt-as-deepseek",
                "gpt-6.2-sol",
                "sim-gpt-flagship",
                "模拟场景：中转站宣称 GPT-6.2-Sol，实际偷换成 DeepSeek-V3，且注入了 47 Token 的隐藏提示词",
            ),
            "claude_as_kimi": (
                "mock://spoof-claude-as-kimi",
                "claude-opus-5.5",
                "sim-claude-flagship",
                "模拟场景：中转站宣称 Claude Opus 5.5，实际偷换成 Kimi K2，且注入了 63 Token 的隐藏提示词",
            ),
            "genuine_gpt": (
                "mock://genuine-relay-gpt",
                "sim-gpt-flagship",
                "sim-gpt-flagship",
                "模拟场景：真实转发 GPT Flagship 的中转站（含 38 Token 的隐藏系统提示词，但差分指纹依然通过）",
            ),
            "partial_spoof_25pct": (
                "mock://partial-spoof-gpt-25pct-deepseek",
                "gpt-6-luna",
                "sim-gpt-flagship",
                "模拟场景（API-TAIL）：中转站 75% 走真 GPT、25% 偷换成 DeepSeek，模拟最隐蔽的按比例掺假偷换",
            ),
        }
        if scenario not in scenario_map:
            raise ValueError(f"Unknown demo scenario: {scenario}")
        route, claimed_display, ref_model_id, note = scenario_map[scenario]

        target_ep = EndpointConfig(base_url=route, api_key="", model=claimed_display, provider="mock")
        target_fp, t_stats = await demo_engine.collect_fingerprint(
            target_ep,
            depth=depth,
            label="模拟中转站",
            progress_cb=progress_cb,
        )
        ref_fp = next(p for p in candidates if p.model_id == ref_model_id)

        st_cmp, tok_cmp, style_cmp, hard_cmp, api_tail_cmp = _compare_layers(target_fp, ref_fp, candidates)
        st_cmp["within_scan"] = t_stats.get("within_scan", {})
        verdict, confidence, comp_sim, layers, red_flags, summary_zh, summary_en = fuse_verification_verdict(
            st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp, api_tail_cmp=api_tail_cmp
        )
        closest_families, closest_models = rank_candidate_models(target_fp, candidates)

        return VerificationReport(
            report_id=f"demo_{uuid.uuid4().hex[:8]}",
            mode="demo",
            claimed_model=claimed_display,
            target_base_url=route,
            verdict=verdict,
            confidence=confidence,
            composite_similarity=comp_sim,
            layers=layers,
            red_flags=red_flags,
            summary_zh=f"[模拟演示] {summary_zh}",
            summary_en=f"[Demo Simulation] {summary_en}",
            identification=assess_identification(
                closest_models, mixed_backend=target_fp.protocol_dna.mixed_backend_suspect,
                distribution_shift=_defer_attribution(st_cmp, verdict),
            ) if candidates else None,
            closest_families=closest_families[:5],
            closest_models=closest_models[:5],
            probe_stats={**t_stats, "depth": depth, "note": note},
            per_probe_jsd=st_cmp.get("per_probe", []),
            tokenizer_comparison=tok_cmp.get("comparisons", []),
            hard_probe_comparison=hard_cmp.get("per_task", []),
            api_tail=api_tail_cmp,
            reference_info={
                "type": "demo",
                "scenario": scenario,
                "model_id": ref_fp.model_id,
                "display_name": ref_fp.display_name,
                "note": note,
            },
        )
