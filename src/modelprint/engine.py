"""Core orchestration engine for collecting, enrolling, verifying, and identifying models."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modelprint.config import FAMILY_LABELS, infer_family_from_model_name
from modelprint.models import (
    EndpointConfig,
    FingerprintProfile,
    HardProbeProfile,
    HardProbeResult,
    LayerScore,
    LLMResponse,
    ModelFamily,
    ScanDepth,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
    VerificationReport,
)
from modelprint.probes.behavioral import (
    BEHAVIORAL_PROBES,
    extract_protocol_dna,
    extract_stylometry_features,
)
from modelprint.probes.hard_probes import evaluate_hard_probe, get_hard_probes_for_depth
from modelprint.probes.single_token import get_probes_for_depth, normalize_single_token_answer
from modelprint.probes.tokenizer import (
    BASELINE_PROMPT,
    TOKENIZER_PAYLOADS,
    build_tokenizer_prompt,
    compute_local_tiktoken_profile,
)
from modelprint.providers import MOCK_PERSONAS, MockLLMBackend, UnifiedLLMClient
from modelprint.registry import FingerprintRegistry
from modelprint.stats import (
    compare_hard_probe_profiles,
    compare_single_token_profiles,
    compare_stylometry_profiles,
    compare_tokenizer_profiles,
    compute_api_tail_audit,
    compute_self_split_half_jsd,
    fuse_verification_verdict,
    rank_candidate_models,
)

ProgressCallback = Callable[[dict[str, Any]], None]


def _emit(cb: ProgressCallback | None, event: dict[str, Any]) -> None:
    if cb is not None:
        cb(event)


def _slug(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value).strip("_")


class ModelPrintEngine:
    """High-level async engine orchestrating the 3-layer fingerprinting pipeline."""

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
    ) -> tuple[FingerprintProfile, dict[str, Any]]:
        """Run Layer 1 (Single-Token), Layer 2 (Tokenizer), and Layer 3 (Behavioral) probes."""
        t_start = time.perf_counter()
        st_probes, trials_per_probe = get_probes_for_depth(depth)
        tok_ids = list(TOKENIZER_PAYLOADS.keys())
        beh_probes = BEHAVIORAL_PROBES
        hard_probes = get_hard_probes_for_depth(depth)

        local_total = len(st_probes) * trials_per_probe + (1 + len(tok_ids)) + len(beh_probes) + len(hard_probes)
        overall_total = progress_total_override or local_total
        done_count = progress_offset

        sem = asyncio.Semaphore(self.concurrency)
        all_responses: list[LLMResponse] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        error_count = 0
        empty_count = 0
        sample_errors: list[str] = []

        def _record(resp: LLMResponse) -> None:
            nonlocal total_prompt_tokens, total_completion_tokens, error_count, empty_count, done_count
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
            tok_prompt_counts[key] = resp.prompt_tokens if not resp.raw_error else None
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

        tok_tasks = [_run_tok("__baseline__", BASELINE_PROMPT)] + [
            _run_tok(pid, build_tokenizer_prompt(pid)) for pid in tok_ids
        ]
        await asyncio.gather(*tok_tasks)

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
            available=baseline_pt is not None and len(deltas) >= 6,
        )

        # 2) Layer 3: Behavioral stylometry
        beh_outputs: dict[str, str] = {}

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
            if not resp.raw_error and resp.text:
                beh_outputs[probe_id] = resp.text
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
        await asyncio.gather(*beh_tasks)

        stylometry_profile = StylometryProfile(
            features=extract_stylometry_features(beh_outputs),
            sample_outputs={k: v[:280] for k, v in beh_outputs.items()},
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
            if not resp.raw_error:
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
        await asyncio.gather(*hard_tasks)

        hard_avg = (
            round(sum(r.score for r in hard_results.values()) / len(hard_results), 4)
            if hard_results
            else 0.0
        )
        hard_profile = HardProbeProfile(
            results=hard_results,
            avg_score=hard_avg,
            long_context_prompt_tokens=long_ctx_tokens,
            available=bool(hard_results),
        )

        # 4) Layer 1: Single-token distribution probes (largest batch runs last)
        st_counts: dict[str, dict[str, int]] = {p.probe_id: {} for p in st_probes}
        st_errors: dict[str, int] = {p.probe_id: 0 for p in st_probes}
        st_prompt_tokens: dict[str, set[int]] = {p.probe_id: set() for p in st_probes}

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
            _record(resp)
            if resp.raw_error:
                st_errors[probe_id] += 1
            else:
                if resp.prompt_tokens is not None and resp.prompt_tokens > 0:
                    st_prompt_tokens[probe_id].add(int(resp.prompt_tokens))
                ans = normalize_single_token_answer(probe_id, resp.text)
                if ans:
                    st_counts[probe_id][ans] = st_counts[probe_id].get(ans, 0) + 1
                else:
                    st_errors[probe_id] += 1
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

        st_tasks = [_run_st(p.probe_id, p.prompt) for p in st_probes for _ in range(trials_per_probe)]
        await asyncio.gather(*st_tasks)

        protocol_dna = extract_protocol_dna(
            all_responses,
            claimed_model=endpoint.model,
            official_models_set=official_models_set,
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
                f"检测到同题多后端抖动：{oscillating_probes} 个探针在完全相同的提示词下返回了不同的 prompt_tokens，强烈提示中转站正在按比例混合路由多个不同模型！"
            )

        inferred_family = family or infer_family_from_model_name(endpoint.model)
        profile_id = f"{inferred_family}_{_slug(endpoint.model)}_{depth}"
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
            source="demo" if endpoint.provider == "mock" else "user",
        )

        stats = {
            "total_calls": len(all_responses),
            "error_count": error_count,
            "empty_count": empty_count,
            "sample_errors": sample_errors,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "duration_s": round(time.perf_counter() - t_start, 2),
        }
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
        profile.self_jsd_baseline = compute_self_split_half_jsd(profile.single_token)
        profile.notes = notes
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
        return VerificationReport(
            report_id=f"rep_{uuid.uuid4().hex[:10]}",
            mode=mode,  # type: ignore[arg-type]
            claimed_model=claimed_model,
            target_base_url=target_endpoint.safe_url(),
            verdict="INCONCLUSIVE",
            confidence=0.0,
            composite_similarity=0.0,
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

    async def verify_live_ab(
        self,
        target_endpoint: EndpointConfig,
        official_endpoint: EndpointConfig,
        *,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
    ) -> VerificationReport:
        """Phase 1 flagship feature: live dual-blind comparison against an official API key."""
        t0 = time.perf_counter()
        st_probes, trials = get_probes_for_depth(depth)
        hard_probes = get_hard_probes_for_depth(depth)
        per_side_calls = len(st_probes) * trials + 1 + len(TOKENIZER_PAYLOADS) + len(BEHAVIORAL_PROBES) + len(hard_probes)
        total_calls = per_side_calls * 2

        _emit(progress_cb, {"stage": "preflight", "done": 0, "total": total_calls, "message": "正在校验官方模型列表并预检双端连通性..."})
        official_models = await self.client.list_models(official_endpoint)

        official_exists = (
            official_models is None
            or official_endpoint.model.strip().lower() in {m.lower() for m in official_models}
        )

        # Fail-fast 1-call preflight on both endpoints before burning 398 requests!
        if official_exists:
            target_pf, official_pf = await asyncio.gather(
                self.client.preflight(target_endpoint),
                self.client.preflight(official_endpoint),
            )
            pf_diagnostics: dict[str, Any] = {"target": target_pf, "official": official_pf}
        else:
            target_pf = await self.client.preflight(target_endpoint)
            official_pf = None
            pf_diagnostics = {"target": target_pf}

        pf_flags: list[str] = []
        if not target_pf["ok"]:
            pf_flags.append(f"中转站预检失败：{target_pf['error']}")
        if official_pf is not None and not official_pf["ok"]:
            pf_flags.append(f"官方对照预检失败（{official_endpoint.model}）：{official_pf['error']}")

        # If either endpoint fails preflight when we need it, abort immediately with exact diagnostics
        if pf_flags and (official_exists or not target_pf["ok"]):
            return self._preflight_abort_report(
                mode="live_ab",
                claimed_model=target_endpoint.model,
                target_endpoint=target_endpoint,
                depth=depth,
                diagnostics=pf_diagnostics,
                red_flags=pf_flags,
                duration_s=time.perf_counter() - t0,
            )

        # Probe target and official concurrently (true dual-blind run!)
        target_task = self.collect_fingerprint(
            target_endpoint,
            depth=depth,
            label="中转站",
            official_models_set=official_models,
            progress_cb=progress_cb,
            progress_offset=0,
            progress_total_override=total_calls,
        )
        if official_exists:
            official_task = self.collect_fingerprint(
                official_endpoint,
                depth=depth,
                label="官方对照",
                official_models_set=official_models,
                progress_cb=progress_cb,
                progress_offset=per_side_calls,
                progress_total_override=total_calls,
            )
            (target_fp, t_stats), (official_fp, o_stats) = await asyncio.gather(target_task, official_task)
            st_cmp = compare_single_token_profiles(target_fp.single_token, official_fp.single_token, is_live_ab=True)
            tok_cmp = compare_tokenizer_profiles(target_fp.tokenizer, official_fp.tokenizer)
            style_cmp = compare_stylometry_profiles(target_fp.stylometry, official_fp.stylometry)
            hard_cmp = compare_hard_probe_profiles(target_fp.hard_probes, official_fp.hard_probes)
            api_tail_cmp = compute_api_tail_audit(target_fp.single_token, official_fp.single_token)
            ref_info = {
                "type": "live_official",
                "model_id": official_fp.model_id,
                "family": official_fp.family,
                "base_url": official_endpoint.safe_url(),
            }
            pf_diagnostics["target"] = {**target_pf, "sample_errors": t_stats["sample_errors"], "error_count": t_stats["error_count"], "empty_count": t_stats["empty_count"]}
            pf_diagnostics["official"] = {**(official_pf or {}), "sample_errors": o_stats["sample_errors"], "error_count": o_stats["error_count"], "empty_count": o_stats["empty_count"]}
            probe_stats = {
                "total_calls": t_stats["total_calls"] + o_stats["total_calls"],
                "error_count": t_stats["error_count"] + o_stats["error_count"],
                "empty_count": t_stats["empty_count"] + o_stats["empty_count"],
                "prompt_tokens": t_stats["prompt_tokens"] + o_stats["prompt_tokens"],
                "completion_tokens": t_stats["completion_tokens"] + o_stats["completion_tokens"],
                "duration_s": round(time.perf_counter() - t0, 2),
                "depth": depth,
                "target": t_stats,
                "official": o_stats,
                "diagnostics": pf_diagnostics,
            }
        else:
            target_fp, t_stats = await target_task
            st_cmp = {"available": False, "per_probe": []}
            tok_cmp = {"available": False, "comparisons": []}
            style_cmp = {"available": False}
            hard_cmp = {"available": False, "per_task": []}
            api_tail_cmp = {"available": False}
            ref_info = {
                "type": "official_model_list",
                "model_id": official_endpoint.model,
                "base_url": official_endpoint.safe_url(),
                "official_model_count": len(official_models or set()),
            }
            pf_diagnostics["target"] = {**target_pf, "sample_errors": t_stats["sample_errors"], "error_count": t_stats["error_count"], "empty_count": t_stats["empty_count"]}
            probe_stats = {
                **t_stats,
                "duration_s": round(time.perf_counter() - t0, 2),
                "depth": depth,
                "diagnostics": pf_diagnostics,
            }

        verdict, confidence, comp_sim, layers, red_flags, summary_zh, summary_en = fuse_verification_verdict(
            st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp, api_tail_cmp=api_tail_cmp
        )
        if t_stats["sample_errors"]:
            red_flags.append(f"中转站部分探针失败（{t_stats['error_count']} 次）：{t_stats['sample_errors'][0]}")
        if official_exists and o_stats["sample_errors"]:
            red_flags.append(f"官方对照部分探针失败（{o_stats['error_count']} 次）：{o_stats['sample_errors'][0]}")

        # Also attempt Phase 2/3 identification against any enrolled fingerprints in registry
        candidates = self.registry.list_profiles()
        closest_families, closest_models = rank_candidate_models(target_fp, candidates)

        return VerificationReport(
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
            closest_families=closest_families[:5],
            closest_models=closest_models[:5],
            probe_stats=probe_stats,
            per_probe_jsd=st_cmp.get("per_probe", []),
            tokenizer_comparison=tok_cmp.get("comparisons", []),
            hard_probe_comparison=hard_cmp.get("per_task", []),
            api_tail=api_tail_cmp,
            reference_info=ref_info,
        )

    async def verify_against_registry(
        self,
        target_endpoint: EndpointConfig,
        *,
        claimed_model: str | None = None,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
        candidate_profiles: list[FingerprintProfile] | None = None,
        mode_label: str = "registry",
    ) -> VerificationReport:
        """Verify target against enrolled registry fingerprint (plus local tiktoken fallback)."""
        claimed = claimed_model or target_endpoint.model
        t0 = time.perf_counter()
        _emit(progress_cb, {"stage": "preflight", "done": 0, "total": 100, "message": "正在预检目标接口连通性..."})
        target_pf = await self.client.preflight(target_endpoint)
        if not target_pf["ok"]:
            return self._preflight_abort_report(
                mode=mode_label,
                claimed_model=claimed,
                target_endpoint=target_endpoint,
                depth=depth,
                diagnostics={"target": target_pf},
                red_flags=[f"目标接口预检失败：{target_pf['error']}"],
                duration_s=time.perf_counter() - t0,
            )

        target_fp, t_stats = await self.collect_fingerprint(
            target_endpoint,
            depth=depth,
            label="目标接口",
            progress_cb=progress_cb,
        )
        candidates = candidate_profiles if candidate_profiles is not None else self.registry.list_profiles()

        ref_profile: FingerprintProfile | None = None
        claimed_lower = claimed.strip().lower()
        for p in candidates:
            if p.model_id.lower() == claimed_lower:
                ref_profile = p
                break

        closest_families, closest_models = rank_candidate_models(target_fp, candidates)

        hard_cmp: dict[str, Any] = {"available": False, "per_task": []}
        api_tail_cmp: dict[str, Any] = {"available": False}
        if ref_profile is not None:
            st_cmp = compare_single_token_profiles(target_fp.single_token, ref_profile.single_token)
            tok_cmp = compare_tokenizer_profiles(target_fp.tokenizer, ref_profile.tokenizer)
            style_cmp = compare_stylometry_profiles(target_fp.stylometry, ref_profile.stylometry)
            hard_cmp = compare_hard_probe_profiles(target_fp.hard_probes, ref_profile.hard_probes)
            api_tail_cmp = compute_api_tail_audit(target_fp.single_token, ref_profile.single_token)
            verdict, confidence, comp_sim, layers, red_flags, summary_zh, summary_en = fuse_verification_verdict(
                st_cmp, tok_cmp, style_cmp, target_fp.protocol_dna, hard_cmp=hard_cmp, api_tail_cmp=api_tail_cmp
            )
            ref_info = {
                "type": "registry",
                "profile_id": ref_profile.profile_id,
                "model_id": ref_profile.model_id,
                "family": ref_profile.family,
                "display_name": ref_profile.display_name,
            }
        else:
            # No exact enrolled profile: check local tiktoken for OpenAI claims & run family identification
            inferred_fam = infer_family_from_model_name(claimed)
            tok_cmp = {"available": False, "comparisons": []}
            local_tok_used = False
            if inferred_fam == "openai" and target_fp.tokenizer.available:
                local_tok = compute_local_tiktoken_profile("o200k_base", allow_download=False)
                if local_tok is not None:
                    tok_cmp = compare_tokenizer_profiles(target_fp.tokenizer, local_tok)
                    local_tok_used = True

            red_flags = list(target_fp.protocol_dna.red_flags)
            layers: list[LayerScore] = []
            if local_tok_used:
                rel_err = float(tok_cmp["rel_l1_error"])
                sim = float(tok_cmp["similarity"])
                tok_fail = rel_err > 0.15
                layers.append(
                    LayerScore(
                        name="tokenizer",
                        available=True,
                        score=sim,
                        distance=round(1.0 - sim, 4),
                        weight=1.0,
                        status="fail" if tok_fail else "pass",
                        summary_zh=(
                            f"与 OpenAI 官方 o200k_base 本地词表差分不匹配 (相对误差 {rel_err:.1%})。"
                            if tok_fail
                            else f"与 OpenAI 官方 o200k_base 本地词表差分吻合 (相对误差 {rel_err:.1%})。"
                        ),
                        summary_en=(
                            f"Mismatch vs local OpenAI o200k_base tokenizer (rel error {rel_err:.1%})."
                            if tok_fail
                            else f"Matches local OpenAI o200k_base tokenizer (rel error {rel_err:.1%})."
                        ),
                        details={k: v for k, v in tok_cmp.items() if k != "comparisons"},
                    )
                )
                if tok_fail:
                    verdict = "FAKE_SPOOFED"
                    confidence = round(min(96.0, 82.0 + rel_err * 30.0), 1)
                    comp_sim = sim
                    summary_zh = f"高度疑似假模型：宣称 OpenAI 模型 `{claimed}`，但词表差分指纹与 o200k_base 明显不符。"
                    summary_en = f"Likely spoofed: claimed OpenAI `{claimed}` mismatches local o200k_base tokenizer."
                    red_flags.append(summary_zh)
                else:
                    verdict = "INCONCLUSIVE"
                    confidence = 55.0
                    comp_sim = sim
                    summary_zh = f"本地指纹库暂无 `{claimed}` 的完整官方样本，但词表与 OpenAI o200k_base 一致。建议填写官Key进行实时双盲对照。"
                    summary_en = f"No enrolled profile for `{claimed}`, though tokenizer matches o200k_base. Use live official key comparison for full verification."
            else:
                verdict = "INCONCLUSIVE"
                confidence = 30.0
                comp_sim = 0.5
                summary_zh = f"本地指纹库中尚无 `{claimed}` 的官方基准指纹。请先在“官Key指纹采集”中录入，或启用“官Key实时双盲对照”。"
                summary_en = f"No official reference fingerprint found for `{claimed}`. Enroll it first or run live A/B comparison."

            st_cmp = {"available": False, "per_probe": []}
            ref_info = {"type": "none", "note": f"No enrolled profile for {claimed}"}

        return VerificationReport(
            report_id=f"rep_{uuid.uuid4().hex[:10]}",
            mode=mode_label,  # type: ignore[arg-type]
            claimed_model=claimed,
            target_base_url=target_endpoint.safe_url(),
            verdict=verdict,
            confidence=confidence,
            composite_similarity=comp_sim,
            layers=layers,
            red_flags=red_flags,
            summary_zh=summary_zh,
            summary_en=summary_en,
            closest_families=closest_families[:5],
            closest_models=closest_models[:5],
            probe_stats={
                **t_stats,
                "depth": depth,
                "diagnostics": {
                    "target": {
                        **target_pf,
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

    async def identify(
        self,
        target_endpoint: EndpointConfig,
        *,
        depth: ScanDepth = "standard",
        progress_cb: ProgressCallback | None = None,
        candidate_profiles: list[FingerprintProfile] | None = None,
    ) -> VerificationReport:
        """Stage 2 + Stage 3: identify the most likely model family and exact model ID."""
        t0 = time.perf_counter()
        _emit(progress_cb, {"stage": "preflight", "done": 0, "total": 100, "message": "正在预检未知接口连通性..."})
        target_pf = await self.client.preflight(target_endpoint)
        if not target_pf["ok"]:
            return self._preflight_abort_report(
                mode="identify",
                claimed_model=target_endpoint.model,
                target_endpoint=target_endpoint,
                depth=depth,
                diagnostics={"target": target_pf},
                red_flags=[f"目标接口预检失败：{target_pf['error']}"],
                duration_s=time.perf_counter() - t0,
            )

        target_fp, t_stats = await self.collect_fingerprint(
            target_endpoint,
            depth=depth,
            label="未知接口",
            progress_cb=progress_cb,
        )
        candidates = candidate_profiles if candidate_profiles is not None else self.registry.list_profiles()
        closest_families, closest_models = rank_candidate_models(target_fp, candidates)

        if closest_models:
            top = closest_models[0]
            fam_label = FAMILY_LABELS.get(top.family, {"zh": top.family, "en": top.family})
            summary_zh = (
                f"最有可能的家族是 {fam_label['zh']}（置信度 {top.posterior_prob:.1%}），"
                f"最接近的具体模型 ID 为 `{top.model_id}`（综合相似度 {top.composite_similarity:.1%}）。"
            )
            summary_en = (
                f"Top family: {fam_label['en']} ({top.posterior_prob:.1%}); "
                f"closest model ID: `{top.model_id}` (similarity {top.composite_similarity:.1%})."
            )
            confidence = round(top.posterior_prob * 100.0, 1)
            comp_sim = top.composite_similarity
            verdict = "VERIFIED_GENUINE" if top.composite_similarity >= 0.72 else "INCONCLUSIVE"
            ref_info: dict[str, Any] = {
                "type": "identify",
                "candidates_compared": len(candidates),
                "top_model_id": top.model_id,
            }
        else:
            summary_zh = "本地指纹库为空，无法进行溯源匹配。请先使用官Key采集至少 2 个官方模型指纹。"
            summary_en = "Registry is empty. Enroll official model fingerprints first to enable identification."
            confidence = 0.0
            comp_sim = 0.0
            verdict = "INCONCLUSIVE"
            ref_info = {"type": "identify", "candidates_compared": 0}

        return VerificationReport(
            report_id=f"id_{uuid.uuid4().hex[:10]}",
            mode="identify",
            claimed_model=target_endpoint.model,
            target_base_url=target_endpoint.safe_url(),
            verdict=verdict,
            confidence=confidence,
            composite_similarity=comp_sim,
            layers=[],
            red_flags=target_fp.protocol_dna.red_flags,
            summary_zh=summary_zh,
            summary_en=summary_en,
            closest_families=closest_families[:6],
            closest_models=closest_models[:6],
            probe_stats={
                **t_stats,
                "depth": depth,
                "diagnostics": {
                    "target": {
                        **target_pf,
                        "sample_errors": t_stats["sample_errors"],
                        "error_count": t_stats["error_count"],
                        "empty_count": t_stats["empty_count"],
                    }
                },
            },
            per_probe_jsd=[],
            tokenizer_comparison=[],
            reference_info=ref_info,
        )

    async def build_demo_candidates(self, depth: ScanDepth = "standard") -> list[FingerprintProfile]:
        """Build ephemeral in-memory synthetic profiles for Demo Mode (never written to disk!)."""
        demo_client = UnifiedLLMClient(mock_backend=MockLLMBackend(seed=1001))
        demo_engine = ModelPrintEngine(registry=self.registry, client=demo_client, concurrency=16)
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
        demo_engine = ModelPrintEngine(registry=self.registry, client=demo_client, concurrency=16)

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
        route, claimed_display, ref_model_id, note = scenario_map.get(
            scenario, scenario_map["gpt_as_deepseek"]
        )

        target_ep = EndpointConfig(base_url=route, api_key="", model=claimed_display, provider="mock")
        target_fp, t_stats = await demo_engine.collect_fingerprint(
            target_ep,
            depth=depth,
            label="模拟中转站",
            progress_cb=progress_cb,
        )
        ref_fp = next(p for p in candidates if p.model_id == ref_model_id)

        st_cmp = compare_single_token_profiles(target_fp.single_token, ref_fp.single_token)
        tok_cmp = compare_tokenizer_profiles(target_fp.tokenizer, ref_fp.tokenizer)
        style_cmp = compare_stylometry_profiles(target_fp.stylometry, ref_fp.stylometry)
        hard_cmp = compare_hard_probe_profiles(target_fp.hard_probes, ref_fp.hard_probes)
        api_tail_cmp = compute_api_tail_audit(target_fp.single_token, ref_fp.single_token)
        # In spoof demos where claimed name differs from echoed, annotate clear demo protocol flag
        if scenario in ("gpt_as_deepseek", "partial_spoof_25pct"):
            target_fp.protocol_dna.model_echo_mismatch = False
        elif scenario == "claude_as_kimi":
            target_fp.protocol_dna.red_flags.append(
                "模拟检测：宣称为 Claude 模型但响应 ID 前缀为 OpenAI/兼容格式 (`chatcmpl-kimi-`)。"
            )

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
