"""Tests for statistical divergence, calibration, fusion, and identification."""

from __future__ import annotations

import httpx

from verityprobe.models import (
    FingerprintProfile,
    ProtocolDNA,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
)
from verityprobe.stats import (
    compare_single_token_profiles,
    compare_stylometry_profiles,
    compare_tokenizer_profiles,
    compute_null_jsd_distribution,
    fuse_verification_verdict,
    jensen_shannon_divergence,
    rank_candidate_models,
    rank_probes_by_discriminative_power,
)


def test_jsd_bounds_and_symmetry():
    a = {"42": 10, "73": 5}
    b = {"11": 8, "99": 7}
    assert 0.0 <= jensen_shannon_divergence(a, a) < 1e-9
    d_ab = jensen_shannon_divergence(a, b)
    d_ba = jensen_shannon_divergence(b, a)
    assert abs(d_ab - d_ba) < 1e-9
    assert 0.90 < d_ab <= 1.0


def test_null_jsd_separates_same_from_different():
    ref = {"num_1_100_en": {"42": 40, "73": 30, "37": 20}}
    null_mean, null_std, null_p95 = compute_null_jsd_distribution(
        ref, {"num_1_100_en": 20}, n_simulations=150, seed=7
    )
    assert 0.0 <= null_mean <= null_p95 <= 1.0
    assert null_std > 0.0
    # Disjoint distribution should be far above null p95
    fake_jsd = jensen_shannon_divergence({"88": 15, "12": 5}, ref["num_1_100_en"])
    assert fake_jsd > null_p95 + 0.3


def test_tokenizer_comparison_exact_vs_mismatch():
    ref = TokenizerProfile(
        baseline_prompt_tokens=12,
        deltas={f"p{i}": v for i, v in enumerate([50, 40, 20, 30, 60, 15, 25, 35])},
        available=True,
    )
    same = TokenizerProfile(baseline_prompt_tokens=112, deltas=dict(ref.deltas), available=True)
    diff = TokenizerProfile(
        baseline_prompt_tokens=12,
        deltas={f"p{i}": v for i, v in enumerate([35, 28, 32, 48, 88, 22, 18, 52])},
        available=True,
    )
    cmp_same = compare_tokenizer_profiles(same, ref)
    cmp_diff = compare_tokenizer_profiles(diff, ref)
    assert cmp_same["similarity"] == 1.0
    assert cmp_same["exact_match_ratio"] == 1.0
    assert cmp_diff["rel_l1_error"] > 0.25
    assert cmp_diff["similarity"] < 0.2


def test_verdict_graceful_when_tokenizer_unavailable():
    st_cmp = {
        "available": True,
        "num_probes": 10,
        "mean_jsd": 0.08,
        "null_mean": 0.09,
        "null_std": 0.03,
        "null_p95": 0.14,
        "excess_jsd": -0.01,
        "z_score": -0.3,
        "similarity": 1.0,
    }
    tok_unavailable = {"available": False}
    style_cmp = compare_stylometry_profiles(
        StylometryProfile(features={"a": 0.5, "b": 0.2}),
        StylometryProfile(features={"a": 0.5, "b": 0.2}),
    )
    verdict, conf, comp_sim, layers, _flags, _zh, _en = fuse_verification_verdict(
        st_cmp, tok_unavailable, style_cmp, ProtocolDNA()
    )
    assert verdict == "VERIFIED_GENUINE"
    assert conf > 80.0
    assert comp_sim > 0.95
    weight_sum = sum(layer.weight for layer in layers if layer.available)
    assert abs(weight_sum - 1.0) < 0.01
    tok_layer = next(layer for layer in layers if layer.name == "tokenizer")
    assert tok_layer.status == "skipped"


def test_unlisted_model_without_observations_is_inconclusive():
    dna = ProtocolDNA(
        official_model_exists=False,
        red_flags=["宣称的模型 ID `gpt-6.2-sol` 在官方模型列表中不存在"],
    )
    verdict, conf, _sim, _layers, flags, _zh, _en = fuse_verification_verdict(
        {"available": False}, {"available": False}, {"available": False}, dna
    )
    # An account-scoped (possibly paginated) list without a usable comparison
    # cannot establish whether the underlying model has been substituted.
    assert verdict == "INCONCLUSIVE"
    assert conf == 0.0
    assert len(flags) == 1


def test_rank_candidates_and_discriminative_power():
    def _fp(pid: str, fam: str, model: str, counts: dict[str, int], tok_base: int) -> FingerprintProfile:
        return FingerprintProfile(
            profile_id=pid,
            provider="mock",
            family=fam,  # type: ignore[arg-type]
            model_id=model,
            display_name=model,
            single_token={
                "num_1_100_en": SingleTokenDistribution(
                    probe_id="num_1_100_en", counts=counts, total_trials=sum(counts.values())
                )
            },
            tokenizer=TokenizerProfile(
                baseline_prompt_tokens=10,
                deltas={f"p{i}": tok_base + i for i in range(6)},
                available=True,
            ),
            stylometry=StylometryProfile(features={"f1": 0.5}),
        )

    c1 = _fp("c1", "openai", "gpt-a", {"42": 20}, 20)
    c2 = _fp("c2", "deepseek", "ds-a", {"58": 20}, 50)
    target = _fp("t", "unknown", "relay-x", {"58": 18, "23": 2}, 50)

    families, models = rank_candidate_models(target, [c1, c2])
    assert families[0]["family"] == "deepseek"
    assert models[0].model_id == "ds-a"
    assert models[0].posterior_prob > models[1].posterior_prob

    ranked_probes = rank_probes_by_discriminative_power([c1, c2])
    assert ranked_probes and ranked_probes[0][0] == "num_1_100_en"
    assert ranked_probes[0][1] > 0.8


def test_compare_single_token_profiles_detects_drift():
    p_ref = {
        "num_1_100_en": SingleTokenDistribution(probe_id="num_1_100_en", counts={"42": 20, "73": 10}, total_trials=30),
        "color_en": SingleTokenDistribution(probe_id="color_en", counts={"blue": 25, "teal": 5}, total_trials=30),
    }
    p_fake = {
        "num_1_100_en": SingleTokenDistribution(probe_id="num_1_100_en", counts={"58": 18, "23": 12}, total_trials=30),
        "color_en": SingleTokenDistribution(probe_id="color_en", counts={"crimson": 20, "green": 10}, total_trials=30),
    }
    res_same = compare_single_token_profiles(p_ref, p_ref)
    res_fake = compare_single_token_profiles(p_fake, p_ref)
    assert res_same["similarity"] > 0.9
    assert res_fake["z_score"] > 5.0
    assert res_fake["similarity"] < 0.1


def test_kimi_k3_spoofing_gpt6_luna_triggers_fake_spoofed():
    """Regression test using the exact real-world numbers from the kimi-k3 -> gpt-6-luna test."""
    st_cmp = {
        "available": True,
        "num_probes": 10,
        "mean_jsd": 0.266,
        "null_mean": 0.140,
        "null_std": 0.037,
        "null_p95": 0.200,
        "excess_jsd": 0.126,
        "z_score": 3.4,
        "similarity": 0.571,
    }
    tok_cmp = {
        "available": True,
        "num_probes": 12,
        "rel_l1_error": 0.102,
        "exact_match_ratio": 0.33,
        "cosine_similarity": 0.94,
        "distance": 0.408,
        "similarity": 0.592,
    }
    style_cmp = {
        "available": True,
        "num_features": 20,
        "l1_distance": 0.23,
        "cosine_similarity": 0.72,
        "distance": 0.509,
        "similarity": 0.491,
    }
    hard_cmp = {
        "available": True,
        "num_tasks": 2,
        "target_avg_score": 1.0,
        "ref_avg_score": 1.0,
        "capability_drop": 0.0,
        "mean_score_diff": 0.0,
        "long_context_token_rel_diff": 0.156,
        "long_context_routing_suspect": True,
        "distance": 0.55,
        "similarity": 0.45,
    }
    dna = ProtocolDNA(
        echoed_models=["kimi-k3"],
        model_echo_mismatch=True,
        red_flags=["响应头返回的模型名 `kimi-k3` 与宣称的 `gpt-6-luna` 不一致"],
    )
    verdict, confidence, _sim, layers, flags, _zh, _en = fuse_verification_verdict(
        st_cmp, tok_cmp, style_cmp, dna, hard_cmp=hard_cmp
    )
    assert verdict == "FAKE_SPOOFED"
    assert confidence >= 85.0
    tok_layer = next(layer for layer in layers if layer.name == "tokenizer")
    assert tok_layer.status == "fail"
    assert any("kimi-k3" in f for f in flags)


def test_same_tokenizer_extreme_divergence_triggers_fake_spoofed():
    st_extreme = {
        "available": True,
        "num_probes": 18,
        "paired_answers": 180,
        "coverage": 1.0,
        "diverse_answers": True,
        "sufficient_data": True,
        "mean_jsd": 0.971,
        "null_mean": 0.237,
        "null_std": 0.029,
        "null_p95": 0.285,
        "excess_jsd": 0.734,
        "z_score": 25.68,
        "permutation_p": 0.001,
        "similarity": 0.0,
    }
    tok_match = {
        "available": True,
        "num_probes": 12,
        "rel_l1_error": 0.0,
        "exact_match_ratio": 1.0,
        "cosine_similarity": 1.0,
        "distance": 0.0,
        "similarity": 1.0,
    }
    verdict, conf, _sim, _layers, _flags, _zh, _en = fuse_verification_verdict(
        st_extreme, tok_match, {"available": False}, ProtocolDNA()
    )
    assert verdict == "FAKE_SPOOFED"
    assert conf >= 84.0


def test_corroborated_st_and_style_failure_triggers_fake_spoofed():
    st_fail = {
        "available": True,
        "num_probes": 10,
        "mean_jsd": 0.35,
        "null_mean": 0.14,
        "null_std": 0.04,
        "null_p95": 0.20,
        "excess_jsd": 0.21,
        "z_score": 5.2,
        "permutation_p": 0.002,
        "similarity": 0.30,
    }
    tok_unavailable = {"available": False}
    style_fail = {"available": True, "similarity": 0.35, "distance": 0.65}
    verdict, _conf, _sim, _layers, _flags, _zh, _en = fuse_verification_verdict(
        st_fail, tok_unavailable, style_fail, ProtocolDNA()
    )
    assert verdict == "FAKE_SPOOFED"


def test_history_store_concurrent_writes_and_secret_redaction(tmp_path):
    import threading

    from verityprobe.history import HistoryStore
    from verityprobe.models import VerificationReport

    store = HistoryStore(tmp_path / "history.json")
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            rep = VerificationReport(
                report_id=f"rep-{idx}",
                mode="live_ab",
                verdict="VERIFIED_GENUINE",
                confidence=90.0,
                composite_similarity=0.95,
                claimed_model=f"m-{idx}",
                target_base_url="https://example.test/v1",
                summary_zh="ok",
                summary_en="ok",
                red_flags=[],
                total_requests=10,
                failed_requests=0,
                duration_seconds=1.0,
            )
            store.add_report(rep)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(store.list_summaries()) == 12

    secret_rep = VerificationReport(
        report_id="rep-secret",
        mode="live_ab",
        verdict="SUSPICIOUS_MODIFIED",
        confidence=70.0,
        composite_similarity=0.6,
        claimed_model="gpt-6",
        target_base_url="https://example.test/v1",
        summary_zh="error Bearer sk-proj-1234567890abcdefghijklmnop",
        summary_en="error",
        red_flags=["Auth failed for sk-ant-api03-1234567890abcdefghijkl"],
        total_requests=10,
        failed_requests=1,
        duration_seconds=1.0,
    )
    store.add_report(secret_rep)
    raw = (tmp_path / "history.json").read_text(encoding="utf-8")
    assert "sk-proj-1234567890" not in raw
    assert "sk-ant-api03-1234567890" not in raw
    assert "[REDACTED_SECRET]" in raw


def test_registry_rejects_raw_api_key_values_in_notes(tmp_path):
    import pytest

    from verityprobe.registry import FingerprintRegistry

    reg = FingerprintRegistry(tmp_path / "off", tmp_path / "user")
    fp = FingerprintProfile(
        profile_id="sec-test",
        provider="openai",
        family="openai",
        model_id="gpt-6",
        display_name="gpt-6",
        notes="Bearer sk-proj-1234567890abcdefghijklmnop",
    )
    with pytest.raises(ValueError, match="secret value"):
        reg.save_profile(fp)


def test_registry_concurrent_same_id_save_profile(tmp_path):
    import threading

    from verityprobe.registry import FingerprintRegistry

    reg = FingerprintRegistry(tmp_path / "off", tmp_path / "user")
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        for i in range(25):
            try:
                fp = FingerprintProfile(
                    profile_id="same-id-race",
                    provider="openai",
                    family="openai",
                    model_id="gpt-6",
                    display_name=f"w{worker_id}-{i}",
                )
                reg.save_profile(fp)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert reg.get_profile("same-id-race") is not None


def test_cross_depth_low_target_valid_rate_is_insufficient():
    ref = {
        f"p{i}": SingleTokenDistribution(
            probe_id=f"p{i}", counts={"a": 3, "b": 2}, total_trials=5
        )
        for i in range(10)
    }
    target = {
        f"p{i}": SingleTokenDistribution(
            probe_id=f"p{i}", counts={"a": 3, "b": 2}, total_trials=20, error_count=15
        )
        for i in range(10)
    }
    for i in range(10, 24):
        target[f"p{i}"] = SingleTokenDistribution(
            probe_id=f"p{i}", counts={"a": 3, "b": 2}, total_trials=20, error_count=15
        )
    st = compare_single_token_profiles(target, ref)
    assert st["paired_coverage"] == 1.0
    assert st["target_valid_rate"] == 0.25
    assert st["coverage"] == 0.25
    assert st["sufficient_data"] is False


def test_error_template_rejected_by_normalizer_and_engine():
    from verityprobe.probes.single_token import normalize_single_token_answer

    banner = "Service temporarily unavailable. Retry in 7 seconds. 服务繁忙，请稍后再试。"
    for pid in ("num_1_100_en", "color_en", "city_cn_zh", "surname_zh", "prog_lang_en"):
        assert normalize_single_token_answer(pid, banner) == ""


async def test_truncated_short_answers_rejected_across_protocols():
    from verityprobe.models import EndpointConfig
    from verityprobe.providers import UnifiedLLMClient

    def openai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-trunc",
                "model": "gpt-6",
                "choices": [{"message": {"content": "7"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 16},
            },
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_trunc",
                "model": "claude-opus-5",
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "7"}],
                "usage": {"input_tokens": 10, "output_tokens": 16},
            },
        )

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "7"}]}, "finishReason": "MAX_TOKENS"}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 16},
            },
        )

    for prov, base, handler in [
        ("openai_compat", "https://oai.test/v1", openai_handler),
        ("anthropic", "https://ant.test", anthropic_handler),
        ("gemini", "https://gem.test", gemini_handler),
    ]:
        ep = EndpointConfig(base_url=base, api_key="k", model="m", provider=prov)  # type: ignore[arg-type]
        async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
            resp = await client.complete(ep, "Pick 1-10", max_tokens=16, probe_kind="single_token")
            assert resp.truncated is True
            assert resp.raw_error is not None


def test_attribution_abstains_on_sampling_mismatch_and_conflicting_id():
    from verityprobe.models import IdentificationMatch
    from verityprobe.stats import assess_identification

    m1 = IdentificationMatch(
        profile_id="p1", family="openai", model_id="same-id", display_name="same-id",
        composite_similarity=0.98, jsd_distance=0.05, shared_probes=12, paired_answers=120,
        permutation_p=0.5, sufficient_data=True, compatible=True, sampling_mismatch=False,
    )
    m2 = IdentificationMatch(
        profile_id="p2", family="deepseek", model_id="same-id", display_name="same-id",
        composite_similarity=0.50, jsd_distance=0.45, shared_probes=12, paired_answers=120,
        permutation_p=0.001, sufficient_data=True, compatible=False, sampling_mismatch=False,
    )
    d_conflict = assess_identification([m1, m2])
    assert d_conflict.level == "unknown"
    assert d_conflict.reason == "conflicting_model_id"
    assert d_conflict.model_id is None

    d_mismatch = assess_identification([m1, m2], sampling_mismatch=True)
    assert d_mismatch.level == "unknown"
    assert d_mismatch.reason == "sampling_mismatch"
    assert d_mismatch.model_id is None

    # N04: missing permutation_p must NOT emit a concrete model_id
    m_no_p = m1.model_copy(update={"profile_id": "p-no-p", "model_id": "oai-a", "permutation_p": None, "composite_similarity": 0.96})
    m_sib = m1.model_copy(update={"profile_id": "p-sib", "model_id": "oai-b", "composite_similarity": 0.50, "compatible": False})
    m_other = m2.model_copy(update={"model_id": "ds-b"})
    d_no_p = assess_identification([m_no_p, m_sib, m_other])
    assert d_no_p.level == "family"
    assert d_no_p.model_id is None
    assert d_no_p.reason == "ambiguous_model"

    # P03: non-finite / out-of-range permutation_p must abstain
    for bad_p in (float("nan"), float("inf"), float("-inf"), 1.01, -1.0, 0.04999):
        m_bad_p = m1.model_copy(update={"profile_id": "p-bad", "model_id": "oai-a", "permutation_p": bad_p, "composite_similarity": 0.96})
        d_bad = assess_identification([m_bad_p, m_sib, m_other])
        assert d_bad.level == "family", f"expected family for p={bad_p}"
        assert d_bad.model_id is None, f"expected None model_id for p={bad_p}"
    for ok_p in (0.05, 0.5, 1.0):
        m_ok_p = m1.model_copy(update={"profile_id": "p-ok", "model_id": "oai-a", "permutation_p": ok_p, "composite_similarity": 0.96})
        d_ok = assess_identification([m_ok_p, m_sib, m_other])
        assert d_ok.level == "model_candidate"
        assert d_ok.model_id == "oai-a"


async def test_dynamic_error_and_queue_templates_rejected(tmp_path):
    import json

    from verityprobe.engine import VerityProbeEngine
    from verityprobe.models import EndpointConfig
    from verityprobe.providers import UnifiedLLMClient
    from verityprobe.registry import FingerprintRegistry

    counter = 0

    def dyn_queue_handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        counter += 1
        prompt = json.loads(request.content)["messages"][0]["content"]
        # Healthy preflight response, dynamic queue messages during single-token sampling
        if prompt == "Reply with ONLY the digit 7.":
            txt = "7"
        else:
            sec = (counter % 9) + 1
            txt = f"Please wait. 服务排队，请 {sec} 秒后再试。"
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{counter}",
                "model": "gpt-6",
                "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )

    def custom_dyn_handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        counter += 1
        prompt = json.loads(request.content)["messages"][0]["content"]
        if prompt == "Reply with ONLY the digit 7.":
            txt = "7"
        else:
            txt = f"Proxy queue slot {(counter % 9) + 1} req-{counter:08x}"
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{counter}",
                "model": "gpt-6",
                "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )

    reg = FingerprintRegistry(tmp_path / "off", tmp_path / "usr")
    for label, h in [("queue_zh", dyn_queue_handler), ("custom_dyn", custom_dyn_handler)]:
        ep1 = EndpointConfig(base_url=f"https://{label}.test/v1", api_key="k", model="gpt-6", provider="openai_compat")
        ep2 = EndpointConfig(base_url=f"https://{label}.test/v1", api_key="k", model="gpt-6-ref", provider="openai_compat")
        async with UnifiedLLMClient(transport=httpx.MockTransport(h)) as client:
            eng = VerityProbeEngine(registry=reg, client=client)
            rep = await eng.verify_live_ab(ep1, ep2, depth="quick")
            assert rep.verdict == "INCONCLUSIVE"
            try:
                await eng.enroll_official(ep1, family="openai", depth="quick")
                raise AssertionError(f"{label} should have rejected enrollment")
            except RuntimeError:
                pass


async def test_round3_dynamic_ticket_and_node_templates_rejected(tmp_path):
    import json

    from verityprobe.engine import VerityProbeEngine
    from verityprobe.models import EndpointConfig
    from verityprobe.providers import UnifiedLLMClient
    from verityprobe.registry import FingerprintRegistry

    tickets = ["ABCDEFGH", "KLMNOPQR", "STUVWXYZ", "QWERTYUI", "ASDFGHJK", "ZXCVBNMQ"]
    nodes = ["node-east", "node-west", "node-north", "node-south", "node-core", "node-edge"]

    def make_handler(variant: str):
        counter = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal counter
            counter += 1
            prompt = json.loads(request.content)["messages"][0]["content"]
            if prompt == "Reply with ONLY the digit 7.":
                txt = "7"
            elif variant == "ticket":
                txt = f"Working on it. 正在处理，预计 {(counter % 5) + 1} 分钟。工单 {tickets[counter % len(tickets)]}"
            elif variant == "prefix_node":
                txt = f"[{nodes[counter % len(nodes)]}] upstream status ok pending"
            else:
                txt = f"Custom status banner ticket-{tickets[counter % len(tickets)]}"
            return httpx.Response(
                200,
                json={
                    "id": f"chatcmpl-{counter}",
                    "model": "gpt-6",
                    "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                },
            )

        return handler

    reg = FingerprintRegistry(tmp_path / "off", tmp_path / "usr")
    for variant in ("ticket", "prefix_node", "suffix_ticket"):
        ep1 = EndpointConfig(base_url=f"https://{variant}.test/v1", api_key="k", model="gpt-6", provider="openai_compat")
        ep2 = EndpointConfig(base_url=f"https://{variant}.test/v1", api_key="k", model="gpt-6-ref", provider="openai_compat")
        async with UnifiedLLMClient(transport=httpx.MockTransport(make_handler(variant))) as client:
            eng = VerityProbeEngine(registry=reg, client=client)
            rep = await eng.verify_live_ab(ep1, ep2, depth="quick")
            assert rep.verdict == "INCONCLUSIVE", f"{variant} got {rep.verdict}"
            try:
                await eng.enroll_official(ep1, family="openai", depth="quick")
                raise AssertionError(f"{variant} should have rejected enrollment")
            except RuntimeError:
                pass


def test_cli_inconclusive_hides_raw_100pct_similarity(monkeypatch):
    from rich.console import Console

    import verityprobe.cli as mp_cli
    from verityprobe.models import VerificationReport

    buf = Console(record=True, width=120)
    monkeypatch.setattr(mp_cli, "console", buf)
    rep = VerificationReport(
        report_id="rep_cli_p04",
        mode="live_ab",
        claimed_model="gpt-6",
        target_base_url="https://relay.test/v1",
        verdict="INCONCLUSIVE",
        confidence=0.0,
        composite_similarity=1.0,
        summary_zh="有效短答不足，无法核验。",
        summary_en="Inconclusive.",
    )
    mp_cli._render_report(rep)
    rendered = buf.export_text()
    assert "不适用" in rendered
    assert "综合相似度: 100.0%" not in rendered
