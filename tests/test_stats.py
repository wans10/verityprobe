"""Tests for statistical divergence, calibration, fusion, and identification."""

from __future__ import annotations

from modelprint.models import (
    FingerprintProfile,
    ProtocolDNA,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
)
from modelprint.stats import (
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
