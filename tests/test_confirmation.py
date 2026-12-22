"""Check staged confirmation and the offline family attribution guard."""

from collections import Counter

import pytest

from benchmarks.confirmation import simulate, totals
from benchmarks.routing_simulation import ROUTES, HiddenUsage, endpoint
from verityprobe.engine import VerityProbeEngine
from verityprobe.models import FingerprintProfile, SingleTokenDistribution
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_markdown
from verityprobe.routing import (
    _check_family_markers,
    confirm_routing,
    confirmation_threshold,
    family_counts,
    routing_test,
)


def samples(a, b):
    return {
        f"p{i}": SingleTokenDistribution(
            probe_id=f"p{i}", counts={f"a{i}": a, f"b{i}": b}, total_trials=a + b
        )
        for i in range(10)
    }


def group(a, b):
    return {k: Counter(row.counts) for k, row in samples(a, b).items()}


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (None, None),
        (float("nan"), None),
        (float("inf"), None),
        (-0.1, None),
        (0.005, None),
        (0.006, 0.04),
        (0.02, 0.04),
        (0.02001, 0.01),
        (0.1, 0.01),
        (0.1001, None),
    ],
)
def test_predeclared_confirmation_band(p, expected):
    assert confirmation_threshold(p) == expected


def test_staged_error_allocation_and_missing_signal():
    # Uniform grid of possible p-values. A second test is never run outside its band.
    bound = (
        sum(1 if k <= 5 else confirmation_threshold(k / 1000) or 0 for k in range(1, 1001)) / 1000
    )
    assert bound == pytest.approx(0.0064)
    with pytest.raises(ValueError, match="borderline"):
        confirm_routing(
            samples(9, 3), samples(12, 0), {}, pilot_reference=samples(5, 0), pilot_p=0.5
        )
    result = confirm_routing(
        samples(10, 0), samples(10, 0), {}, pilot_reference=samples(5, 0), pilot_p=0.01
    )
    assert not result["available"] and not result.get("suspect")


@pytest.mark.parametrize(
    "seed,expected,threshold",
    [
        (2, "SUSPICIOUS_MODIFIED", 0.04),
        (7, "VERIFIED_GENUINE", 0.01),
        (16, "VERIFIED_GENUINE", 0.04),
    ],
)
async def test_live_staged_check_with_hidden_usage(tmp_path, seed, expected, threshold):
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=seed)) as client:
        report = await VerityProbeEngine(registry, client).verify_live_ab(
            endpoint(ROUTES["mixed"]), endpoint("official-gpt"), depth="quick", adaptive=True
        )
    routing = report.layers[0].details["routing"]
    fresh = routing["followup"]
    assert routing["threshold"] == 0.005 and fresh["threshold"] == threshold
    assert fresh["suspect"] == (fresh["permutation_p"] <= threshold)
    assert report.verdict == expected and report.probe_stats["total_calls"] == 342
    assert "family_direction" not in routing and "family_evidence" not in routing
    assert f"复测报警线为 {threshold}" in report_to_markdown(report)
    if seed == 2:
        assert 0.005 < fresh["permutation_p"] <= threshold


def test_staged_benchmark_does_not_change_call_counts():
    rows = totals(simulate(3, staged=True, start=5010))
    assert len(rows) == 8
    for row in rows:
        assert row["triggered_before"] == row["triggered_after"]
        assert row["initial_before"] == row["initial_after"]
        assert row["lost"] == 0


def test_excluded_conflicting_model_id_cannot_supply_markers():
    def fp(name, fam):
        return FingerprintProfile(
            profile_id=f"{name}-{fam}",
            family=fam,
            model_id=name,
            display_name=name,
            provider="openai_compat",
            single_token=samples(4, 6),
        )

    groups = family_counts(
        fp("x", "openai"), [fp(" alias ", "qwen"), fp("ALIAS", "glm"), fp("B", "kimi")]
    )
    assert set(groups) == {"kimi"}


def test_offline_hint_requires_distinctive_evidence_across_prompts():
    base = samples(12, 0)
    relay = samples(6, 6)
    bank = {"qwen": group(0, 30), "kimi": group(30, 0), "glm": group(25, 5)}
    out = routing_test(relay, base, bank, exploratory=True)
    assert out["family_direction"] == "qwen"
    assert out["family_evidence"]["supporting_probes"] == 10
    # Competing profiles share the putative markers.
    bank["glm"] = group(8, 22)
    check = _check_family_markers(relay, base, bank, list(base), sorted(bank), "qwen")
    assert not check["accepted"] and check["supporting_probes"] == 0
    bank["glm"] = group(25, 5)
    sparse = {k: relay[k] if k in ("p1", "p2", "p3") else row for k, row in base.items()}
    assert not _check_family_markers(sparse, base, bank, list(base), sorted(bank), "qwen")[
        "accepted"
    ]
    # A missing contrast is never counted as an absent answer.
    bank["glm"] = {}
    assert not _check_family_markers(relay, base, bank, list(base), sorted(bank), "qwen")[
        "accepted"
    ]


@pytest.mark.parametrize(
    ("failure", "status", "phrase"),
    [
        ("sampling_mismatch", "sampling_mismatch", "采样或推理设置"),
        ("service_template", "service_template", "模板"),
        ("reference_drift", "unstable_reference", "基准短答分布不稳定"),
        ("reference_counts", "unstable_reference", "基准计数不稳定"),
        ("target_drift", "unavailable", "中转端短答分布不稳定"),
        ("target_counts", "unavailable", "中转端计数不稳定"),
    ],
)
async def test_retest_preserves_actual_failure(tmp_path, monkeypatch, failure, status, phrase):
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=5)) as client:
        engine = VerityProbeEngine(registry, client)
        original = engine.collect_fingerprint

        async def inject(ep, **kwargs):
            fp, stats = await original(ep, **kwargs)
            if kwargs.get("followup_ids"):
                ref = ep.base_url == "mock://official-gpt"
                if failure == "sampling_mismatch" and ref:
                    fp.sampling_settings["reasoning_effort"] = "high"
                if failure == "service_template":
                    fp.protocol_dna.constant_template_suspect = True
                if failure == ("reference_drift" if ref else "target_drift"):
                    stats["within_scan"] = {"suspect": True}
                if failure == ("reference_counts" if ref else "target_counts"):
                    fp.protocol_dna.mixed_backend_suspect = True
            return fp, stats

        monkeypatch.setattr(engine, "collect_fingerprint", inject)
        rep = await engine.verify_live_ab(
            endpoint(ROUTES["mixed"]), endpoint("official-gpt"), adaptive=True
        )
    assert rep.verdict == "INCONCLUSIVE" and rep.model_dump()["composite_similarity"] is None
    assert rep.similarity_status == status
    fresh = rep.layers[0].details["routing"]["followup"]
    assert fresh["reason"] == failure
    assert 0 <= fresh["coverage"] <= min(fresh["target_valid_rate"], fresh["ref_valid_rate"]) <= 1
    assert "有效短答不足" not in report_to_markdown(rep)
    assert phrase in rep.summary_zh and phrase in report_to_markdown(rep)


def test_legacy_retest_failure_remains_inconclusive_without_inventing_a_reason():
    from verityprobe.models import followup_failure

    assert followup_failure({"reason": "unusable_batch"}) == (
        "insufficient_data",
        "复测证据不足",
        "Inconclusive follow-up",
    )
