"""Routing tests use counted answers or mock endpoints only."""

from __future__ import annotations

import json
import math
from collections import Counter

import pytest
from typer.testing import CliRunner

from verityprobe.cli import app
from verityprobe.engine import VerityProbeEngine
from verityprobe.models import FingerprintProfile, ProtocolDNA, SingleTokenDistribution
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.routing import family_counts, followup_probes, routing_test, within_scan_drift
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict
from verityprobe.web.app import VerifyJobRequest, start_verify_job


def answers(a, b, prompts=18):
    return {
        f"probe-{i}": SingleTokenDistribution(
            probe_id=f"probe-{i}", counts={f"a{i}": a, f"b{i}": b}, total_trials=a + b
        )
        for i in range(prompts)
    }


def profile(family, name, data):
    return FingerprintProfile(
        profile_id=f"ref-{name}",
        family=family,
        model_id=name,
        display_name=name,
        provider="openai_compat",
        single_token=data,
        sampling_settings={"supports_temperature": True},
    )


def test_conditional_direction_is_one_sided_and_counts_ties():
    clean, mixture = answers(12, 0), answers(9, 3)
    detected = routing_test(mixture, clean)
    assert detected["permutation_p"] == 0.001 and detected["suspect"]
    assert "family_direction" not in detected
    assert routing_test(clean, mixture)["permutation_p"] == 1
    assert not routing_test(clean, clean)["available"]
    assert not routing_test(answers(1, 0), clean)["available"]
    with pytest.raises(ValueError):
        routing_test(mixture, clean, n_permutations=0)


def test_exact_conditional_probability_uneven_counts():
    # Six prompts, one rare answer in each pooled sample. Its chance of landing
    # on the smaller side is 3/8. All six there maximizes the score.
    p = routing_test(answers(2, 1, 6), answers(5, 0, 6), n_permutations=19999)
    assert p["permutation_p"] == pytest.approx((3 / 8) ** 6, abs=0.0015)


def test_order_and_duplicate_contrasts_do_not_inflate_evidence():
    a, b = answers(11, 1), answers(12, 0)
    counts = {k: Counter(v.counts) for k, v in a.items()}
    x = routing_test(a, b, {"glm": counts})
    y = routing_test(dict(reversed(list(a.items()))), b, {"qwen": counts, "glm": counts})
    assert x["permutation_p"] == y["permutation_p"]
    assert y["families_compared"] == 2
    assert routing_test(a, b, {"glm": dict(list(counts.items())[:5])})["families_compared"] == 0


def test_exclude_leaking_or_incompatible_directions():
    base = profile("openai", "A", answers(12, 0))
    other = profile("qwen", "B", answers(0, 12))
    candidates = [
        base,
        other,
        other,
        profile("openai", "sibling", answers(12, 0)),
        profile("glm", "A", answers(0, 12)),
    ]
    for update in [
        {"probe_pack_version": "old"},
        {"source": "demo"},
        {"sampling_settings": {"supports_temperature": False}},
        {"protocol_dna": ProtocolDNA(constant_template_suspect=True)},
        {"protocol_dna": ProtocolDNA(mixed_backend_suspect=True)},
    ]:
        candidates.append(profile("kimi", "X", answers(0, 12)).model_copy(update=update))
    bank = family_counts(base, candidates)
    assert set(bank) == {"qwen"}
    assert bank["qwen"]["probe-0"].total() == 12


def test_direction_is_warning_only_and_quality_gates_take_precedence():
    clean = answers(10, 2)
    short = compare_single_token_profiles(clean, clean)
    short["routing"] = routing_test(answers(9, 3), answers(12, 0))

    def run(**kwargs):
        return fuse_verification_verdict(short, {}, {}, ProtocolDNA(), **kwargs)

    verdict, _, sim, layers, flags, *_ = run()
    assert verdict == "SUSPICIOUS_MODIFIED"
    assert math.isclose(sim, 1) and layers[0].status == "warn"
    assert "混合路由" in flags[0] and sum(layer.weight for layer in layers) == 1
    assert run(sampling_mismatch=True)[0] == "INCONCLUSIVE"
    short["sufficient_data"] = False
    assert run()[0] == "INCONCLUSIVE"


def test_split_by_round_ignores_insufficient_and_distinguishes_reference_drift():
    rounds = {f"p{i}": [f"one{i}"] * 5 + [f"two{i}"] * 5 for i in range(10)}
    shift = within_scan_drift(rounds)
    assert shift["suspect"]
    assert not within_scan_drift({k: v[:5] for k, v in rounds.items()})["available"]
    assert not within_scan_drift({k: v[:5] + [""] * 5 for k, v in rounds.items()})["available"]
    short = compare_single_token_profiles(answers(9, 3), answers(9, 3))
    short["within_scan"] = shift
    assert fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0] == "SUSPICIOUS_MODIFIED"
    short["reference_window"] = shift
    assert fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0] == "INCONCLUSIVE"


@pytest.mark.parametrize("p", [None, 0.0, 0.005, 0.101, float("nan"), float("inf")])
def test_no_followup_outside_borderline_band(p):
    assert followup_probes({"sufficient_data": True, "routing": {"permutation_p": p}}) == []


async def test_adaptive_live_retests_use_fresh_calls_only(tmp_path):
    from benchmarks.routing_simulation import ROUTES, HiddenUsage, endpoint

    async def run(adaptive, route):
        registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
        events = []
        async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=5)) as client:
            engine = VerityProbeEngine(registry, client)
            rep = await engine.verify_live_ab(
                endpoint(route),
                endpoint("official-gpt"),
                adaptive=adaptive,
                progress_cb=events.append,
            )
        ratios = [e["done"] / e["total"] for e in events]
        assert ratios == sorted(ratios)
        assert events[-1]["done"] == events[-1]["total"] == rep.probe_stats["total_calls"]
        return rep

    pilot = await run(False, ROUTES["mixed"])
    rep = await run(True, ROUTES["mixed"])
    assert pilot.probe_stats["total_calls"] == 406
    assert rep.probe_stats["total_calls"] == 606
    assert rep.probe_stats["target"]["followup_calls"] == 100
    info = rep.layers[0].details
    test = info["routing"]
    assert info["paired_answers"] == 180
    assert test["permutation_p"] == pilot.layers[0].details["routing"]["permutation_p"]
    assert test["followup"]["paired_answers"] == 100
    assert 0 < test["followup"]["pilot_weighted_probes"] <= 10
    assert "pilot_weighted_probes" not in test
    assert "首轮官方" in report_to_markdown(rep)
    assert test["followup"]["suspect"] and not test["suspect"]
    assert rep.verdict == "SUSPICIOUS_MODIFIED"
    assert "独立复测" in report_to_markdown(rep)
    assert json.loads(report_to_json(rep))["layers"][0]["details"]["routing"] == test
    assert (await run(True, ROUTES["replaced"])).probe_stats["total_calls"] == 406


async def test_registry_billing_option_invalid_before_jobs():
    from fastapi import HTTPException
    from pydantic import ValidationError

    args = dict(
        mode="registry", target_base_url="mock://relay", target_model="A", target_api_key="abc"
    )
    assert VerifyJobRequest(**args).adaptive is False
    with pytest.raises(ValidationError):
        VerifyJobRequest(**args, adaptive="true")
    with pytest.raises(HTTPException, match="实时对照"):
        await start_verify_job(VerifyJobRequest(**args, adaptive=True))
    result = CliRunner().invoke(
        app,
        ["verify", "--base-url", "mock://relay", "--api-key", "abc", "--model", "A", "--adaptive"],
    )
    assert result.exit_code != 0
    assert "adaptive" in result.output


def test_offline_benchmark_exact_quotas_and_no_overlap():
    from benchmarks.mixed_routing import sample_trials, summarize
    from benchmarks.routing_attribution import two_source_interval

    r = profile("openai", "A", answers(12, 0))
    a = profile("openai", "A", answers(12, 0))
    b = profile("deepseek", "B", answers(0, 12))
    trials = list(sample_trials([r], [a, b], 10, [0, 25, 100]))
    assert [row[3] for row in trials] == [0, 54, 216]
    _, _, _, _, base, batch = trials[1]
    assert sum(d.counts.get("b0", 0) for d in batch.values()) == 3
    assert all(sum(d.counts.values()) == 12 for d in batch.values())
    assert base == trials[0][4] == trials[2][4]
    assert batch == next(sample_trials([r], [a, b], 10, [25]))[5]
    assert two_source_interval(batch, base, b.single_token, 42)["estimate"] == 0.25
    assert two_source_interval(batch, base, base, 42) is None
    cases = [
        {"rate": 25, "verdicts": {"test": v}}
        for v in ("INCONCLUSIVE", "VERIFIED_GENUINE", "FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
    ]
    assert summarize(cases)[0]["test"] == {"alerts": 2, "passed": 1, "inconclusive": 1}


async def test_failed_confirmation_cannot_become_clear_result(tmp_path):
    from benchmarks.routing_simulation import ROUTES, HiddenUsage, endpoint

    class FailsAfterPilot(HiddenUsage):
        async def complete(self, ep, *args, **kwargs):
            result = await super().complete(ep, *args, **kwargs)
            if kwargs.get("probe_kind") == "single_token":
                stream = (ep.base_url, ep.model, "single_token", kwargs["probe_id"])
                if self._counts[stream] > 10:
                    result.raw_error = "timeout"
            return result

    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    async with UnifiedLLMClient(mock_backend=FailsAfterPilot(seed=5)) as client:
        rep = await VerityProbeEngine(registry, client).verify_live_ab(
            endpoint(ROUTES["mixed"]),
            endpoint("official-gpt"),
            adaptive=True,
        )
    assert rep.probe_stats["error_count"] == 200
    assert rep.verdict == "INCONCLUSIVE"
    assert rep.similarity_status == "insufficient_data"
    assert json.loads(report_to_json(rep))["composite_similarity"] is None
    assert "不适用" in report_to_markdown(rep)


async def test_reference_drift_refuses_enrollment_and_comparison(tmp_path, monkeypatch):
    from benchmarks.routing_simulation import endpoint

    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    engine = VerityProbeEngine(registry)
    initial = engine.collect_fingerprint

    async def drifting(ep, **kwargs):
        profile, stats = await initial(ep, **kwargs)
        if ep.base_url == "mock://official-gpt":
            stats["within_scan"] = {"available": True, "suspect": True}
        return profile, stats

    monkeypatch.setattr(engine, "collect_fingerprint", drifting)
    ref = endpoint("official-gpt")
    with pytest.raises(RuntimeError, match="偏移"):
        await engine.enroll_official(ref)
    assert not registry.list_profiles()
    rep = await engine.verify_live_ab(endpoint("genuine-relay-gpt"), ref, adaptive=True)
    assert rep.verdict == "INCONCLUSIVE"
    assert rep.similarity_status == "unstable_reference"
    assert rep.probe_stats["total_calls"] == 406
    assert "基准短答分布不稳定" in report_to_markdown(rep)


async def test_sample_config_mismatch_never_screens_or_retests(tmp_path, monkeypatch):
    from benchmarks.routing_simulation import ROUTES, HiddenUsage, endpoint

    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=5)) as client:
        monkeypatch.setattr(
            client,
            "sampling_settings",
            lambda ep: {"supports_temperature": ep.base_url == "mock://official-gpt"},
        )
        report = await VerityProbeEngine(registry, client).verify_live_ab(
            endpoint(ROUTES["mixed"]), endpoint("official-gpt"), adaptive=True
        )
    assert report.similarity_status == "sampling_mismatch"
    assert "routing" not in report.layers[0].details
    assert report.probe_stats["total_calls"] == 406


async def test_registry_uses_only_comparable_enrollments_and_defers_mixed_claims(
    tmp_path, monkeypatch
):
    from benchmarks.routing_simulation import endpoint

    engine = VerityProbeEngine(FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    candidates = await engine.build_demo_candidates()

    def warn(*args, **kwargs):
        return dict(
            available=True, permutation_p=0.002, suspect=True, families_compared=len(args[2])
        )

    monkeypatch.setattr("verityprobe.engine.routing_test", warn)
    rep = await engine.verify_against_registry(
        endpoint("genuine-relay-gpt"), candidate_profiles=candidates
    )
    assert rep.verdict == "SUSPICIOUS_MODIFIED"
    assert rep.layers[0].details["routing"]["families_compared"] >= 2
    assert rep.identification.reason == "distribution_shift"
    assert rep.identification.model_id is None
    assert rep.probe_stats["total_calls"] == 203


def test_reference_pilot_breaks_symmetric_ties_without_changing_batch_sizes():
    x, y = answers(10, 0), answers(0, 10)
    assert not routing_test(y, x)["available"]
    weighted = routing_test(y, x, pilot_reference=answers(5, 0))
    assert weighted["suspect"] and weighted["pilot_weighted_probes"] == 18
    assert routing_test(y, x, pilot_reference=answers(0, 5))["permutation_p"] == 1
    for repeated in (x, y):
        with pytest.raises(ValueError, match="separate batches"):
            routing_test(y, x, pilot_reference=repeated)


def test_invalid_or_unseen_pilot_has_no_effect_on_confirmation():
    x, y = answers(9, 3), answers(10, 2)
    baseline = routing_test(x, y)
    sparse = answers(3, 0)
    for d in sparse.values():
        d.total_trials = 10
        d.error_count = 7
    unseen = answers(10, 0)
    for d in unseen.values():
        d.counts = {"not-in-fresh-batch": 10}
    for prior in ({}, sparse, unseen):
        result = routing_test(x, y, pilot_reference=prior)
        assert result == {**baseline, "pilot_weighted_probes": 0}


def test_conditional_pilot_permutations_respect_the_fresh_counts():
    target, ref = answers(2, 1, 6), answers(5, 0, 6)
    result = routing_test(target, ref, pilot_reference=answers(20, 0, 6), n_permutations=19999)
    assert result["permutation_p"] == pytest.approx((3 / 8) ** 6, abs=0.0015)
    assert result["pilot_weighted_probes"] == 6


def test_retest_benchmark_counts_regressions_and_inconclusive_trials():
    from benchmarks.confirmation import totals

    rows = totals(
        [
            ("quick", 5, record)
            for record in [
                {"initial_before": 1, "initial_after": 1},
                {"initial_inconclusive": 1},
                {"triggered_before": 1, "triggered_after": 1, "before": 1, "lost": 1},
                {"triggered_before": 1, "triggered_after": 1, "after": 1, "gained": 1},
                {
                    "triggered_before": 1,
                    "triggered_after": 1,
                    "unusable_after": 1,
                    "unusable_before": 1,
                },
            ]
        ]
    )
    row = rows[0]
    assert row["total_before"] == row["total_after"] == 2
    assert row["trials"] == 5 and row["triggered_before"] == row["triggered_after"] == 3
    assert row["gained"] == row["lost"] == row["initial_inconclusive"] == 1


@pytest.mark.parametrize(
    "p,excess,expected",
    [
        (0.002, 0.06, "fail"),
        (0.002, 0.04, "warn"),
        (0.002, 0.0399, "pass"),
        (0.003, 0.06, "pass"),
        (0.005, 0.05, "pass"),
    ],
)
def test_only_dual_screen_uses_stricter_jsd_cutoff(p, excess, expected):
    from verityprobe.stats import _distribution_status

    st = dict(available=True, sufficient_data=True, excess_jsd=excess, permutation_p=p)
    assert _distribution_status({**st, "routing": {"available": True}}) == expected
    if excess >= 0.04:
        assert _distribution_status(st) != "pass"
        assert _distribution_status({**st, "routing": {"available": False}}) != "pass"


def test_frozen_retest_comparison_counts_and_seeds():
    from benchmarks.confirmation import simulate, totals

    rows = totals(simulate(1, start=2800))
    assert len(rows) == 8
    assert [r for r in rows if r["rate"] == 0] == totals(simulate(1, start=2800, null_only=True))
    assert all(row["trials"] == 2 for row in rows)
    for row in rows:
        assert row["total_after"] - row["total_before"] == row["gained"] - row["lost"]
