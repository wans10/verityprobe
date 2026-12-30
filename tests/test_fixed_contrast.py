"""Independent exact counts, full synthetic reports and fail-closed controls."""

import json
import math
import socket
from itertools import permutations

import pytest
from test_direct_substitution import case
from test_pair_id import offline
from test_sibling_direction import panel

from benchmarks.fixed_contrast import simulate
from verityprobe import engine
from verityprobe import fixed_contrast as fc
from verityprobe.coded import align
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_json, report_to_markdown, substitution_evidence
from verityprobe.sibling import STANDARD


def fixture(tmp_path, monkeypatch):
    q, ep, refs = case(tmp_path, monkeypatch, query_n=7, lead_n=7, claim_n=3, other_n=2)
    for k in q.stylometry.checks:
        q.stylometry.checks[k] = "pass"
    frequencies = [4, 6, 8, 5, 4, 3, 8, 6, 5, 5, 1, 7, 5, 7, 9, 6, 6, 9]
    q.single_token = {k: panel(n)[k] for k, n in zip(sorted(STANDARD), frequencies, strict=True)}
    return q, ep, refs


def test_both_inclusive_tails_count_ties():
    q = panel(5)
    ref = panel(5)
    # Fix 16 prompts at a single outcome so only two prompts contribute.
    for k in sorted(STANDARD)[2:]:
        for r in (q, ref):
            r[k].counts = {"x": 10}
    ref[min(STANDARD)].counts = dict(zip(q[min(STANDARD)].counts, [3, 7], strict=True))
    lo = hi = total = 0
    for i in range(9):
        for j in range(11):
            mass = math.comb(8, i) * math.comb(12, 10 - i) * math.comb(10, j) ** 2
            score = abs(2 * i - 8) + abs(2 * j - 10)
            lo += (score <= 2) * mass
            hi += (score >= 2) * mass
            total += mass
    assert total == math.comb(20, 10) ** 2
    assert fc._peer_tails(q, ref) == pytest.approx((hi / total, lo / total))
    assert (hi + lo) > total


def test_reject_too_close_too_far_and_isolated_prompts():
    q = panel(7)
    assert fc._peer_tails(q, q)[1] < 0.01
    assert fc._peer_tails(q, panel(2))[0] < 0.01
    assert fc.contrast(q, panel(1), [panel(7), panel(3), panel(5)]) is None
    assert fc.contrast(q, panel(1), [panel(6), panel(6), panel(4)]) is None
    for n in [1, 2]:
        peer = panel(6)
        claim = panel(7)
        for k in sorted(STANDARD)[:n]:
            claim[k] = panel(1)[k]
        assert fc.contrast(q, claim, [peer, panel(4), panel(3)]) is None


def test_ordinal_and_label_invariance(tmp_path, monkeypatch):
    q, ep, refs = fixture(tmp_path, monkeypatch)
    group = [align(p, q).single_token for p in refs if p.family == refs[1].family]
    claim = group.pop(1)
    expected = fc.contrast(q.single_token, claim, group)
    assert expected and expected["max_direction_p"] <= 0.05 / 3
    for peers in permutations(group):
        assert fc.contrast(q.single_token, claim, list(peers)) == expected
    assert fc.contrast(q.single_token, claim, group[:2]) is None
    assert fc.contrast(q.single_token, claim, group + group[:1]) is None


async def test_registry_comparison_keeps_other_fields_and_all_calls(tmp_path, monkeypatch):
    q, ep, refs = fixture(tmp_path, monkeypatch)
    app = offline(monkeypatch, q)

    async def verify(ordered):
        return await app.verify_against_registry(
            ep, claimed_model=refs[1].model_id, candidate_profiles=ordered
        )

    report = await verify(refs)
    info = report.reference_info["fixed_contrast"]
    assert report.verdict == "FAKE_SPOOFED" and report.probe_stats["total_calls"] == 203
    assert info["rivals"] == 3 and "model_id" not in info
    assert "18 次逐题移除" in report_to_markdown(report)
    assert "18 omissions" in substitution_evidence(report, english=True)
    q.model_id = "alias"
    assert (await verify(refs[::-1])).reference_info["fixed_contrast"] == info
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(report)
    saved = report_to_json(history.get_report(report.report_id))
    assert ep.api_key not in saved and json.loads(saved)["reference_info"]["fixed_contrast"] == info
    for name, v in [
        ("rivals", 1),
        ("overall_p", 0.1),
        ("peer_lower_p", 0.001),
        ("max_direction_p", math.nan),
        ("toward_p", True),
        ("reverse_p", 0.001),
        ("min_distance_gap", 0),
        ("varying_p", 1),
    ]:
        bad = report.model_copy(deep=True)
        bad.reference_info["fixed_contrast"][name] = v
        assert not substitution_evidence(bad)
    monkeypatch.setattr(engine, "attach_fixed_contrast", lambda *args: None)
    prior = await verify(refs)
    assert prior.verdict == info["original_verdict"] == "SUSPICIOUS_MODIFIED"
    for k in ("identification", "layers", "red_flags", "confidence", "composite_similarity"):
        assert getattr(prior, k) == getattr(report, k)


@pytest.mark.parametrize(
    "condition",
    [
        "incomplete",
        "missing",
        "claim",
        "other",
        "changed",
        "unsuitable",
        "invalid",
        "protocol",
        "count",
        "truncated",
        "drift",
        "unstable",
        "mock",
        "tag",
    ],
)
async def test_reject_ineligible_input(tmp_path, monkeypatch, condition):
    q, ep, refs = fixture(tmp_path, monkeypatch)
    claim = refs[1].model_id
    if condition == "incomplete":
        q.single_token.popitem()
    if condition == "missing":
        refs.pop()
    if condition == "claim":
        refs.pop(1)
    if condition == "other":
        refs.pop(0)
    if condition == "changed":
        refs[-1].display_name += "changed"
    if condition == "unsuitable":
        q.hard_probes.results.popitem()
    if condition == "invalid":
        q.protocol_dna.constant_template_suspect = True
    if condition == "protocol":
        q.sampling_settings["reasoning_effort"] = "unmatched"
    if condition == "count":
        q.tokenizer.deltas.popitem()
    if condition == "truncated":
        q.stylometry.checks[next(iter(q.stylometry.checks))] = "truncated"
    if condition == "unstable":
        q.protocol_dna.mixed_backend_suspect = True
    if condition == "mock":
        q.source = "demo"
    if condition == "tag":
        q.probe_pack_version = "unmatched"
    report = await offline(monkeypatch, q, shift=condition == "drift").verify_against_registry(
        ep, claimed_model=claim, candidate_profiles=refs
    )
    assert "fixed_contrast" not in report.reference_info


@pytest.mark.parametrize("v", [False, True, -1, 0, 1.001, math.nan, math.inf, None, "0.001"])
def test_invalid_probabilities(v):
    assert not fc._probability(v)


async def test_short_only_is_actionable_without_promotion(tmp_path, monkeypatch):
    q, ep, refs = case(tmp_path, monkeypatch)
    for k in list(q.stylometry.checks)[:4]:
        q.stylometry.checks[k] = "truncated"
    report = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    info = report.reference_info["short_contrast"]
    assert info["behavior_missing"] >= 1 and info["hard_missing"] == 0 and info["truncated"] >= 4
    assert "截断" in report.summary_zh and "shortfall" in report.summary_en
    assert report.verdict == "SUSPICIOUS_MODIFIED" and "fixed_contrast" not in report.reference_info


def test_simulation_uses_no_network_and_keeps_all_cases(monkeypatch):
    def block(*args, **kwargs):
        pytest.fail("Unexpected network activity")

    monkeypatch.setattr(socket.socket, "connect", block)
    monkeypatch.setattr(socket, "getaddrinfo", block)
    result = simulate(1, 2026)
    assert result["requests"] == 0 and result["synthetic"] and result["screen_only"]
    assert result["totals"]["replacement"]["cases"] == 36 and len(result["directions"]) == 36
    for key in ("same", "same_concentrated", "changed_1_prompts", "changed_2_prompts"):
        assert result["totals"][key]["cases"] == 12
    for rounds in (False, 0, -1):
        with pytest.raises(ValueError):
            simulate(rounds, 11)
