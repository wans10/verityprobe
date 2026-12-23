"""Paired randomization, negative controls and preflight checks for a single prior."""

from __future__ import annotations

import itertools
import math
from bisect import bisect_right

import numpy as np
import pytest

from benchmarks import contrast_replay as replay
from benchmarks.live_history import SimulatedRelay
from benchmarks.panel_simulation import enroll
from verityprobe.engine import VerityProbeEngine, _compare_layers
from verityprobe.models import EndpointConfig, ProtocolDNA, SingleTokenDistribution
from verityprobe.providers import MOCK_PERSONAS, MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.routing import ContrastError, routing_test, select_contrast
from verityprobe.stats import fuse_verification_verdict

DIRECT = EndpointConfig(base_url="mock://direct", model="sim-gpt-flagship", provider="mock")
RELAY = DIRECT.model_copy(update={"base_url": "mock://relay"})
ALT = "sim-deepseek-v3"


def prior(model=ALT):
    p = enroll(model)
    p.depth = "deep"
    p.sampling_settings = {
        "api_mode": "mock",
        "reasoning_effort": None,
        "supports_temperature": True,
    }
    return p


def batch(a, b, n=10):
    counts = {k: v for k, v in zip(("A", "B"), (a, b), strict=True) if v}
    return {
        str(i): SingleTokenDistribution(probe_id=str(i), counts=counts, total_trials=a + b)
        for i in range(n)
    }


@pytest.mark.parametrize("selected", [0, 3, 17, 129, 448, 945, 1023])
def test_exact_ten_singletons_against_enumerated_allocations(selected, monkeypatch):
    # One B in twenty per question. Each B is equally likely to land on either
    # side. Present all 1024 allocations to the engine without replacement.
    bits = np.array(list(itertools.product([0, 1], repeat=10)))
    bits[[0, selected]] = bits[[selected, 0]]
    t, r, alt = batch(10, 0), batch(10, 0), batch(10, 0)
    q = np.arange(1, 11) / 10
    for i, bit in enumerate(bits[0]):
        k = str(i)
        (t if bit else r)[k].counts = {"A": 9, "B": 1}
        alt[k].counts = {k: v for k, v in {"A": 9 - i, "B": i + 1}.items() if v}

    class Exact:
        columns = iter(bits[1:].T)

        def multivariate_hypergeometric(self, pool, n, size):
            assert tuple(pool) == (19, 1) and n == 10 and size == 1023
            b = next(self.columns)
            return np.column_stack((10 - b, b))

    monkeypatch.setattr(np.random, "default_rng", lambda seed: Exact())
    result = routing_test(t, r, contrast=alt, supplemental=True, n_permutations=1023)
    # Reconstruct each score from the singleton assignment, without using
    # any engine weighting, studentization, ranking or tail helpers.
    lift_a, lift_b = np.log1p((1 - q) / 0.95), np.log1p(q / 0.05)
    weights = [np.ones(10), lift_b / 0.05 - lift_a / 0.95, math.log(19) + 2 * (lift_b - lift_a)]
    columns = [(bits - 0.5) @ w for w in weights]
    peak = np.maximum.reduce([x / x.std() for x in columns])
    ranks = [np.array([np.count_nonzero(x >= v - 1e-10) for v in x]) for x in (peak, columns[0])]
    order = [(not (a <= 5 or b <= 1), a * b * b) for a, b in zip(*ranks, strict=True)]
    assert result["contrast"]["informative_probes"] == 10
    assert result["permutation_p"] == ranks[0][0] / 1024
    assert result["supplement"]["permutation_p"] == ranks[1][0] / 1024
    assert (
        result["supplement"]["joint"]["permutation_p"] == sum(v <= order[0] for v in order) / 1024
    )
    ordered = sorted(order)
    assert sum(bisect_right(ordered, k) / 1024 <= 0.006 for k in order) <= 6


@pytest.mark.parametrize("bad", [0, -1, 8.1, True, float("nan"), float("inf")])
def test_malformed_prior_does_not_change_paired_test(bad):
    t, r, alt = batch(8, 2), batch(9, 1), batch(1, 9)
    alt["0"].counts["B"] = bad
    expected = routing_test(t, r, supplemental=True)
    result = routing_test(t, r, supplemental=True, contrast=alt)
    info = result.pop("contrast")
    assert info["reason"] == "insufficient_coverage" and info["shared_probes"] == 9
    assert result == expected


@pytest.mark.parametrize("kind", ["constant", "balanced", "empty", "unseen", "sparse", "two"])
def test_no_information_falls_back_exactly(kind):
    t, r, alt = batch(8, 2), batch(9, 1), batch(1, 9)
    if kind == "constant":
        t, r = batch(10, 0), batch(10, 0)
    if kind == "balanced":
        t, r = batch(0, 10), batch(10, 0)
    if kind == "empty":
        alt = {}
    if kind == "sparse":
        t["0"].counts = {"A": 7}
    if kind in ("unseen", "two"):
        for i in range(2 if kind == "two" else 0, 10):
            alt[str(i)].counts = {"other": 10}
    result = routing_test(t, r, supplemental=True, contrast=alt)
    info = result.pop("contrast")
    assert info["available"] is False and info["reason"]
    assert result == routing_test(t, r, supplemental=True)


def test_independent_references_and_one_joint_first_pass_only():
    t, r, alt = batch(9, 1), batch(8, 2), batch(1, 9)
    for opts in (
        {"supplemental": False},
        {"n_permutations": 998},
        {"exploratory": True},
        {"pilot_reference": alt},
    ):
        with pytest.raises(ValueError, match="first-pass"):
            routing_test(t, r, contrast=alt, **{"supplemental": True, **opts})
    for side in (t, r):
        with pytest.raises(ValueError, match="separate"):
            routing_test(
                t, r, contrast={k: v.model_copy() for k, v in side.items()}, supplemental=True
            )
    history = batch(10, 0)
    before = routing_test(t, r, history=history, supplemental=True)
    result = routing_test(t, r, history=history, supplemental=True, contrast=alt)
    assert result["contrast"]["available"]
    for row in (before, result):
        joint = row["supplement"].pop("joint")
        assert joint["threshold"] == 0.006 and joint["priority_count"] <= 6
    assert before["supplement"] == result["supplement"]


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "missing",
        "quick",
        "template",
        "unstable",
        "mock",
        "mixed",
        "conflict",
        "same",
        "family",
        "unknown",
        "settings",
        "version",
        "schema",
        "missing_prompts",
        "corrupt",
        "invalid_settings",
        "wrong_mode",
        "unknown_reference",
    ],
)
async def test_invalid_nomination_rejected_before_first_request(case, tmp_path, monkeypatch):
    p = prior()
    items = [p]
    relay, direct = RELAY, DIRECT
    if case == "template":
        p.protocol_dna.constant_template_suspect = True
    if case == "unstable":
        p.protocol_dna.mixed_backend_suspect = True
    if case == "mock":
        p.provider, p.source = "openai_compat", "user"
    if case == "mixed":
        relay = RELAY.model_copy(
            update={"base_url": "https://relay.invalid", "provider": "openai_compat"}
        )
    if case == "same":
        p.model_id = DIRECT.model.upper()
    if case == "family":
        p.family = "openai"
    if case == "unknown":
        p.family = "unknown"
    if case == "unknown_reference":
        direct = DIRECT.model_copy(update={"model": "anonymous"})
    if case == "settings":
        p.sampling_settings.pop("reasoning_effort")
    if case == "invalid_settings":
        p.sampling_settings["supports_temperature"] = 1
    if case == "wrong_mode":
        p.sampling_settings["api_mode"] = "responses"
    if case == "version":
        p.probe_pack_version = "old"
    if case == "schema":
        p.schema_version = "1.1"
    if case == "corrupt":
        next(iter(p.single_token.values())).counts = {"A": -1, "B": 21}
    if case == "missing_prompts":
        p.single_token = dict(list(p.single_token.items())[:14])
    if case == "conflict":
        items.append(
            p.model_copy(
                update={"profile_id": "different", "family": "kimi", "model_id": ALT.upper()}
            )
        )
    reg = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    monkeypatch.setattr(reg, "list_profiles", lambda: items)
    engine = VerityProbeEngine(reg)

    def stop(*a, **kw):
        pytest.fail("Unexpected network call")

    monkeypatch.setattr(engine.client, "list_models", stop)
    monkeypatch.setattr(engine.client, "preflight", stop)
    with pytest.raises(ContrastError):
        await engine.verify_live_ab(
            relay,
            direct,
            contrast_profile={"empty": " ", "missing": "other"}.get(case, p.profile_id),
            depth="quick" if case == "quick" else "standard",
        )


def test_real_cross_protocol_and_conservative_negotiation():
    p = prior()
    p.provider, p.source = "anthropic", "user"
    p.sampling_settings["api_mode"] = "messages"
    ep = EndpointConfig(provider="openai", base_url="https://direct.invalid", model="gpt-mock")
    relay = ep.model_copy(update={"provider": "openai_compat", "base_url": "https://relay.invalid"})
    assert select_contrast(ALT, [p], relay, ep, set(p.single_token)) is p
    target, ref = prior(DIRECT.model), prior(DIRECT.model)
    for side in (target, ref):
        side.provider, side.source = "openai", "user"
        side.sampling_settings["api_mode"] = "responses"
    p.sampling_settings["supports_temperature"] = False
    short = _compare_layers(target, ref, [p], contrast=p)[0]
    route = short["routing"]
    assert route["contrast"]["reason"] == "sampling_mismatch"
    assert {k: v for k, v in route.items() if k != "contrast"} == _compare_layers(target, ref, [p])[
        0
    ]["routing"]
    assert "未使用" in fuse_verification_verdict(short, {}, {}, ProtocolDNA())[3][0].summary_zh
    p.sampling_settings["supports_temperature"] = True
    short = _compare_layers(target, ref, [p], contrast=p)[0]
    assert short["routing"]["contrast"]["available"]
    short["reference_window"] = {"suspect": True}
    verdict, _, _, layers, *_ = fuse_verification_verdict(short, {}, {}, ProtocolDNA())
    assert verdict == "INCONCLUSIVE"
    assert layers[0].details["routing"]["contrast"]["applied"] is False
    assert "skipped" in layers[0].summary_en
    assert "applied" not in short["routing"]["contrast"]
    target.single_token = {}
    short = _compare_layers(target, ref, [p], contrast=p)[0]
    assert short["routing"]["contrast"]["reason"] == "insufficient_data"


@pytest.mark.parametrize(
    ("depth", "focused", "budget"),
    [("standard", False, 406), ("standard", True, 406), ("deep", False, 1008)],
)
async def test_live_freezes_once_and_preserves_budget(
    tmp_path, monkeypatch, depth, focused, budget
):
    reg = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    snapshots = []

    def snapshot():
        snapshots.append(True)
        return [prior(), prior(DIRECT.model)]

    monkeypatch.setattr(reg, "list_profiles", snapshot)
    backend = SimulatedRelay(123112, 10, ALT)
    async with UnifiedLLMClient(mock_backend=backend) as client:

        async def check(ep):
            assert snapshots == [True]
            return await MockLLMBackend.list_models(backend, ep)

        monkeypatch.setattr(client, "list_models", check)
        result = await VerityProbeEngine(reg, client).verify_live_ab(
            RELAY,
            DIRECT,
            depth=depth,
            focused=focused,
            contrast_profile=ALT,
            use_enrollment=True,
            pool_history=True,
            check_bursts=True,
        )
    assert snapshots == [True]
    assert result.probe_stats["total_calls"] == budget
    route = result.layers[0].details["routing"]
    assert route["contrast"]["applied"] and route["contrast"]["profile_id"] == ALT
    assert route["supplement"]["method"] == "history" and "history_pool" in route
    assert (
        "预选替代指纹" in result.layers[0].summary_zh
        and "preselected" in result.layers[0].summary_en
    )


def test_replay_denominators_and_wrong_controls():
    rows = replay.evaluate(replay.synthetic(11, 1, "original"), [0, 5, 10, 25])
    for row in rows:
        assert row["trials"] == 2
        for name in ("matched", "wrong"):
            assert row[name] - row["baseline"] == row[name + "_gained"] - row[name + "_lost"]
    a, b, c = prior(), prior(DIRECT.model), prior("sim-kimi-k2")
    assert replay.compare({}, b, {}, a, c)["inconclusive"] == 1
    archive = {p.model_id: p for p in (a, b, c)}
    assert replay.control(archive, b.model_id, ALT, "fixed") == c.model_id
    with pytest.raises(ValueError):
        replay.control(archive, b.model_id, ALT, "fixed", sibling=True)
    archive["sibling"] = a.model_copy(update={"model_id": "sibling"})
    assert replay.control(archive, b.model_id, ALT, "fixed", sibling=True) == "sibling"


async def test_adaptive_confirmation_uses_fresh_data_and_no_nominated_direction(tmp_path):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "local")
    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=0)) as client:
        engine = VerityProbeEngine(registry, client)
        for model in MOCK_PERSONAS:
            ep = DIRECT.model_copy(update={"base_url": "mock://prior", "model": model})
            profile, _ = await engine.enroll_official(ep, depth="standard")
            if model == ALT:
                nominee = profile.profile_id

    # One new warning, one new trigger and one previous warning lost.
    async def check(seed, selected, adaptive):
        async with UnifiedLLMClient(mock_backend=SimulatedRelay(seed, 10, ALT)) as client:
            return await VerityProbeEngine(registry, client).verify_live_ab(
                RELAY, DIRECT, adaptive=adaptive, contrast_profile=nominee if selected else None
            )

    base = await check(584860, False, False)
    flagged = await check(584860, True, True)
    assert base.verdict == "VERIFIED_GENUINE" and flagged.verdict == "SUSPICIOUS_MODIFIED"
    assert flagged.composite_similarity == base.composite_similarity
    assert flagged.probe_stats["total_calls"] == 406
    assert (
        flagged.identification.model_id is None
        and flagged.identification.reason == "distribution_shift"
    )
    base = await check(584848, False, True)
    second = await check(584848, True, True)
    route = second.layers[0].details["routing"]
    assert base.probe_stats["total_calls"] == 406 and second.probe_stats["total_calls"] == 606
    assert route["contrast"]["applied"]
    assert route["followup"]["calls"] == 200 and "contrast" not in route["followup"]
    assert (await check(585000, False, False)).verdict == "SUSPICIOUS_MODIFIED"
    assert (await check(585000, True, False)).verdict == "VERIFIED_GENUINE"


def test_count_selected_slots_even_when_missing():
    assert replay.substitution_counts({"p": ["ok", "", "b"], "q": [""]}, "tag", 100) == (4, 2)
    assert replay.substitution_counts({"p": ["ok", "", "b"]}, "tag", 0) == (0, 0)


def test_paired_live_results_reject_budget_or_sample_changes():
    from benchmarks.live_contrast import summarize

    row = dict(
        claimed="gpt",
        other="kimi",
        rate=5,
        seed=311,
        probes=406,
        similarity=0.82,
        replaced=5,
        verdict="VERIFIED_GENUINE",
        routing={},
    )
    matched = dict(row, verdict="SUSPICIOUS_MODIFIED", routing={"contrast": {"applied": True}})
    wrong = dict(row, routing={"contrast": {"applied": False}})
    (result,) = summarize([row], [matched], [wrong])
    assert result["matched_gained"] == 1 and result["wrong_used"] == 0
    for changed in [dict(probes=606), dict(seed=310), dict(replaced=6), dict(similarity=0.81)]:
        with pytest.raises(ValueError, match="Unpaired"):
            summarize([row], [matched], [dict(wrong, **changed)])
