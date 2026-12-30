"""No external calls. Exercise task-specific measurement, abstentions and report surfaces."""

from __future__ import annotations

import io
import json
from itertools import permutations

import httpx
import pytest
from rich.console import Console
from test_pair_id import fixtures, offline

from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, decode_release
from verityprobe.models import EndpointConfig, LLMResponse
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown, task_evidence
from verityprobe.task_routing import (
    TaskObservations,
    _count_shape,
    attach_task_routing,
    task_routing,
)


def test_same_family_counts_cannot_reveal_a_switch():
    refs = decode_release(BUNDLED.read_bytes()).profiles
    totals = {"same": 0, "other": 0}
    for near, far in permutations(refs, 2):
        case = "same" if near.family == far.family else "other"
        swapped = near.model_copy(update={"hard_probes": far.hard_probes})
        info = task_routing(swapped, near, refs)
        assert (info["status"] == "review") == (case == "other")
        totals[case] += 1
    assert totals == {"same": 6, "other": 24}


@pytest.mark.parametrize("offset", [-5, 0, 1, 23, 100, 1720])
def test_constant_overhead_and_one_outlier(offset):
    ref = {"a": 45, "b": 70, "c": 260, "d": 98, "long_context_multi_needle": 2000}
    q = {k: n + offset for k, n in ref.items()}
    for mutated in (None, "a", "long_context_multi_needle"):
        observed = q.copy()
        if mutated:
            observed[mutated] += 600
        info = _count_shape(observed, ref, set(ref))
        assert not info["shift"]
        assert info["context"] == (mutated == "long_context_multi_needle")
        assert info == _count_shape(ref, observed, set(ref))


@pytest.mark.parametrize("invalid", [None, True, 0, -12, 1.5, 11_000_000, float("nan"), "93"])
def test_invalid_counts_do_not_lower_minimums(invalid):
    left = {"a": 10, "b": 300, "long_context_multi_needle": invalid}
    right = {"a": 100, "b": 30, "long_context_multi_needle": 900}
    result = _count_shape(left, right, set(left))
    assert result["shared"] == 2 and not result["shift"] and not result["context"]


def test_interval_overlap_tolerates_noise_and_is_order_invariant():
    counts = {"a": 30, "b": 30, "c": 30, "d": 30}
    candidate = {"a": 30, "b": 34, "c": 38, "d": 42}
    assert _count_shape(candidate, counts, set(counts))["inconsistent"] == 1
    for order in permutations([30, 80, 200, 350]):
        varied = dict(zip(counts, order, strict=True))
        assert _count_shape(varied, counts, set(counts))["shift"]


@pytest.mark.parametrize(
    "problem",
    ["no_delta", "baseline", "nine", "drift", "temporary", "mismatch", "excluded", "only_two"],
)
def test_unstable_or_incomparable_counts_cannot_trigger_review(problem):
    refs, q, _ = fixtures(0)
    q.hard_probes = refs[2].hard_probes.model_copy(deep=True)
    if problem == "no_delta":
        q.tokenizer.available = False
    elif problem == "baseline":
        q.tokenizer.baseline_prompt_tokens = None
    elif problem == "nine":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif problem == "drift":
        q.protocol_dna.mixed_backend_suspect = True
    elif problem == "temporary":
        q.protocol_dna.constant_template_suspect = True
    elif problem == "mismatch":
        q.sampling_settings["supports_temperature"] = True
    elif problem == "excluded":
        q.hard_probes.excluded = dict.fromkeys(q.hard_probes.results, "truncated")
    elif problem == "only_two":
        for row in list(q.hard_probes.results.values())[:2]:
            row.prompt_tokens = None
    info = task_routing(q, refs[0], refs)
    assert not info["hard"]["signals"] and info["status"] != "review"


def test_sensitive_metadata_never_leaves_observations():
    obs = TaskObservations()
    for i in range(30):
        obs.add("short", str(i % 6), LLMResponse(echoed_model="secret-short"))
    for i in range(3):
        obs.add("behavior", str(i), LLMResponse(echoed_model="secret-long", text="secret-body"))
    summary = obs.summary()
    assert summary["echo_shift"] == {"behavior": True}
    assert "secret" not in json.dumps(summary)
    obs.add("behavior", "other", LLMResponse())
    assert not obs.summary()["echo_shift"]


@pytest.mark.parametrize(
    "scenario", ["same", "single", "two", "opposed", "missing", "unsupported", "truncated", "tie"]
)
def test_hard_evidence_needs_consensus_and_usable_scores(scenario):
    refs, q, _ = fixtures(0)
    a, b = refs[:2]
    keys = sorted(q.hard_probes.results)
    for k in keys[:2]:
        b.hard_probes.results[k].score = 0
        b.hard_probes.results[k].passed = False
    if scenario != "same":
        q.hard_probes.results[keys[0]].score = 0
    if scenario == "single":
        b.hard_probes.results[keys[1]].score = 1
    if scenario == "two":
        q.hard_probes.results[keys[1]].score = 0
    if scenario == "missing":
        q.hard_probes.results.pop(keys[0])
    if scenario == "unsupported":
        q.hard_probes.scoring_version = 1
    if scenario == "truncated":
        q.hard_probes.results.pop(keys[0])
        q.hard_probes.excluded[keys[0]] = "truncated"
    if scenario == "tie":
        q.hard_probes.results[keys[0]].score = 0.5
    info = task_routing(q, a, refs)
    expected = {"single": "clue", "two": "review"}.get(scenario, "limited")
    assert info["hard"]["status"] == expected
    assert task_routing(q, a, refs[::-1]) == info


@pytest.mark.parametrize(
    "scenario", ["reference", "sibling", "missing_feature", "unknown", "missing_task", "veto"]
)
def test_aggregate_style_only_on_matching_complete_tasks(scenario):
    refs, q, _ = fixtures(0)
    a, b = refs[:2]
    if scenario != "reference":
        q.stylometry = b.stylometry.model_copy(deep=True)
    if scenario == "missing_feature":
        q.stylometry.features.popitem()
    if scenario == "missing_task":
        q.stylometry.checks["zh_creative"] = "truncated"
    if scenario == "unknown":
        q.stylometry.checks["code_func"] = "unknown"
    info = task_routing(q, a, refs, stable=scenario != "veto")
    assert ("style" in info["behavior"]["signals"]) == (scenario in ("sibling", "unknown"))
    assert info["status"] != "review"
    assert "one_task" not in info["behavior"]["signals"]


async def test_registry_pair_history_cli_and_markdown(monkeypatch, tmp_path):
    refs, q, ep = fixtures(2)
    q.hard_probes = refs[3].hard_probes.model_copy(deep=True)
    engine = offline(monkeypatch, q)
    report = await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert report.reference_info["signed_pair"]["candidate"] == refs[2].model_id
    assert report.verdict == "INCONCLUSIVE"
    check = report.reference_info["task_routing"]
    assert check["status"] == "clue" and check["hard"]["signals"] == ["one_task"]
    registry = await engine.verify_against_registry(
        ep, claimed_model=refs[2].model_id, candidate_profiles=refs
    )
    assert registry.verdict == "VERIFIED_GENUINE" and "弱线索" in registry.summary_zh
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert store.list_summaries()[0]["task_status"] == "clue"
    assert json.loads(report_to_json(saved))["reference_info"]["task_routing"] == check
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=400, force_terminal=False))
    cli._render_report(saved)
    for text in (stream.getvalue(), report_to_markdown(saved)):
        assert "长题分流复核" in text and "仅一道题" in text
        assert ep.api_key not in text
    saved.reference_info.pop("task_routing")
    assert not task_evidence(saved) and "长题分流复核" not in report_to_markdown(saved)


@pytest.mark.parametrize(
    "original", ["VERIFIED_GENUINE", "SUSPICIOUS_MODIFIED", "FAKE_SPOOFED", "INCONCLUSIVE"]
)
async def test_review_can_only_raise_clean_to_retest(original, monkeypatch):
    refs, q, ep = fixtures(0)
    report = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[0].model_id, candidate_profiles=refs
    )
    report.verdict = original
    q.hard_probes = refs[2].hard_probes
    check = task_routing(q, refs[0], refs)
    assert check["status"] == "review"
    attach_task_routing(report, check)
    assert report.verdict == ("SUSPICIOUS_MODIFIED" if original == "VERIFIED_GENUINE" else original)
    assert "无法据此确认换模" in report.summary_zh


class GroupRelay(MockLLMBackend):
    def __init__(self, mode):
        super().__init__(21191)
        self.mode = mode
        self.calls = 0

    async def complete(self, endpoint, prompt, **kw):
        response = await super().complete(endpoint, prompt, **kw)
        self.calls += 1
        if kw["probe_kind"] == "behavioral":
            i = next(i for i, x in enumerate(BEHAVIORAL_PROBES) if x.probe_id == kw["probe_id"])
            if endpoint.base_url == "mock://relay" or self.mode == "echo_both":
                if self.mode in ("shape", "clipped", "joint"):
                    response.prompt_tokens += 23 * i
                if self.mode == "additive":
                    response.prompt_tokens += 73
                if self.mode == "clipped":
                    response.truncated = True
                if self.mode in ("echo", "echo_both", "joint"):
                    response.echoed_model = "temporary-alias"
        return response


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("clean", "limited"),
        ("shape", "clue"),
        ("joint", "review"),
        ("clipped", "limited"),
        ("additive", "limited"),
        ("echo", "clue"),
        ("echo_both", "limited"),
    ],
)
async def test_live_capture_and_unchanged_probe_budget(mode, expected, tmp_path):
    backend = GroupRelay(mode)
    target = EndpointConfig(provider="mock", base_url="mock://relay", model="sim-gpt-flagship")
    official = target.model_copy(update={"base_url": "mock://direct"})
    reg = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    async with UnifiedLLMClient(mock_backend=backend) as client:
        result = await VerityProbeEngine(reg, client).verify_live_ab(target, official)
    assert result.reference_info["task_routing"]["behavior"]["status"] == expected
    # Mock preflight is a local constant and never enters the mock backend.
    assert result.probe_stats["total_calls"] == backend.calls == 406
    assert "_task_observations" not in result.model_dump_json()
    if mode == "joint":
        assert result.verdict == "SUSPICIOUS_MODIFIED"
    if mode == "clipped":
        assert result.verdict == "INCONCLUSIVE"


async def test_unreported_gemini_model_cannot_count_as_echo():
    ep = EndpointConfig(provider="gemini", model="opaque", base_url="https://example.invalid")
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}]},
        )
    )
    async with UnifiedLLMClient(transport=transport) as client:
        reply = await client.complete(ep, "hello")
    assert reply.text == "OK" and reply.echoed_model is None


@pytest.mark.parametrize("count", [3, 4, 5, 6])
def test_jitter_envelope_is_invariant_to_the_gateway_offset(count):
    from itertools import product

    from verityprobe.task_routing import COUNT_JITTER

    base = {str(i): 100 + 8 * i for i in range(count)}
    for fluctuations in product((-COUNT_JITTER, 0, COUNT_JITTER), repeat=count):
        q = {k: v + 35 + fluctuations[int(k)] for k, v in base.items()}
        assert not _count_shape(q, base, set(base))["shift"]


@pytest.mark.parametrize(
    "variant", ["same", "unsigned", "wrong_release", "missing", "different_tasks"]
)
def test_moderate_count_shift_must_be_corroborated_for_review(variant):
    refs = decode_release(BUNDLED.read_bytes()).profiles
    ref = refs[0]
    donor = refs[4].model_copy(deep=True)
    query = ref.model_copy(deep=True)
    for k, row in donor.hard_probes.results.items():
        query.hard_probes.results[k].prompt_tokens = row.prompt_tokens + 11
    if variant == "unsigned":
        donor.source = "user"
    if variant == "wrong_release":
        next(iter(donor.single_token.values()))._release_version = 99
    if variant == "missing":
        donor.hard_probes.results.popitem()
    if variant == "different_tasks":
        donor.probe_pack_version = "different"
    info = task_routing(query, ref, [ref, donor])
    assert info["hard"]["status"] == ("review" if variant == "same" else "clue")
    assert info["hard"]["signals"] == (
        ["alternate_counts"] if variant == "same" else ["token_counts"]
    )


def test_weak_clue_is_not_a_verdict_and_incomplete_counts_do_not_accuse():
    from benchmarks.task_routing import measure

    refs = decode_release(BUNDLED.read_bytes()).profiles
    base = refs[0]
    clean = {k: r.prompt_tokens for k, r in base.hard_probes.results.items()}
    changed = {k: v + noise for (k, v), noise in zip(clean.items(), (-60, -10, 5, 60), strict=True)}
    assert measure(refs, base, changed) == "token_counts"
    assert measure(refs, base, changed, usage=False) == "limited"
    assert measure(refs, base, dict.fromkeys(clean, None)) == "limited"
