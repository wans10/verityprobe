"""Tests for reference overlap, abstentions and offline alternatives."""

import json
import random
from collections import Counter
from itertools import combinations
from math import comb

import pytest
from test_native_usage import calibrated, synthetic
from test_pair_id import fixtures, offline

from benchmarks import pair_weights, prompt_shift
from benchmarks.pair_id import directions
from benchmarks.sibling_direction import rows, split
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, decode_release
from verityprobe.pair_coverage import describe_overlap, reference_overlap
from verityprobe.pair_id import select_pair
from verityprobe.pair_review import attach_pair_consistency
from verityprobe.report import report_to_json, report_to_markdown

__all__ = ["calibrated"]


@pytest.mark.parametrize("index", [0, 2, 4])
def test_half_panel_against_exhaustive_subsets(index):
    profiles = decode_release(BUNDLED.read_bytes()).profiles
    a, b = profiles[index : index + 2]
    result = reference_overlap(a, b)
    assert result == reference_overlap(b, a)
    changes = []
    for pid, row in a.single_token.items():
        other = b.single_token[pid]
        changes.append(sum((Counter(row.counts) - Counter(other.counts)).values()))
    sums = [sum(chunk) for chunk in combinations(changes, 9)]
    assert len(sums) == comb(18, 9)
    assert result == dict(
        questions=18,
        identical=changes.count(0),
        half_questions=9,
        half_answers=90,
        min_changes=min(sums),
        max_changes=max(sums),
    )
    assert "无法估计" in describe_overlap(result)
    assert "references only" in describe_overlap(result, english=True)


@pytest.mark.parametrize(
    "problem",
    ["missing", "legacy", "invalid", "partial", "personal", "cross", "duplicate", "settings"],
)
def test_no_summary_on_unmatched_input(problem):
    refs = decode_release(BUNDLED.read_bytes()).profiles
    a, b = refs[4:]
    row = next(iter(a.single_token.values()))
    if problem == "missing":
        a.single_token.popitem()
    if problem == "legacy":
        row._release_version = 1
    if problem == "invalid":
        row.counts = {"bad": True}
    if problem == "partial":
        row.counts = {"x": 9}
    if problem == "personal":
        a.source = "user"
    if problem == "cross":
        a = refs[0]
    if problem == "duplicate":
        a = b
    if problem == "settings":
        a.sampling_settings = {}
    assert reference_overlap(a, b) is None


@pytest.mark.parametrize("index", range(6))
async def test_coverage_is_reference_only(index, monkeypatch, tmp_path):
    refs, q, ep = fixtures(index)
    pair = select_pair(ep, refs)
    baseline = reference_overlap(*pair)

    def assert_coverage(report):
        data = report.reference_info["pair_coverage"]
        assert all(data[k] == v for k, v in baseline.items())
        assert data["summary_zh"] in report_to_markdown(report)
        assert data["summary_en"] in report_to_markdown(report)
        assert ep.api_key not in report_to_json(report)
        assert report.probe_stats["total_calls"] == 203

    engine = offline(monkeypatch, q)
    ordinary = await engine.identify(ep, candidate_profiles=refs)
    assert "pair_coverage" not in ordinary.reference_info
    selected = await engine.identify(ep, candidate_profiles=refs[::-1], signed_pair=True)
    assert_coverage(selected)
    assert selected.identification == ordinary.identification
    store = HistoryStore(tmp_path / "h.json")
    store.add_report(selected)
    assert_coverage(store.get_report(selected.report_id))
    q.tokenizer.available = False
    skipped = await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert skipped.reference_info["signed_pair"]["candidate"] is None
    assert_coverage(skipped)


async def test_joint_retest_no_identity_and_no_hidden_calls(calibrated, monkeypatch, tmp_path):
    refs, q, ep = fixtures(4)
    hard = next(
        k
        for k, r in refs[4].hard_probes.results.items()
        if abs(r.score - refs[5].hard_probes.results[k].score) >= 0.5
    )
    q.hard_probes.results[hard] = refs[5].hard_probes.results[hard].model_copy(deep=True)
    engine = offline(monkeypatch, q)
    sent = []

    async def serve(_ep, prompt):
        i = len(sent)
        sent.append(prompt)
        return json.dumps(synthetic("gemini", i, 50)).encode()

    monkeypatch.setattr(engine.client, "native_usage_probe", serve)
    opts = {"candidate_profiles": refs, "signed_pair": True}
    baseline = await engine.identify(ep, **opts)
    after = await engine.identify(ep, **opts, usage_check=True)
    assert len(sent) == 4
    for attr in ("verdict", "confidence", "identification", "composite_similarity", "red_flags"):
        assert getattr(after, attr) == getattr(baseline, attr)
    info = after.reference_info
    assert info["signed_pair"] == baseline.reference_info["signed_pair"]
    assert info["reasoning_check"]["reason"] == "flat_usage"
    assert info["pair_consistency"]["status"] == "limited"
    assert info["pair_consistency"]["review"] == "task_and_flat_usage"
    assert "pair_review" not in info and "单独复测长题" in report_to_markdown(after)
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(after)
    assert store.list_summaries()[0]["task_usage_review"]
    assert json.loads(report_to_json(store.get_report(after.report_id)))["reference_info"] == info
    for fault in (
        "incomplete",
        "wrong_peer",
        "missing",
        "tokenizer",
        "shift",
        "metadata",
        "partial",
        "cross",
        "no_disagreement",
        "bad_type",
    ):
        r = after.model_copy(deep=True)
        details = r.reference_info
        del details["pair_consistency"]
        task = details["task_routing"]
        usage = details["reasoning_check"]
        if fault == "incomplete":
            usage["answered"] = 3
        if fault == "wrong_peer":
            task["alternative"] = "unknown"
        if fault == "missing":
            usage["metered"] = 3
        if fault == "tokenizer":
            task["tokenizer_aligned"] = False
        if fault == "shift":
            task["hard"]["counts"]["shift"] = True
        if fault == "metadata":
            task["hard"]["signals"] = ["metadata"]
        if fault == "partial":
            usage["opposite"] = 3
        if fault == "cross":
            usage["provider"] = "anthropic"
        if fault == "no_disagreement":
            task["hard"]["outcomes"]["opposite"] = 0
        if fault == "bad_type":
            usage["matching"] = False
        attach_pair_consistency(r, q, select_pair(ep, refs))
        assert "review" not in details["pair_consistency"]


def test_offline_rules_match_original_and_reverse():
    refs = decode_release(BUNDLED.read_bytes()).profiles
    rng = random.Random(8310451)
    for i, ref in enumerate(refs):
        x, q = split(ref, rng)
        y, _ = split(refs[i ^ 1], rng)
        args = rows(q), rows(x), rows(y)
        out = pair_weights.compare(*args, 5)
        back = pair_weights.compare(args[0], args[2], args[1], 5)
        assert (out["original"] if out["original"] in ("claim", "other") else "skip") == directions(
            *args
        )[1]
        for k, v in out.items():
            assert back[k] == {"claim": "other", "other": "claim"}.get(v, v)
        assert prompt_shift.shifted_prompts(*args) is None


def test_local_screen_exact_counts():
    for k in range(21):
        for hit in range(max(k - 10, 0), min(10, k) + 1):
            count = sum(comb(10, n) * comb(10, k - n) for n in range(hit, min(k, 10) + 1))
            assert count * comb(20, 10) == prompt_shift.upper_count(hit, k) * comb(20, k)
    a, b = decode_release(BUNDLED.read_bytes()).profiles[4:]
    q = a.model_copy(deep=True)
    assert not prompt_shift.shifted_prompts(q.single_token, a.single_token, b.single_token)
    q.single_token = b.model_copy(deep=True).single_token
    assert prompt_shift.shifted_prompts(q.single_token, a.single_token, b.single_token)
