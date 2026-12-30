"""Cross-check the existing signed-pair diagnostics without promoting model identity."""

import json
from itertools import product

import pytest
from test_pair_id import fixtures, offline

from verityprobe.history import HistoryStore
from verityprobe.pair_review import attach_pair_review
from verityprobe.report import report_to_json, report_to_markdown


@pytest.fixture
async def base(monkeypatch):
    refs, q, ep = fixtures(2)
    report = await offline(monkeypatch, q).identify(ep, candidate_profiles=refs, signed_pair=True)
    assert report.reference_info["signed_pair"]["candidate"] == refs[2].model_id
    assert "pair_review" not in report.reference_info
    return report


def group(near, far):
    return {
        "completed": 4,
        "counts": {"shift": False, "context": False},
        "outcomes": {"matching": near, "opposite": far, "distinct": near + far},
    }


async def test_direction_matrix_and_no_double_counting(base):
    for usage, votes in product(
        ("consistent", "limited", "divergent", "skipped", None), product(range(3), repeat=4)
    ):
        report = base.model_copy(deep=True)
        info = report.reference_info
        if usage:
            info["reasoning_check"] = {
                "status": usage,
                "opposite": 1,
                "review": {"reason": "single_opposite"},
            }
        a, b, c, d = votes
        info["task_routing"].update(behavior=group(a, b), hard=group(c, d))
        attach_pair_review(report)
        review = info.get("pair_review")
        expected = usage == "divergent" or b + d >= 2 or b + d == 1 and a + c > 0
        assert bool(review) == expected
        if review:
            assert review["task_matching"] == a + c and review["task_opposite"] == b + d
            assert review["usage_divergent"] == (usage == "divergent")
        for key in (
            "identification",
            "confidence",
            "verdict",
            "composite_similarity",
            "probe_stats",
            "red_flags",
            "closest_models",
        ):
            assert getattr(report, key) == getattr(base, key)
        assert info["signed_pair"] == base.reference_info["signed_pair"]
        snapshot = report.model_dump()
        attach_pair_review(report)
        assert report.model_dump() == snapshot


@pytest.mark.parametrize(
    "problem",
    [
        "absent",
        "refused",
        "wrong_anchor",
        "wrong_peer",
        "not_paired",
        "unstable",
        "offset",
        "template",
        "metadata",
        "invalid",
        "unmatched",
        "wrong_version",
        "partial",
    ],
)
async def test_not_comparable_never_promotes_votes(base, problem):
    info = base.reference_info
    routing = info["task_routing"]
    routing.update(hard=group(1, 2), behavior=group(0, 0))
    if problem == "absent":
        del info["signed_pair"]
    elif problem == "refused":
        info["signed_pair"].update(candidate=None, reason="insufficient")
    elif problem == "wrong_anchor":
        routing["reference"] = "wrong"
    elif problem == "wrong_peer":
        routing["alternative"] = "other"
    elif problem == "not_paired":
        info.pop("task_routing")
    elif problem == "unstable":
        routing["reason"] = "incomparable"
    elif problem == "offset":
        routing["hard"]["counts"]["shift"] = True
    elif problem == "template":
        routing["hard"]["counts"]["context"] = True
    elif problem == "metadata":
        routing["hard"]["signals"] = ["metadata"]
    elif problem == "invalid":
        routing["hard"]["outcomes"]["matching"] = True
    elif problem == "unmatched":
        routing["tokenizer_aligned"] = False
    elif problem == "wrong_version":
        info["library_version"] = 1
    elif problem == "partial":
        routing["hard"]["completed"] = 1
    attach_pair_review(base)
    assert "pair_review" not in info


async def test_real_mixed_outcomes_reach_history_and_export(tmp_path, monkeypatch):
    refs, q, ep = fixtures(0)
    keys = sorted(q.hard_probes.results)[:2]
    for k in keys:
        for p in (refs[0], q):
            p.hard_probes.results[k].score = 1
            p.hard_probes.results[k].passed = True
        refs[1].hard_probes.results[k].score = 0
        refs[1].hard_probes.results[k].passed = False
    q.hard_probes.results[keys[0]].score = 0
    q.hard_probes.results[keys[0]].passed = False
    engine = offline(monkeypatch, q)
    normal = await engine.identify(ep, candidate_profiles=refs)
    report = await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert report.reference_info["signed_pair"]["candidate"] == refs[0].model_id
    review = report.reference_info["pair_review"]
    assert review["reason"] == "mixed_tasks"
    assert review["task_opposite"] >= 1 and review["task_matching"] >= 1
    assert report.verdict == normal.verdict == "INCONCLUSIVE"
    assert report.probe_stats["total_calls"] == 203
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.list_summaries()[0]["pair_review"] is True
    saved = store.get_report(report.report_id)
    assert review == json.loads(report_to_json(saved))["reference_info"]["pair_review"]
    md = report_to_markdown(saved)
    assert review["summary_zh"] in md and review["summary_en"] in md and ep.api_key not in md
