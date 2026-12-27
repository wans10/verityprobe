"""Use real identification and synthetic controls. No endpoint or external state."""

import json
from itertools import product

import pytest
from test_native_usage import calibrated, synthetic
from test_pair_id import fixtures, offline
from test_reasoning import configured, response

from verityprobe import cli
from verityprobe.history import HistoryStore
from verityprobe.pair_id import select_pair
from verityprobe.pair_review import attach_pair_consistency
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.sibling import tokenizer_agreement

__all__ = ["calibrated", "configured"]


@pytest.mark.parametrize(
    "index,case",
    list(product(range(6), ("agree", "opposite", "minority", "flat", "missing", "mismatch"))),
)
async def test_combined_decision(index, case, configured, calibrated, monkeypatch, tmp_path):
    refs, q, ep = fixtures(index)
    ep.model = refs[index ^ 1].model_id
    if case == "missing":
        q.tokenizer.available = False
    if case == "mismatch":
        q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] += 1
    engine = offline(monkeypatch, q)
    args = {"signed_pair": True, "candidate_profiles": refs[::-1]}
    before = await engine.identify(ep, **args)
    assert "pair_consistency" not in before.reference_info
    calls = []

    async def fake(_ep, prompt):
        i = len(calls)
        calls.append(prompt)
        higher = (index % 2 == 0) != (case == "opposite" or case == "minority" and i == 2)
        amount = (600 if higher else 80 if index < 2 else 50) + (0 if case == "flat" else i)
        payload = response(i, amount) if index < 2 else synthetic(ep.provider, i, amount)
        return json.dumps(payload).encode()

    monkeypatch.setattr(
        engine.client, "reasoning_probe" if index < 2 else "native_usage_probe", fake
    )
    report = await engine.identify(ep, usage_check=True, **args)
    joint = report.reference_info["pair_consistency"]
    expected = {"agree": "aligned", "opposite": "conflict", "minority": "review"}
    assert joint["status"] == expected.get(case, "limited")
    if case in ("missing", "mismatch"):
        assert not calls and joint["reason"] == "tokenizer"
        assert not report.reference_info["signed_pair"]["candidate"]
    else:
        assert len(calls) == (12 if index < 2 else 4)
        assert joint["tokenizer_exact"] == joint["tokenizer_shared"] == 12
        assert report.reference_info["signed_pair"]["candidate"] == refs[index].model_id
    assert before.reference_info["signed_pair"] == report.reference_info["signed_pair"]
    for k in (
        "verdict",
        "confidence",
        "composite_similarity",
        "identification",
        "closest_models",
        "red_flags",
    ):
        assert getattr(before, k) == getattr(report, k)
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["pair_consistency"] == joint
    assert joint["summary_zh"] in report_to_markdown(saved)
    assert joint["summary_en"] in report_to_markdown(saved)
    assert ep.api_key not in report_to_markdown(saved)
    if index == 0:
        with cli.console.capture() as capture:
            cli._render_report(saved)
        assert "联合复核" in capture.get()


async def test_sparse_consensus_and_legacy_reports(monkeypatch):
    refs, q, ep = fixtures()
    report = await offline(monkeypatch, q).identify(ep, candidate_profiles=refs, signed_pair=True)
    pair = select_pair(ep, refs)
    base = {
        "requests": 12,
        "metered": 12,
        "decisive": 12,
        "matching": 12,
        "opposite": 0,
        "status": "consistent",
    }
    for changes, status in [
        ({"matching": 8, "decisive": 8, "excluded": {"invalid": 4}}, "limited"),
        ({"matching": 8, "decisive": 8, "status": "limited", "reason": "conflict"}, "limited"),
        ({"matching": True}, "limited"),
        ({"opposite": False}, "limited"),
        ({"metered": 11}, "limited"),
        ({"reason": "request"}, "limited"),
        ({"status": "divergent"}, "conflict"),
        ({}, "aligned"),
    ]:
        r = report.model_copy(deep=True)
        r.reference_info["reasoning_check"] = {**base, **changes}
        attach_pair_consistency(r, q, pair)
        assert r.reference_info["pair_consistency"]["status"] == status
        after = r.model_dump()
        attach_pair_consistency(r, q, pair)
        assert after == r.model_dump()
    for state in ("clue", "review"):
        r = report.model_copy(deep=True)
        r.reference_info["reasoning_check"] = base
        r.reference_info["task_routing"]["status"] = state
        attach_pair_consistency(r, q, pair)
        assert r.reference_info["pair_consistency"]["reason"] == "task_signal"
    report.reference_info["reasoning_check"] = base
    report.reference_info["library_version"] = 1
    attach_pair_consistency(report, q, pair)
    assert "pair_consistency" not in report.reference_info


def test_tokenizer_shared_counts():
    refs, q, ep = fixtures()
    pair = select_pair(ep, refs)
    for k in range(3):
        assert tokenizer_agreement(q, *pair) == (12 - k, 12 - k)
        q.tokenizer.deltas.pop(next(iter(q.tokenizer.deltas)))
    assert tokenizer_agreement(q, *pair) == (9, 9)
    q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] = True
    assert tokenizer_agreement(q, *pair) == (9, 8)
