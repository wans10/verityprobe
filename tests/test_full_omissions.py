"""New full-panel deletion and limited-task controls use only synthetic counts."""

from itertools import combinations

import pytest
from test_direct_substitution import case
from test_pair_id import offline
from test_sibling_direction import panel

from verityprobe import direct_substitution as ds
from verityprobe import within_provider as wp
from verityprobe.sibling import STANDARD


def test_exact_17_prompt_tail_and_minimum_margin():
    query, claim, other = panel(8), panel(4), panel(7)
    for key in list(sorted(STANDARD))[:4]:
        query[key] = panel(9)[key]
    data = ds._full_omissions(query, claim, other, STANDARD)
    assert data
    js, _ = wp._distance_gaps(query, claim, other)
    records = wp._records(query, claim)
    kept = list(combinations(sorted(STANDARD), 17))
    assert len(kept) == 18
    assert data["max_omission_p"] == max(wp._tail(records, frozenset(s)) for s in kept)
    assert data["min_omission_gap"] == pytest.approx(min(sum(js[k] for k in s) / 17 for s in kept))
    assert ds._full_omissions(query, claim, other, wp.CHOICES) is None
    assert ds._full_omissions(query, claim, other, frozenset(sorted(STANDARD)[:7])) is None
    assert ds._full_omissions(query, query, other, STANDARD) is None
    assert ds._full_omissions(query, claim, claim, STANDARD) is None


def test_one_prompt_cannot_supply_the_entire_lead():
    query, claim = panel(7), panel(3)
    peer = panel(3)
    peer[min(STANDARD)] = query[min(STANDARD)]
    assert ds._full_omissions(query, claim, peer, STANDARD) is None


@pytest.mark.parametrize(
    "bad", ["none", "incomplete", "settings", "drift", "count", "signed", "template"]
)
async def test_limited_long_answers_never_promote(tmp_path, monkeypatch, bad):
    q, ep, refs = case(tmp_path, monkeypatch)
    for k in list(q.stylometry.checks)[:4]:
        q.stylometry.checks[k] = "truncated"
    if bad == "incomplete":
        q.stylometry.checks.popitem()
    if bad == "settings":
        q.sampling_settings["reasoning_effort"] = "high"
    if bad == "count":
        q.tokenizer.deltas.popitem()
    if bad == "signed":
        refs[-1].display_name += "changed"
    if bad == "template":
        q.protocol_dna.constant_template_suspect = True
    app = offline(monkeypatch, q, shift=bad == "drift")
    r = await app.verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert r.verdict != "FAKE_SPOOFED" and "direct_substitution" not in r.reference_info
    assert r.probe_stats["total_calls"] == 203
    if bad == "none":
        assert r.verdict == "SUSPICIOUS_MODIFIED"
        assert r.reference_info["short_contrast"]["short_answers"] == 180
        assert "暂不判定直接替换" in r.summary_zh
        assert "Incomplete long tasks" in r.summary_en
    else:
        assert "short_contrast" not in r.reference_info


@pytest.mark.parametrize(
    "condition",
    ["full", "missing_count", "timing", "limited_behavior", "unstable", "other_reference"],
)
async def test_additional_check_only_in_complete_stable_review(tmp_path, monkeypatch, condition):
    import json

    from verityprobe import engine
    from verityprobe.history import HistoryStore
    from verityprobe.report import report_to_json, report_to_markdown, substitution_evidence

    # Isolate the new check by holding two earlier independent screens at review.
    q, ep, refs = case(tmp_path, monkeypatch, query_n=7, lead_n=7, claim_n=3, other_n=2)
    for k in q.stylometry.checks:
        q.stylometry.checks[k] = "pass"
    if condition != "unstable":
        for i, key in enumerate(sorted(q.single_token)):
            if i % 3 == 1:
                q.single_token[key] = panel(8)[key]
    if condition == "missing_count":
        q.tokenizer.deltas.popitem()
    if condition == "limited_behavior":
        q.stylometry.checks[next(iter(q.stylometry.checks))] = "truncated"
    if condition == "other_reference":
        refs[-1].model_id = "not-original"
    monkeypatch.setattr(engine, "attach_directional_shift", lambda *args, **kw: None)
    monkeypatch.setattr(engine, "attach_within_provider", lambda *args, **kw: None)
    api = offline(monkeypatch, q, shift=condition == "timing")

    async def verify():
        return await api.verify_against_registry(
            ep, claimed_model=refs[1].model_id, candidate_profiles=refs
        )

    result = await verify()
    assert result.probe_stats["total_calls"] == 203
    evidence = result.reference_info.get("direct_substitution", {})
    if condition != "full":
        assert "full_omissions" not in evidence and result.verdict != "FAKE_SPOOFED"
        return
    assert result.verdict == "FAKE_SPOOFED" and evidence["triggered"]
    assert evidence["full_omissions"]["max_omission_p"] <= 0.01
    assert evidence["retest_reference"] == refs[0].model_id
    assert "17 题" in substitution_evidence(result)
    assert "17 prompts" in report_to_markdown(result)
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(result)
    saved = report_to_json(history.get_report(result.report_id))
    assert ep.api_key not in saved
    assert json.loads(saved)["reference_info"]["direct_substitution"] == evidence
    for k, v in [
        ("max_omission_p", 0.0101),
        ("max_omission_p", float("nan")),
        ("min_omission_gap", 0),
        ("min_omission_gap", True),
    ]:
        bad = result.model_copy(deep=True)
        bad.reference_info["direct_substitution"]["full_omissions"][k] = v
        assert not substitution_evidence(bad)
    monkeypatch.setattr(ds, "_full_omissions", lambda *args: None)
    old = await verify()
    assert old.verdict == "SUSPICIOUS_MODIFIED"
    for k in ("identification", "composite_similarity", "layers", "red_flags", "confidence"):
        assert getattr(old, k) == getattr(result, k)
