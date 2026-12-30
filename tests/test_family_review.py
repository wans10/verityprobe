"""Corroborated retests must preserve all abstentions on identity and scoring."""

import io
import json
import math
from copy import deepcopy
from itertools import product

import pytest
from rich.console import Console
from test_pair_id import fixtures, offline

from verityprobe import cli, engine
from verityprobe.coded import align
from verityprobe.family_review import _short_lead, attach_family_review
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_json, report_to_markdown

DIRECTIONS = [(i, j) for i, j in product(range(6), repeat=2) if (i in (2, 3)) != (j in (2, 3))]


@pytest.mark.parametrize(("source", "claimed"), DIRECTIONS)
async def test_mismatched_direction_gets_retest_without_score(
    source, claimed, monkeypatch, tmp_path
):
    refs, q, ep = fixtures(source)
    q.protocol_dna.echoed_models = [refs[claimed].model_id]
    claim = refs[claimed]
    app = offline(monkeypatch, q)
    collect = app.collect_fingerprint
    calls = []

    async def observe(*args, **kw):
        calls.append(kw["depth"])
        return await collect(*args, **kw)

    app.collect_fingerprint = observe

    async def check(panel):
        return await app.verify_against_registry(
            ep, claimed_model=claim.model_id, candidate_profiles=panel
        )

    report = await check(refs)
    assert calls == ["standard"] and report.probe_stats["total_calls"] == 203
    info = report.reference_info["family_review"]
    assert info["matched_family"] == refs[source].family
    assert info["original_verdict"] == "INCONCLUSIVE" and info["same_samples"]
    assert info["minimum_gap"] >= 0.06 and info["stable_prompts"] == 18 and info["distance"] <= 0.15
    assert report.verdict == "SUSPICIOUS_MODIFIED" and report.confidence == 0
    assert report.identification.level == "unknown" and report.identification.model_id is None
    assert (await check(refs[::-1])).reference_info["family_review"] == info
    assert report.composite_similarity is None and report.similarity_status == "sampling_mismatch"
    assert "Prioritize a retest" in report.summary_en
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    data = json.loads(report_to_json(saved))
    assert data["composite_similarity"] is None and data["reference_info"]["family_review"] == info
    history = store.list_summaries()[0]
    assert (
        history["composite_similarity"] is None
        and history["similarity_status"] == "sampling_mismatch"
    )
    sink = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=sink, width=280))
    cli._render_report(saved)
    for text in (sink.getvalue(), report_to_markdown(saved)):
        assert "优先复测" in text and "不适用" in text and "pair-test-key" not in text
    monkeypatch.setattr(engine, "attach_family_review", lambda *args: None)
    original = await check(refs)
    assert original.verdict == "INCONCLUSIVE"
    assert (original.identification, original.layers, original.confidence) == (
        report.identification,
        report.layers,
        report.confidence,
    )


@pytest.mark.parametrize(
    "case",
    [
        "missing_usage",
        "unstable",
        "wrong_counts",
        "replay",
        "settings",
        "template",
        "missing_task",
        "invalid_limit",
        "missing_key",
        "incomplete",
        "mismatch",
        "duplicate",
        "mixed_version",
        "missing_ref",
        "aliased",
        "quick",
        "unequal",
        "tainted",
        "other_version",
    ],
)
async def test_vetoes_incomplete_or_inconsistent_support(case, monkeypatch):
    refs, q, ep = fixtures(0)
    claim = refs[2]
    if case == "missing_usage":
        q.tokenizer.available = False
    elif case == "wrong_counts":
        q.tokenizer = deepcopy(refs[4].tokenizer)
        q.sampling_settings = refs[4].sampling_settings.copy()
    elif case == "replay":
        rows = align(refs[0], q).single_token
        for pid, r in q.single_token.items():
            r.counts = rows[pid].counts.copy()
    elif case == "settings":
        q.sampling_settings["reasoning_effort"] = "high"
    elif case == "template":
        q.protocol_dna.constant_template_suspect = True
    elif case == "missing_task":
        q.stylometry.features.clear()
    elif case == "invalid_limit":
        q.sampling_settings["min_tokens_single"] = True
    elif case == "missing_key":
        q.sampling_settings.pop("token_param")
    elif case == "incomplete":
        next(iter(q.single_token.values())).counts = {}
    elif case == "mismatch":
        q.tokenizer.deltas["digits_long"] += 1
    elif case == "duplicate":
        refs[-1].profile_id = refs[-2].profile_id
    elif case == "mixed_version":
        next(iter(refs[-1].single_token.values()))._release_version = 1
    elif case == "missing_ref":
        refs.pop()
    elif case == "aliased":
        q.protocol_dna.echoed_models = [refs[0].model_id]
        for row in q.single_token.values():
            row.counts = {"z": 10}
    elif case == "quick":
        q.depth = "quick"
    elif case == "unequal":
        refs[-1].sampling_settings["supports_temperature"] = True
        refs[1].sampling_settings["supports_temperature"] = True
    elif case == "tainted":
        q.protocol_dna.mixed_backend_suspect = True
    elif case == "other_version":
        for ref in refs:
            for row in ref.single_token.values():
                row._release_version = 3
    report = await offline(monkeypatch, q, shift=case == "unstable").verify_against_registry(
        ep, claimed_model=claim.model_id, candidate_profiles=refs
    )
    assert "family_review" not in report.reference_info


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("permutation_p", 0),
        ("permutation_p", 0.00201),
        ("permutation_p", math.nan),
        ("permutation_p", True),
        ("permutation_p", None),
        ("excess_jsd", math.inf),
        ("excess_jsd", 0.0599),
        ("excess_jsd", False),
        ("paired_answers", 179),
        ("within_scan", {"suspect": True}),
        ("reference_window", {"suspect": True}),
    ],
)
async def test_bad_short_evidence(field, value, monkeypatch):
    refs, q, ep = fixtures(0)
    monkeypatch.setattr(engine, "attach_family_review", lambda *args: None)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[2].model_id, candidate_profiles=refs
    )
    assert r.verdict == "INCONCLUSIVE" and "count_conflict" in r.reference_info
    r.layers[0].details[field] = value
    attach_family_review(r, q, refs[2], refs)
    assert r.verdict == "INCONCLUSIVE" and "family_review" not in r.reference_info


def test_one_prompt_advantage_and_a_tie_cannot_decide_family():
    refs, q, _ = fixtures(0)
    assert _short_lead(q, refs)[0] == "openai"
    refs[2].single_token = deepcopy(refs[0].single_token)
    assert _short_lead(q, refs) is None
    for pid in sorted(q.single_token)[:1]:
        refs[2].single_token[pid].counts = {"unique": 10}
    assert _short_lead(q, refs) is None
    assert _short_lead(q, refs[::-1]) is None


@pytest.mark.parametrize("index", range(6))
async def test_usage_disagreement_does_not_erase_answer_drift(index, monkeypatch):
    refs, q, ep = fixtures(index)
    for d in q.single_token.values():
        d.counts = {next(iter(d.counts)): 10}
    claim = refs[index]
    q.tokenizer = next(r.tokenizer for r in refs if r.family != claim.family)
    app = offline(monkeypatch, q)

    async def check():
        return await app.verify_against_registry(
            ep, claimed_model=claim.model_id, candidate_profiles=refs
        )

    report = await check()
    assert report.verdict == "SUSPICIOUS_MODIFIED" and report.confidence == 0
    note = report.reference_info["metering_review"]
    assert (
        note["original_verdict"] == "FAKE_SPOOFED"
        and note["without_counts"] == "SUSPICIOUS_MODIFIED"
    )
    assert note["minimum_gap"] >= 0.06 and note["distance"] <= 0.15 and note["same_samples"]
    assert report.similarity_status == "measured" and "证据有分歧" in report_to_markdown(report)
    assert "Check gateway metering" in report.summary_en
    monkeypatch.setattr(engine, "metering_review", lambda *args: None)
    prior = await check()
    assert prior.verdict == "FAKE_SPOOFED"
    assert (prior.composite_similarity, prior.identification, prior.red_flags, prior.layers) == (
        report.composite_similarity,
        report.identification,
        report.red_flags,
        report.layers,
    )


async def test_keep_strong_evidence_without_counts(monkeypatch):
    refs, q, ep = fixtures(0)
    q.tokenizer = refs[2].tokenizer
    for row in q.single_token.values():
        row.counts = {list(row.counts)[1]: 10}
    short, _, style, hard, tail = engine._compare_layers(q, refs[0], refs, registry=True)
    result = engine.fuse_verification_verdict(short, {}, style, q.protocol_dna, hard, tail)
    assert result[0] == "FAKE_SPOOFED"

    def forbid(*args, **kwargs):
        pytest.fail("independent evidence must bypass metering veto")

    monkeypatch.setattr(engine, "metering_review", forbid)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[0].model_id, candidate_profiles=refs
    )
    assert r.verdict == "FAKE_SPOOFED"
    assert "metering_review" not in r.reference_info


async def test_alert_stands_when_another_model_is_closer(monkeypatch):
    refs, q, ep = fixtures(0)
    q.tokenizer = refs[2].tokenizer
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert r.verdict == "FAKE_SPOOFED"
    assert "metering_review" not in r.reference_info
