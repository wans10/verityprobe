"""Retest leads are a separate field. No identification, score or extra calls."""

import json
import math
from dataclasses import replace
from itertools import combinations, permutations

import pytest
from test_direct_substitution import case
from test_pair_id import offline
from test_sibling_direction import panel

from benchmarks.retest_contrast import simulate
from verityprobe import engine
from verityprobe.coded import align
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_markdown
from verityprobe.retest_contrast import Comparison, comparisons, review_index, stable_lead
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence

DATA = (
    Comparison(0.18, 0.0025, 0.01),
    Comparison(0.15, 0.01, 0.02),
    Comparison(0.16, 0.005, 0.004),
    Comparison(0.28, 0.0001, 0.0002),
)


def test_review_uses_fixed_declaration_and_unique_nearest():
    for order in permutations(range(4)):
        group = tuple(DATA[i] for i in order)
        assert order[review_index(group, order.index(0))] == 1
    assert review_index(DATA, 1) is None
    assert review_index((replace(DATA[0], distance=0.10), *DATA[1:]), 0) == 0
    assert review_index((DATA[0], DATA[1], DATA[1], DATA[3]), 0) is None
    assert review_index(DATA[:3], 0) is None and review_index(DATA + (DATA[1],), 0) is None
    assert review_index(DATA, False) is None and review_index(DATA, -1) is None


@pytest.mark.parametrize("bad", [True, "0.01", None, math.nan, math.inf, -1, 1.1, 0])
def test_unusable_peer_vetoes_entire_panel(bad):
    for field in ("overall_p", "varying_p", "distance"):
        assert review_index((*DATA[:3], replace(DATA[3], **{field: bad})), 0) is None


def example(tmp_path, monkeypatch, own=False):
    q, ep, refs = case(
        tmp_path, monkeypatch, query_n=7, claim_n=4, lead_n=3 if own else 7, other_n=2
    )
    for k in q.stylometry.checks:
        q.stylometry.checks[k] = "pass"
    counts = (
        [7, 5, 7, 7, 7, 6, 6, 9, 8, 9, 8, 7, 8, 5, 8, 7, 8, 7]
        if own
        else [8, 9, 7, 9, 5, 7, 9, 8, 5, 6, 8, 9, 2, 9, 4, 5, 8, 7]
    )
    q.single_token = {k: panel(n)[k] for k, n in zip(sorted(STANDARD), counts, strict=True)}
    return q, ep, refs


def test_analytic_minimum_agrees_with_all_153_pairs(tmp_path, monkeypatch):
    q, _, refs = example(tmp_path, monkeypatch)
    rows = q.single_token
    tables = [align(p, q).single_token for p in refs if p.family == refs[1].family]
    winner = review_index(comparisons(rows, tables), 1)
    assert winner == 0
    distances = [
        {k: jensen_shannon_divergence(rows[k].counts, ref[k].counts) for k in STANDARD}
        for ref in tables
    ]
    gaps = [
        math.fsum(d[k] - distances[0][k] for k in STANDARD - set(omit)) / 16
        for omit in combinations(STANDARD, 2)
        for d in distances[1:]
    ]
    assert len(gaps) == 459 and min(gaps) > 0
    assert stable_lead(rows, tables, winner) == pytest.approx(min(gaps), abs=1e-14)
    assert stable_lead(rows, [rows, *tables[1:]], 0) is None
    assert stable_lead(rows, tables[:-1], 0) is None
    fragile = {**tables[0]}
    for k in sorted(STANDARD)[:2]:
        fragile[k] = panel(1)[k]
    assert stable_lead(rows, [tables[0], fragile, *tables[2:]], 0) is None


@pytest.mark.parametrize("own", [True, False])
async def test_retest_is_non_decisive_and_exportable(tmp_path, monkeypatch, own):
    q, ep, refs = example(tmp_path, monkeypatch, own)
    app = offline(monkeypatch, q)

    async def run(candidates):
        return await app.verify_against_registry(
            ep, candidate_profiles=candidates, claimed_model=refs[1].model_id, direct_check=True
        )

    after = await run(refs)
    hint = after.reference_info["retest_contrast"]
    assert hint["claim_nearest"] is own
    assert hint["reference"] == refs[1 if own else 0].model_id
    assert hint["min_two_omission_gap"] > 0 and hint["same_samples"]
    assert after.verdict == "SUSPICIOUS_MODIFIED" and after.probe_stats["total_calls"] == 203
    assert not after.identification.model_id
    md = report_to_markdown(after)
    assert ("声明型号仍最接近" if own else "去掉任意两题") in md
    assert ("closest of the four" if own else "two omissions") in md
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(after)
    assert store.get_report(after.report_id).reference_info["retest_contrast"] == hint
    q.model_id = "renamed"
    assert (await run(refs[::-1])).reference_info["retest_contrast"] == hint
    monkeypatch.setattr(engine, "attach_retest_contrast", lambda *args: None)
    before = await run(refs)
    assert "retest_contrast" not in before.reference_info
    assert ep.api_key not in json.dumps(after.model_dump())
    for k in (
        "verdict",
        "confidence",
        "identification",
        "composite_similarity",
        "layers",
        "red_flags",
        "probe_stats",
    ):
        assert getattr(after, k) == getattr(before, k)


@pytest.mark.parametrize(
    "issue", ["truncated", "changed", "drift", "missing_count", "unmatched", "template", "ordinary"]
)
async def test_ineligible_cases_have_no_new_lead(tmp_path, monkeypatch, issue):
    q, ep, refs = example(tmp_path, monkeypatch)
    if issue == "truncated":
        q.stylometry.checks[next(iter(q.stylometry.checks))] = "truncated"
    if issue == "changed":
        q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] += 1
    if issue == "missing_count":
        q.tokenizer.deltas.popitem()
    if issue == "template":
        q.protocol_dna.constant_template_suspect = True
    if issue == "unmatched":
        q.probe_pack_version = "unsupported"
    report = await offline(monkeypatch, q, shift=issue == "drift").verify_against_registry(
        ep,
        candidate_profiles=refs,
        claimed_model=refs[1].model_id,
        direct_check=issue != "ordinary",
    )
    assert "retest_contrast" not in report.reference_info


def test_offline_simulation_is_reproducible():
    a = simulate(1, 1357)
    assert a == simulate(1, 1357) and a["requests"] == 0 and a["synthetic"]
    assert a["totals"]["missing"] == {"total": 12, "no_hint": 12}
    for kind, counts in a["totals"].items():
        assert counts["total"] == (36 if kind == "substitution" else 12)
        assert sum(counts.values()) == 2 * counts["total"]
