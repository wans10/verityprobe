"""Independent combinatorial oracle, paired controls and report round trips."""

from __future__ import annotations

import io
import json
import math
from collections import Counter
from itertools import combinations, product

import pytest
from rich.console import Console

from benchmarks.sibling_direction import evaluate, split
from verityprobe import cli, engine
from verityprobe.coded import answer_code
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, LEGACY_BUNDLE, decode_release
from verityprobe.models import EndpointConfig, SingleTokenDistribution
from verityprobe.report import report_to_json, report_to_markdown, sibling_evidence
from verityprobe.sibling import (
    LIMIT,
    STANDARD,
    _allocations,
    _direction,
    paired_evidence,
    sibling_check,
)


def panel(n):
    """Two synthetic, valid options for each of the 18 standard questions."""
    words = [
        ("dog", "cat"),
        ("北京", "南京"),
        ("london", "oslo"),
        ("heads", "tails"),
        ("正面", "反面"),
        ("red", "blue"),
        ("红", "黄"),
        ("apple", "pear"),
        ("a", "b"),
        ("july", "march"),
        ("7", "8"),
        ("7", "8"),
        ("7", "8"),
        ("mars", "earth"),
        ("python", "java"),
        ("rock", "paper"),
        ("石头", "布"),
        ("李", "张"),
    ]
    return {
        pid: SingleTokenDistribution(probe_id=pid, total_trials=10, counts={a: n, b: 10 - n})
        for pid, (a, b) in zip(sorted(STANDARD), words, strict=True)
    }


def inputs():
    refs = [p for p in decode_release(BUNDLED.read_bytes()).profiles if p.family == "anthropic"]
    for p, n in zip(refs, [9, 1], strict=True):
        for k, row in panel(n).items():
            p.single_token[k].counts = {answer_code(k, w): c for w, c in row.counts.items()}
    query = refs[0].model_copy(
        deep=True,
        update={
            "profile_id": "unknown",
            "model_id": "hidden",
            "family": "unknown",
            "provider": "openai_compat",
            "source": "user",
            "single_token": panel(2),
            "content_sha256": "",
        },
    )
    return query, refs


@pytest.mark.parametrize(
    "n,groups", [(5, ((0, 4), (2, 3), (5, 3))), (5, ((1, 10),)), (10, ((0, 9), (1, 6), (8, 5)))]
)
def test_exact_counts_match_all_labeled_allocations(n, groups):
    labels = [w for w, freq in groups for _ in range(freq)]
    expected = Counter(map(sum, combinations(labels, n)))
    assert dict(_allocations(groups, n)) == expected
    assert sum(expected.values()) == math.comb(2 * n, n)


def test_joint_tail_matches_enumeration_and_includes_ties():
    def data(a):
        return {
            k: SingleTokenDistribution(probe_id=k, counts={"a": x, "b": 2 - x}, total_trials=2)
            for k, x in zip("xyz", a, strict=True)
        }

    q, ref, prior = data([1, 2, 2]), data([1, 0, 0]), data([2, 2, 2])
    p, count = _direction(q, ref, prior, 2)
    choices = list(combinations("aabb", 2))
    expected = sum(sum(row.count("a") for row in test) >= 5 for test in product(choices, repeat=3))
    assert count == 3 and p == expected / 6**3


@pytest.mark.parametrize("n,expected", [(2, "other"), (5, "both"), (8, "claim")])
def test_directions_reverse_without_selecting_a_smaller_p(n, expected):
    query, a, b = panel(n), panel(9), panel(1)
    first = paired_evidence(query, a, b)
    second = paired_evidence(query, b, a)
    assert first["reason"] == expected
    assert second["reason"] == {"claim": "other", "other": "claim", "both": "both"}[expected]
    assert first["toward_claim_p"] == second["toward_other_p"]
    assert first["toward_other_p"] == second["toward_claim_p"]
    assert first["claim_jsd"] == second["other_jsd"]
    assert first["threshold"] == LIMIT == 0.0025


def test_reordering_and_encoding_cannot_change_the_result():
    q, refs = inputs()
    expected = paired_evidence(q.single_token, panel(9), panel(1))
    check = sibling_check(q, refs[0], refs[::-1], unstable=False)
    assert all(check[k] == v for k, v in expected.items())
    assert not any("~" in w for r in q.single_token.values() for w in r.counts)
    assert all(w.startswith("~") for p in refs for r in p.single_token.values() for w in r.counts)
    assert all(
        answer_code(k, w) not in json.dumps(check)
        for k, r in q.single_token.items()
        for w in r.counts
    )


@pytest.mark.parametrize(
    "condition,reason",
    [
        ("single", "absent"),
        ("ambiguous", "absent"),
        ("unsigned", "absent"),
        ("duplicate_id", "absent"),
        ("mixed_release", "absent"),
        ("quick", "absent"),
        ("missing", "incomplete"),
        ("error", "incomplete"),
        ("reused", "repeated"),
        ("near_copy", "repeated"),
        ("foreign", "tokenizer"),
        ("weak", "tokenizer"),
        ("missing_usage", "tokenizer"),
        ("mode", "settings"),
        ("effort", "settings"),
        ("drift", "unstable"),
        ("template", "unstable"),
        ("mixed", "unstable"),
        ("mock", "unstable"),
        ("coded_query", "unstable"),
    ],
)
def test_unusable_evidence_cannot_produce_a_direction(condition, reason):
    q, refs = inputs()
    a, b = refs
    if condition == "single":
        refs.pop()
    elif condition == "ambiguous":
        refs.append(b.model_copy(update={"profile_id": "extra"}))
    elif condition == "unsigned":
        b.single_token = panel(1)
    elif condition == "duplicate_id":
        b.model_id = a.model_id.upper()
    elif condition == "mixed_release":
        next(iter(b.single_token.values()))._release_version = 1
    elif condition == "quick":
        q.depth = "quick"
    elif condition == "missing":
        q.single_token.popitem()
    elif condition == "error":
        row = next(iter(q.single_token.values()))
        row.error_count = 1
        row.counts[next(iter(row.counts))] -= 1
    elif condition == "reused":
        q.single_token = panel(9)
    elif condition == "near_copy":
        q.single_token = panel(9)
        key = next(iter(q.single_token))
        q.single_token[key] = panel(4)[key]
    elif condition == "foreign":
        q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] += 1
    elif condition == "weak":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif condition == "missing_usage":
        q.tokenizer.available = False
    elif condition == "mode":
        q.sampling_settings["api_mode"] = "responses"
    elif condition == "effort":
        b.sampling_settings["reasoning_effort"] = "low"
    elif condition == "template":
        q.protocol_dna.constant_template_suspect = True
    elif condition == "mixed":
        q.protocol_dna.mixed_backend_suspect = True
    elif condition == "mock":
        q.provider = "mock"
    elif condition == "coded_query":
        q = a
    actual = sibling_check(q, a, refs, unstable=condition == "drift")
    assert (actual["reason"] if actual else "absent") == reason
    assert not actual or not actual["available"]


def test_openai_controls_and_offline_splits():
    import random

    a, b = decode_release(LEGACY_BUNDLE.read_bytes()).profiles[:2]
    q = a.model_copy(update={"single_token": panel(7)})
    assert sibling_check(q, a, [a, b], unstable=False)["reason"] == "settings"
    assert evaluate(a, b, 2, 37) == {"excluded": "settings"}
    left, right = split(a, random.Random(61))
    for key, row in a.single_token.items():
        assert len(left[key]) == len(right[key]) == 5
        assert Counter(left[key] + right[key]) == row.counts


def test_one_question_cannot_choose_a_sibling(monkeypatch):
    from verityprobe import sibling

    q, a, b = panel(5), panel(9), panel(1)
    key = next(iter(q))
    q[key] = panel(2)[key]
    monkeypatch.setattr(
        sibling, "_direction", lambda query, base, prior, n: (0.001 if base is a else 1.0, 18)
    )
    assert paired_evidence(q, a, b)["reason"] == "unclear"


async def test_engine_primary_invariance_and_round_trip(tmp_path, monkeypatch):
    q, refs = inputs()
    subject = engine.VerityProbeEngine()
    calls = []
    ep = EndpointConfig(
        provider="anthropic",
        model=refs[0].model_id,
        base_url="https://relay.example",
        api_key="SENSITIVE_TOKEN",
    )

    async def probe(endpoint):
        assert endpoint == ep
        return {"ok": True}

    async def sample(endpoint, **kwargs):
        assert endpoint == ep and kwargs["depth"] == "standard"
        calls.append(1)
        return q, {
            "sampling_settings": q.sampling_settings,
            "total_calls": 203,
            "usable_answers": 180,
            "rejected_answers": 0,
            "error_count": 0,
            "empty_count": 0,
            "sample_errors": [],
        }

    monkeypatch.setattr(subject.client, "preflight", probe)
    monkeypatch.setattr(subject, "collect_fingerprint", sample)
    result = await subject.verify_against_registry(ep, candidate_profiles=refs)
    assert calls == [1] and result.probe_stats["total_calls"] == 203
    check = result.reference_info["sibling_check"]
    assert check["reason"] == "other"
    store = HistoryStore(history_file=tmp_path / "history.json")
    store.add_report(result)
    saved = store.get_report(result.report_id)
    assert saved.reference_info["sibling_check"] == check
    assert json.loads(report_to_json(saved))["reference_info"]["sibling_check"] == check
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=300, force_terminal=False))
    cli._render_report(saved)
    for text in (stream.getvalue(), report_to_markdown(saved)):
        assert "同族型号复核" in text and "0.0025" in text and "不能确认身份" in text
        assert "SENSITIVE_TOKEN" not in text
    monkeypatch.setattr(engine, "sibling_check", lambda *a, **kw: None)
    ordinary = await subject.verify_against_registry(ep, candidate_profiles=refs)
    assert sibling_evidence(ordinary) == ""
    assert "同族型号复核" not in report_to_markdown(ordinary)
    assert (
        ordinary.verdict,
        ordinary.composite_similarity,
        ordinary.layers,
        ordinary.red_flags,
        ordinary.identification,
    ) == (
        result.verdict,
        result.composite_similarity,
        result.layers,
        result.red_flags,
        result.identification,
    )


@pytest.mark.parametrize(
    "kind",
    [
        "supported",
        "family_hint",
        "wrong_leader",
        "weak",
        "unsigned",
        "partial",
        "missing_id",
        "already_identified",
        "both",
    ],
)
def test_relative_evidence_never_assigns_formal_identity(kind):
    from verityprobe.models import IdentificationDecision
    from verityprobe.sibling import identification_comparison
    from verityprobe.stats import rank_candidate_models

    query, refs = inputs()
    # Complete synthetic task panels to exercise the new relative path.
    for p in [query, *refs]:
        p.stylometry.checks = dict.fromkeys(p.stylometry.checks, "pass")
    _, ranks = rank_candidate_models(query, refs)
    top = ranks[0]
    assert top.profile_id == refs[1].profile_id
    top.composite_similarity = 0.96
    top.permutation_p = 0.8
    top.compatible = True
    ranks[1].compatible = False
    decision = IdentificationDecision(
        level="family", family="anthropic", reason="narrow_model_margin"
    )
    if kind == "family_hint":
        decision = IdentificationDecision(reason="incomparable_family", family_hint="anthropic")
    elif kind == "wrong_leader":
        top.profile_id, ranks[1].profile_id = ranks[1].profile_id, top.profile_id
    elif kind == "weak":
        top.permutation_p = 0.01
    elif kind == "unsigned":
        refs[0].single_token = panel(9)
    elif kind == "partial":
        refs[0].stylometry.checks = dict.fromkeys(refs[0].stylometry.checks, "truncated")
    elif kind == "missing_id":
        refs.pop()
    elif kind == "already_identified":
        decision.model_id = "already"
    elif kind == "both":
        query.single_token = panel(5)
    previous = decision.model_dump()
    check = identification_comparison(query, refs, ranks, decision)
    if kind in ("supported", "family_hint"):
        assert check and check["closer"] == top.model_id
        assert check == identification_comparison(query, refs[::-1], ranks, decision)
    else:
        assert check is None
    assert decision.model_dump() == previous
