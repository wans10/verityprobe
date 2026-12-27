"""Exact tails, private-free synthetic release and independent registry controls."""

import json
import math
from collections import Counter
from itertools import combinations, product

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_pair_id import fixtures, offline
from test_sibling_direction import panel

from verityprobe import cross_provider, engine, library
from verityprobe import within_provider as wp
from verityprobe.coded import align, answer_code
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_json, report_to_markdown


@pytest.mark.parametrize("counts", [(20,), (9, 11), (1, 4, 6, 9), (1,) * 20])
def test_histogram_exhaustive(counts):
    labels = [i for i, n in enumerate(counts) for _ in range(n)]
    ways = Counter()
    for ten in combinations(labels, 10):
        selected = Counter(ten)
        l1 = sum(abs(2 * selected[i] - n) for i, n in enumerate(counts))
        ways[l1 // 2] += 1
    assert tuple(ways[i] for i in range(11)) == wp._histogram(counts)
    assert sum(ways.values()) == wp.TOTAL


def test_joint_ties_and_symmetry():
    rows = {"q": (4, wp._histogram((10, 10))), "r": (3, wp._histogram((9, 11)))}
    expected = sum(
        math.comb(10, i) ** 2 * math.comb(9, j) * math.comb(11, 10 - j)
        for i, j in product(range(11), range(10))
        if abs(2 * i - 10) + abs(2 * j - 9) >= 7
    )
    assert wp._tail(rows, frozenset(rows)) == expected / wp.TOTAL**2
    assert wp._tail({"x": (0, wp._histogram((20,)))}, frozenset({"x"})) == 1
    assert wp._tv_count({"a": 7, "b": 3}, {"b": 2, "c": 8}) == 8
    assert wp._shift(panel(7), panel(3), wp.STANDARD) == wp._shift(panel(3), panel(7), wp.STANDARD)


@pytest.mark.parametrize(
    "field,limit",
    [
        ("choice_p", 0.01),
        ("other_p", 0.01),
        ("overall_p", 0.001),
        ("varying_p", 0.01),
        ("worst_deletion_p", 0.05),
    ],
)
def test_exact_cutoffs(field, limit):
    stats = wp._shift(panel(8), panel(3), wp.STANDARD)
    stats[field] = limit
    assert wp._passes(stats)
    for v in [0, -1, None, False, True, math.inf, math.nan, math.nextafter(limit, 1)]:
        stats[field] = v
        assert not wp._passes(stats)


def signed(tmp_path, monkeypatch, n=8):
    _, q, ep = fixtures(n=n)
    body = json.loads(cross_provider.V3.read_bytes())["payload"]
    for i, freq in ((0, n), (1, n - 4), (6, n - 1), (7, n + 1)):
        body["profiles"][i]["rows"] = {
            k: {answer_code(k, w)[1:]: c for w, c in row.counts.items()}
            for k, row in panel(freq).items()
        }
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    raw = library.canonical({"payload": body, "signature": key.sign(library.canonical(body)).hex()})
    f = tmp_path / "sample.json"
    f.write_bytes(raw)
    monkeypatch.setattr(cross_provider, "V3", f)
    refs = list(library.decode_release(raw).profiles)
    return q, ep, refs


async def test_registry_and_history(tmp_path, monkeypatch):
    q, ep, refs = signed(tmp_path, monkeypatch)
    api = offline(monkeypatch, q)

    async def verify(candidates):
        return await api.verify_against_registry(
            ep, claimed_model=refs[1].model_id, candidate_profiles=candidates
        )

    r = await verify(refs)
    info = r.reference_info["within_provider"]
    assert r.verdict == "FAKE_SPOOFED" and info["triggered"] and info["same_samples"]
    assert r.probe_stats["total_calls"] == 203 and info["varying_prompts"] == 18
    assert (await verify(refs[::-1])).reference_info["within_provider"] == info
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(r)
    saved = store.get_report(r.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["within_provider"] == info
    assert (
        "疑似同厂商换模" in report_to_markdown(saved)
        and "within the declared provider" in saved.summary_en
    )
    assert "model_id" not in info and "pair-test-key" not in report_to_json(saved)
    monkeypatch.setattr(engine, "attach_within_provider", lambda *args: None)
    prior = await verify(refs)
    assert prior.verdict == info["original_verdict"] == "SUSPICIOUS_MODIFIED"
    for attr in (
        "identification",
        "composite_similarity",
        "confidence",
        "layers",
        "red_flags",
        "closest_models",
    ):
        assert getattr(r, attr) == getattr(prior, attr)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "tamper",
        "mixed",
        "duplicate",
        "unanimous",
        "replay",
        "partial",
        "other_settings",
        "count",
        "incomplete",
        "tasks",
        "version",
        "personal",
        "service",
        "partial_cache",
    ],
)
def test_invalid_evidence(tmp_path, monkeypatch, case):
    q, ep, refs = signed(tmp_path, monkeypatch)
    if case == "missing":
        refs.pop()
    elif case == "tamper":
        refs[-1].display_name = "changed"
    elif case == "mixed":
        q.protocol_dna.mixed_backend_suspect = True
    elif case == "duplicate":
        refs[-1] = refs[0]
    elif case == "unanimous":
        for d in q.single_token.values():
            d.counts = {next(iter(d.counts)): 10}
    elif case == "replay":
        q.single_token = panel(8)
    elif case == "partial":
        q.single_token.popitem()
    elif case == "other_settings":
        q.sampling_settings["reasoning_effort"] = "high"
    elif case == "count":
        q.tokenizer.deltas["digits_long"] += 1
    elif case == "incomplete":
        q.tokenizer.deltas.popitem()
    elif case == "tasks":
        q.stylometry.features.clear()
    elif case == "version":
        next(iter(refs[-1].single_token.values()))._release_version = 2
    elif case == "personal":
        refs[0].source = "user"
    elif case == "service":
        q.protocol_dna.constant_template_suspect = True
    elif case == "partial_cache":
        for key in sorted(wp.STANDARD)[5:]:
            d = q.single_token[key]
            d.counts = {next(iter(d.counts)): 10}
    rows = [align(p, q) for p in refs]
    assert wp._check(q, rows[1], rows) is None


def test_no_single_prompt_or_split_rival_support():
    query = panel(7)
    ref = panel(3)
    other = panel(6)
    assert wp._peer_support(query, ref, other, wp.STANDARD)
    for k in wp.OTHER:
        other[k] = ref[k]
    other[min(wp.OTHER)] = panel(7)[min(wp.OTHER)]
    assert not wp._peer_support(query, ref, other, wp.STANDARD)
    assert not wp._passes(wp._shift(query, other, wp.STANDARD))


async def test_routing_warning_vetoes_even_a_significant_group_test(tmp_path, monkeypatch):
    q, ep, refs = signed(tmp_path, monkeypatch, n=7)
    joined = [align(p, q) for p in refs]
    assert wp._check(q, joined[1], joined)["triggered"]
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert engine._defer_attribution(r.layers[0].details, r.verdict)
    assert r.verdict == "SUSPICIOUS_MODIFIED" and "within_provider" not in r.reference_info
