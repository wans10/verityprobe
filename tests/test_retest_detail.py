"""Exercise missing count evidence and repeated captures without a network."""

import json
from itertools import combinations

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_pair_id import fixtures, offline
from test_sibling_direction import panel
from test_within_provider import signed

from benchmarks.repeated_scans import repeatability
from verityprobe import cross_provider, engine, library
from verityprobe import within_provider as wp
from verityprobe.coded import align, answer_code
from verityprobe.history import HistoryStore
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.report import report_to_json, report_to_markdown


def sample(tmp_path, monkeypatch):
    q, ep, refs = signed(tmp_path, monkeypatch)
    q.single_token = panel(9)
    for k in list(q.single_token)[:4]:
        q.single_token[k] = panel(8)[k]
    q.tokenizer.deltas.popitem()
    return q, ep, [align(p, q) for p in refs]


def test_missing_not_imputed_and_header_offsets_cancel(tmp_path, monkeypatch):
    q, ep, refs = sample(tmp_path, monkeypatch)
    before = q.model_dump()
    assert wp._check(q, refs[1], refs) is None
    info = wp._broad_check(q, refs[1], refs)
    assert info["tokenizer_items"] == 11 and info["hard_counts"] == 4
    assert q.model_dump() == before
    q.tokenizer.baseline_prompt_tokens += 10
    for x in q.hard_probes.results.values():
        x.prompt_tokens += 10
    assert wp._broad_check(q, refs[1], refs[::-1]) == info
    assert len(q.tokenizer.deltas) == 11


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "wrong",
        "unknown",
        "float",
        "bool",
        "baseline",
        "duplicate",
        "mismatch",
        "empty",
        "excluded",
        "changed",
        "tampered",
        "settings",
        "fixed",
        "replay",
        "tasks",
        "unstable",
        "malformed",
    ],
)
def test_no_substitution_for_damaged_evidence(tmp_path, monkeypatch, case):
    q, ep, refs = sample(tmp_path, monkeypatch)
    hard = q.hard_probes
    a, b, *_ = hard.results.values()
    if case == "missing":
        q.tokenizer.deltas.popitem()
    if case == "wrong":
        q.tokenizer.deltas["digits_long"] += 1
    if case == "unknown":
        q.tokenizer.deltas["unused"] = 10
    if case == "float":
        a.prompt_tokens = float(a.prompt_tokens)
    if case == "bool":
        a.prompt_tokens = True
    if case == "baseline":
        q.tokenizer.baseline_prompt_tokens = 0
    if case == "duplicate":
        a.prompt_tokens = b.prompt_tokens
    if case == "mismatch":
        a.prompt_tokens += 1
    if case == "empty":
        a.prompt_tokens = None
    if case == "excluded":
        hard.excluded[a.probe_id] = "truncated"
    if case == "changed":
        a.probe_id = b.probe_id
    if case == "tampered":
        refs[2].model_id = "altered"
    if case == "settings":
        q.sampling_settings["reasoning_effort"] = "high"
    if case == "fixed":
        for key in wp.CHOICES:
            row = q.single_token[key]
            row.counts = {next(iter(row.counts)): 10}
    if case == "replay":
        q.single_token = panel(8)
    if case == "tasks":
        q.stylometry.features.clear()
    if case == "unstable":
        q.protocol_dna.mixed_backend_suspect = True
    if case == "malformed":
        q.single_token.popitem()
    assert wp._broad_check(q, refs[1], refs) is None


def test_maximum_checks_all_72_omissions():
    a, b = panel(8), panel(4)
    a[min(wp.CHOICES)] = panel(4)[min(wp.CHOICES)]
    a[min(wp.OTHER)] = panel(6)[min(wp.OTHER)]
    trials = []
    for keys in (wp.CHOICES, wp.OTHER):
        for kept in combinations(sorted(keys), 7):
            trials.append(wp._tail(wp._records(a, b), frozenset(kept)))
    assert len(trials) == 72 and max(trials) == wp._two_deletions(a, b)


async def test_long_tasks_and_routing_explained(tmp_path, monkeypatch):
    q, ep, refs = signed(tmp_path, monkeypatch, n=7)
    q.stylometry.features.clear()
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert r.verdict == "SUSPICIOUS_MODIFIED" and r.probe_stats["total_calls"] == 203
    assert json.loads(report_to_json(r))["reference_info"]["retest_detail"]["reasons"] == [
        "tasks",
        "routing",
    ]
    assert "长题证据不足" in report_to_markdown(r)
    assert "stability" in r.summary_en and not r.reference_info.get("broad_shift")


def test_two_scan_check_symmetric_no_self_comparison(tmp_path, monkeypatch):
    a, ep, refs = signed(tmp_path, monkeypatch)
    b = a.model_copy(deep=True, update={"single_token": panel(9)})
    r = repeatability(a, b, refs[1], stable=True)
    assert r["status"] == "consistent_shift" and r == repeatability(b, a, refs[1], stable=True)
    assert repeatability(a, a.model_copy(deep=True), refs[1], stable=True)["status"] == "repeated"
    assert repeatability(a, b, refs[1], stable=False)["status"] == "ineligible"
    assert repeatability(a, b, refs[0], stable=True)["status"] != "consistent_shift"
    b.tokenizer.deltas.popitem()
    assert repeatability(a, b, refs[1], stable=True)["status"] == "ineligible"


def strong_sample(tmp_path, monkeypatch):
    _, q, ep = fixtures(n=9)
    body = json.loads(cross_provider.V3.read_bytes())["payload"]
    constant = set(sorted(CHOICES)[:4] + sorted(OTHER)[:4])
    q.single_token = panel(9)
    for k in constant:
        row = q.single_token[k]
        row.counts = {next(iter(row.counts)): 10}
    for i, n in ((0, 7), (1, 4), (6, 6), (7, 3)):
        body["profiles"][i]["rows"] = {
            k: {
                answer_code(k, w)[1:]: c
                for w, c in (panel(1)[k] if k in constant and i == 1 else row).counts.items()
            }
            for k, row in panel(n).items()
        }
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    raw = library.canonical({"payload": body, "signature": key.sign(library.canonical(body)).hex()})
    f = tmp_path / "case.json"
    f.write_bytes(raw)
    monkeypatch.setattr(cross_provider, "V3", f)
    q.tokenizer.deltas.popitem()
    return q, ep, list(library.decode_release(raw).profiles)


async def test_complete_path_uses_actual_measurements_and_keeps_identity(tmp_path, monkeypatch):
    q, ep, refs = strong_sample(tmp_path, monkeypatch)
    api = offline(monkeypatch, q)

    async def check(candidates):
        return await api.verify_against_registry(
            ep, claimed_model=refs[1].model_id, candidate_profiles=candidates
        )

    r = await check(refs)
    info = r.reference_info["broad_shift"]
    assert (
        r.verdict == "FAKE_SPOOFED" and info["tokenizer_items"] == 11 and info["hard_counts"] == 4
    )
    assert (
        r.probe_stats["total_calls"] == 203
        and "11/12" in r.summary_en
        and "11/12" in report_to_markdown(r)
    )
    assert (await check(refs[::-1])).reference_info["broad_shift"] == info
    h = HistoryStore(tmp_path / "history.json")
    h.add_report(r)
    assert (
        json.loads(report_to_json(h.get_report(r.report_id)))["reference_info"]["broad_shift"]
        == info
    )
    monkeypatch.setattr(engine, "attach_retest_detail", lambda *a, **kw: None)
    prev = await check(refs)
    assert prev.verdict == info["original_verdict"] == "SUSPICIOUS_MODIFIED"
    for name in ("identification", "confidence", "layers", "red_flags", "composite_similarity"):
        assert getattr(r, name) == getattr(prev, name)


@pytest.mark.parametrize(
    "case", ["hard", "routing", "two_missing", "signal", "nonfinite", "six", "weak", "count_change"]
)
async def test_new_screen_vetoes(tmp_path, monkeypatch, case):
    q, ep, refs = strong_sample(tmp_path, monkeypatch)
    if case == "hard":
        next(iter(q.hard_probes.results.values())).prompt_tokens += 1
    if case == "count_change":
        q.tokenizer.deltas["digits_long"] += 1
    if case == "two_missing":
        q.tokenizer.deltas.popitem()
    if case in ("signal", "nonfinite"):
        monkeypatch.setattr(
            wp, "_two_deletions", lambda *a: 0.01001 if case == "signal" else float("nan")
        )
    if case in ("six", "weak"):
        original = engine.attach_prompt_shift

        def alter(r, *args):
            original(r, *args)
            if case == "six":
                r.reference_info["prompt_shift"]["six_bound"] = 0.0101
            else:
                r.reference_info["task_routing"] = {"status": "review"}

        monkeypatch.setattr(engine, "attach_prompt_shift", alter)
    r = await offline(monkeypatch, q, shift=case == "routing").verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert "broad_shift" not in r.reference_info
    assert r.verdict == "SUSPICIOUS_MODIFIED"


@pytest.mark.parametrize("veto, reason", [("peer", "peer_direction"), ("deletion", "sensitive")])
async def test_missing_count_is_not_the_only_reason(tmp_path, monkeypatch, veto, reason):
    q, ep, refs = strong_sample(tmp_path, monkeypatch)
    if veto == "peer":
        monkeypatch.setattr(wp, "_broad_preference", lambda *a: False)
    else:
        monkeypatch.setattr(wp, "_two_deletions", lambda *a: 0.011)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert r.verdict == "SUSPICIOUS_MODIFIED" and "broad_shift" not in r.reference_info
    assert r.reference_info["retest_detail"]["reasons"] == [reason, "counts"]
    assert ("稳定优势" if veto == "peer" else "去掉两题") in r.summary_zh
    assert "11/12" in r.summary_en
