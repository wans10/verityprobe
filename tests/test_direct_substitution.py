"""Fixed-claim screening, synthetic registry and complete-substitution controls."""

import json
import math
from itertools import combinations, permutations
from random import Random

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_pair_id import fixtures, offline
from test_sibling_direction import panel

from benchmarks.direct_substitution import simulate
from verityprobe import cross_provider, engine, library
from verityprobe import direct_substitution as ds
from verityprobe.coded import align, answer_code
from verityprobe.direct_substitution import _evidence
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_json, report_to_markdown


def case(tmp_path, monkeypatch, query_n=8, lead_n=5, claim_n=2, other_n=3):
    _, q, ep = fixtures(n=query_n)
    body = json.loads(cross_provider.V3.read_bytes())["payload"]
    for i, n in ((0, lead_n), (1, claim_n), (6, other_n), (7, 1)):
        body["profiles"][i]["rows"] = {
            k: {answer_code(k, w)[1:]: c for w, c in row.counts.items()}
            for k, row in panel(n).items()
        }
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    data = library.canonical(
        {"payload": body, "signature": key.sign(library.canonical(body)).hex()}
    )
    f = tmp_path / "case.json"
    f.write_bytes(data)
    monkeypatch.setattr(cross_provider, "V3", f)
    refs = list(library.decode_release(data).profiles)
    return q, ep, refs


def metrics(d, p):
    return {"distance": d, **dict.fromkeys(ds.TESTS, p)}


def score(claim=None, peers=None, choices=5, other=4):
    if claim is None:
        claim = metrics(0.4, 0.0001)
    if peers is None:
        peers = [metrics(0.07, 0.3), metrics(0.25, 0.002), metrics(0.35, 0.001)]
    return ds.assess(claim, peers, varying_choices=choices, varying_other=other)


def test_fixed_declaration_and_anonymous_peer_order():
    a, b, c = metrics(0.07, 0.3), metrics(0.25, 0.002), metrics(0.35, 0.001)
    for order in permutations((a, b, c)):
        result = score(peers=list(order))
        assert result["triggered"] and order[result["lead_index"]] == a
        assert result["claim_gap_bound"] > 0.06 and result["runner_gap_bound"] > 0
    assert score(peers=[a, a, b]) is None
    assert score(peers=[a, c]) is None
    assert score(peers=[a, b, b, c]) is None
    assert score(peers=[b, c, metrics(0.27, 0.4)]) is None
    assert score(claim=metrics(0.07, 0.0001)) is None
    assert score(peers=[metrics(0.07, 0.001), b, c])["lead_index"] is None
    assert score(claim=metrics(0.18, 0.0001))["triggered"] is False
    assert score(claim=metrics(0.18, 0.0001))["lead_index"] == 0
    assert score(peers=[a, metrics(0.08, 0.003), b])["triggered"] is False
    assert score(peers=[a, metrics(0.08, 0.5), b]) is None


@pytest.mark.parametrize("field", [*ds.TESTS, "distance"])
@pytest.mark.parametrize("bad", [True, False, 0, 1.001, -0.1, None, math.nan, math.inf, ".05"])
def test_damaged_input_never_accuses(field, bad):
    assert score(claim={**metrics(0.4, 0.0001), field: bad}) is None
    peers = [metrics(0.07, 0.1), metrics(0.35, 0.001), {**metrics(0.55, 0.0001), field: bad}]
    assert score(peers=peers) is None


@pytest.mark.parametrize("a,b", [(True, 5), (4, 10), (1, 7), (5, 1), (3, 2)])
def test_variation_minimum(a, b):
    assert score(choices=a, other=b) is None


@pytest.mark.parametrize("field", ds.TESTS)
def test_tail_boundary(field):
    limit = 0.01 if field == "worst_deletion_p" else 0.001
    data = metrics(0.4, 0.0001)
    data[field] = limit
    assert score(claim=data)["triggered"]
    data[field] = math.nextafter(limit, 1)
    check = score(claim=data)
    assert not check or not check["triggered"]


def test_gap_bounds_hold_for_all_omissions():
    rng = Random(301)
    for _ in range(50):
        gaps = [rng.uniform(-1, 1) for _ in range(18)]
        for removed in (1, 2):
            bound = ds._lower_gap(math.fsum(gaps) / 18, removed)
            for subset in combinations(gaps, 18 - removed):
                assert math.fsum(subset) / (18 - removed) >= bound - 1e-12


async def test_complete_registry_and_no_additional_requests(tmp_path, monkeypatch):
    q, ep, refs = case(tmp_path, monkeypatch)
    api = offline(monkeypatch, q)
    calls = []
    collector = api.collect_fingerprint

    async def collect(*args, **kwargs):
        calls.append(kwargs["depth"])
        return await collector(*args, **kwargs)

    monkeypatch.setattr(api, "collect_fingerprint", collect)

    async def verify(items):
        return await api.verify_against_registry(
            ep, claimed_model=refs[1].model_id, candidate_profiles=items
        )

    r = await verify(refs)
    assert calls == ["standard"] and r.probe_stats["total_calls"] == 203
    s = r.reference_info["direct_substitution"]
    assert s["triggered"] and r.verdict == "FAKE_SPOOFED"
    assert s["original_verdict"] == "SUSPICIOUS_MODIFIED"
    assert s["tokenizer_items"] == 12 and s["hard_counts"] == 4
    assert s["retest_reference"] is None
    assert "疑似同厂商直接替换" in report_to_markdown(r)
    assert "direct substitution" in r.summary_en
    assert "稳定性提示" in r.summary_zh
    assert (await verify(refs[::-1])).reference_info["direct_substitution"] == s
    assert "direct_substitution" not in (await verify(refs[:-1])).reference_info
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(r)
    saved = report_to_json(history.get_report(r.report_id))
    assert json.loads(saved)["reference_info"]["direct_substitution"] == s
    assert ep.api_key not in saved
    monkeypatch.setattr(engine, "attach_direct_substitution", lambda *args: None)
    before = await verify(refs)
    assert before.verdict == "SUSPICIOUS_MODIFIED"
    for k in ("layers", "red_flags", "identification", "confidence", "composite_similarity"):
        assert getattr(before, k) == getattr(r, k)


@pytest.mark.parametrize(
    "problem",
    [
        "invalid",
        "counts",
        "hard",
        "changed",
        "altered",
        "missing",
        "source",
        "template",
        "config",
        "behavior",
        "copy",
    ],
)
def test_incomparable_inputs_are_rejected(tmp_path, monkeypatch, problem):
    q, _, refs = case(tmp_path, monkeypatch)
    refs = [align(p, q) for p in refs]
    assert _evidence(q, refs[1], refs)["triggered"]
    if problem == "invalid":
        q.single_token.popitem()
    if problem == "counts":
        for _ in range(2):
            q.tokenizer.deltas.popitem()
    if problem == "hard":
        q.hard_probes.results.popitem()
    if problem == "changed":
        q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] += 1
    if problem == "altered":
        refs[-1].model_id = "unrelated"
    if problem == "missing":
        refs.pop()
    if problem == "source":
        q.source = "demo"
    if problem == "template":
        q.protocol_dna.constant_template_suspect = True
    if problem == "config":
        q.sampling_settings.clear()
    if problem == "behavior":
        q.stylometry.features.clear()
    if problem == "copy":
        q.single_token = panel(5)
    assert _evidence(q, refs[1], refs) is None


def test_simulation_is_blind_and_repeatable(monkeypatch):
    import socket

    def stop(*args, **kwargs):
        pytest.fail("Unexpected live traffic")

    monkeypatch.setattr(socket.socket, "connect", stop)
    monkeypatch.setattr(socket, "getaddrinfo", stop)
    r = simulate(1, 45459)
    assert r == simulate(1, 45459)
    assert r["synthetic"] and r["requests"] == 0 and r["screen_only"]
    for name, counts in r["counts"].items():
        assert counts["cases"] == (12 if name.endswith("_same") else 36)
        assert counts.get("wrong_leads", 0) <= counts.get("leads", 0) <= counts["cases"]
    for bad in [True, 0, 1.1, -1]:
        with pytest.raises(ValueError):
            simulate(bad, 42)


async def test_explanation_and_ui_reject_malformed_evidence(tmp_path, monkeypatch):
    import io
    import shutil
    import subprocess
    from pathlib import Path

    from rich.console import Console

    from verityprobe import cli
    from verityprobe.report import substitution_evidence

    q, ep, refs = case(tmp_path, monkeypatch)
    report = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert "直接替换复核" in report_to_markdown(report)
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=240))
    cli._render_report(report)
    assert "直接替换复核" in stream.getvalue() and "180" in stream.getvalue()
    assert "180" in substitution_evidence(report, english=True)
    for k, v in [
        ("hard_counts", 3),
        ("claim_gap_bound", 0.0599),
        ("same_samples", False),
        ("overall_p", math.nan),
        ("choice_p", 0.002),
        ("other_p", 0.0011),
        ("runner_gap_bound", 0),
        ("worst_deletion_p", 0.011),
        ("triggered", False),
        ("tokenizer_items", 10),
    ]:
        bad = report.model_copy(deep=True)
        bad.reference_info["direct_substitution"][k] = v
        assert not substitution_evidence(bad)
    if not shutil.which("node"):
        pytest.skip("Node required for UI checks")
    code = """
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const data=JSON.parse(fs.readFileSync(0,"utf8")),box={document:{addEventListener(){}}};
vm.createContext(box);
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),box);
const show=box.substitutionPanel;
assert.match(show(data),/180/);
assert.match(show(data,true),/疑似同厂商直接替换/);
vm.runInContext('state.lang="en"',box);
assert.match(show(data),/Possible same-provider/);
assert.equal(show({...data,verdict:"SUSPICIOUS_MODIFIED"}),"");
assert.equal(show({}),"");
const s=data.reference_info.direct_substitution;
s.runner_gap_bound=NaN;
assert.equal(show(data),"");
s.runner_gap_bound="<no-inject>";
assert.equal(show(data,true),"");
"""
    web = Path(cli.__file__).parent / "web/static/app.js"
    subprocess.run(
        ["node", "-e", code, str(web)], input=report_to_json(report), text=True, check=True
    )
