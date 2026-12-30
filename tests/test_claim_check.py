"""A nearby third family is a veto on direction but does not verify a claim."""

import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_cross_provider import synthetic
from test_pair_id import offline

from verityprobe import cross_provider, engine, library
from verityprobe.coded import answer_code
from verityprobe.history import HistoryStore
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.report import report_to_json, report_to_markdown


def close_panel(tmp_path, monkeypatch, *, near_claim=False):
    _, q, ep = synthetic(0, tmp_path, monkeypatch)
    payload = json.loads(cross_provider.V3.read_bytes())["payload"]
    index = 3 if near_claim else 4
    for k, d in q.single_token.items():
        x, y = d.counts
        payload["profiles"][index]["rows"][k] = {answer_code(k, x)[1:]: 6, answer_code(k, y)[1:]: 4}
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    raw = library.canonical(
        {"payload": payload, "signature": key.sign(library.canonical(payload)).hex()}
    )
    cross_provider.V3.write_bytes(raw)
    refs = list(library.decode_release(raw).profiles)
    q.protocol_dna.echoed_models = [refs[2].model_id]
    q.model_id = refs[2].model_id
    return refs, q, ep


async def test_claim_is_distinct_from_attribution(tmp_path, monkeypatch):
    refs, q, ep = close_panel(tmp_path, monkeypatch)
    client = offline(monkeypatch, q)

    async def check(group):
        return await client.verify_against_registry(
            ep, claimed_model=refs[2].model_id, candidate_profiles=group
        )

    report = await check(refs)
    assert report.verdict == "FAKE_SPOOFED"
    assert not {"family_review", "cross_provider"} & report.reference_info.keys()
    info = report.reference_info["claim_check"]
    assert info["reason"] == "claim_conflict" and info["original_verdict"] == "INCONCLUSIVE"
    assert info["same_samples"] and report.probe_stats["total_calls"] == 203
    assert all(
        info[n] >= 0.06 for n in ("choice_js_gap", "other_js_gap", "choice_tv_gap", "other_tv_gap")
    )
    assert 0 < info["minimum_js_lead"] < 0.06 and info["minimum_tv_lead"] > 0
    assert info == (await check(refs[::-1])).reference_info["claim_check"]
    assert report.identification.model_id is None and report.identification.level == "unknown"
    assert report.similarity_status == "sampling_mismatch" and report.composite_similarity is None
    assert report.confidence == 0 and "cannot identify" in report.summary_en
    store = HistoryStore(tmp_path / "saved.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["claim_check"] == info
    assert "不适用" in report_to_markdown(saved) and "两种距离" in report_to_markdown(saved)
    monkeypatch.setattr(engine, "attach_cross_provider", lambda *args: None)
    old = await check(refs)
    assert old.verdict == info["original_verdict"]
    assert (old.layers, old.identification, old.red_flags) == (
        report.layers,
        report.identification,
        report.red_flags,
    )


@pytest.mark.parametrize(
    "case",
    [
        "near_claim",
        "partial_tasks",
        "settings",
        "count",
        "few",
        "fixed",
        "unstable",
        "routing",
        "tamper",
        "replay",
        "partial",
        "echo",
        "mismatch",
        "bad_p",
        "wrong_counts",
        "personal",
    ],
)
async def test_incomplete_or_conflicting_claim_stays_unresolved(case, tmp_path, monkeypatch):
    refs, q, ep = close_panel(tmp_path, monkeypatch, near_claim=case == "near_claim")
    expected = None
    if case == "partial_tasks":
        q.stylometry.features.clear()
        expected = "tasks"
    elif case == "settings":
        q.sampling_settings["reasoning_effort"] = "high"
        expected = "settings"
    elif case == "count":
        q.tokenizer.deltas.popitem()
        expected = "counts"
    elif case in ("fixed", "few"):
        for k in sorted(q.single_token)[0 if case == "fixed" else 5 :]:
            r = q.single_token[k]
            r.counts = {next(iter(r.counts)): 10}
    elif case == "tamper":
        refs[-1].display_name = "changed"
    elif case == "replay":
        for row in q.single_token.values():
            a, b = row.counts
            row.counts = {a: 8, b: 2}
    elif case == "partial":
        row = next(iter(q.single_token.values()))
        row.counts[next(iter(row.counts))] -= 1
        row.error_count += 1
    elif case == "echo":
        q.protocol_dna.mixed_backend_suspect = True
    elif case == "mismatch":
        q.sampling_settings["supports_temperature"] = True
    elif case == "wrong_counts":
        q.tokenizer = refs[4].tokenizer
    elif case == "personal":
        refs[0].source = "user"
    elif case in ("routing", "bad_p"):
        original = engine._compare_layers

        def alter(*args, **kwargs):
            r = original(*args, **kwargs)
            if case == "routing":
                r[0]["routing"] = {"available": False, "suspect": True}
            else:
                r[0]["permutation_p"] = 0.0021
            return r

        monkeypatch.setattr(engine, "_compare_layers", alter)
    report = await offline(monkeypatch, q, shift=case == "unstable").verify_against_registry(
        ep, claimed_model=refs[2].model_id, candidate_profiles=refs
    )
    assert report.verdict in ("SUSPICIOUS_MODIFIED", "INCONCLUSIVE")
    info = report.reference_info.get("claim_check", {})
    assert info.get("reason") != "claim_conflict"
    if expected:
        assert info["reason"] == expected and info["original_verdict"] == report.verdict


@pytest.mark.parametrize(
    "kind",
    ["tie", "tiny", "one_prompt", "split", "fixed", "duplicate", "near_claim", "single_variable"],
)
def test_directional_guards(kind):
    keys = CHOICES | OTHER
    rows = [
        (f, dict.fromkeys(keys, x))
        for f, x in [("a", 0.1), ("b", 0.5), ("c", 0.12)]
        for _ in range(4)
    ]
    fn = cross_provider._claim_margins
    assert fn(rows, "a", "b", keys)
    varying = keys
    if kind == "one_prompt":
        rows[-1][1].update(dict.fromkeys(keys, 0.1))
        rows[-1][1][min(CHOICES)] = 0.5
    elif kind == "split":
        rows[-1][1].update(dict.fromkeys(CHOICES, 0.08))
    elif kind == "duplicate":
        rows.pop()
    elif kind == "near_claim":
        rows[4][1].update(dict.fromkeys(keys, 0.159))
    elif kind == "single_variable":
        varying = OTHER | {min(CHOICES)}
    elif kind == "fixed":
        subset = sorted(CHOICES)[:3]
        varying = OTHER | set(subset)
        rows[-1][1].update(dict.fromkeys(subset, 0.09))
    else:
        rows[-1][1].update(dict.fromkeys(keys, 0.1 if kind == "tie" else 0.1 + 1e-15))
    assert fn(rows, "a", "b", varying) is None
