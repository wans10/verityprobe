"""Exercise the signed V3 path with synthetic answers and disposable test keys."""

import io
import json
from copy import deepcopy

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from rich.console import Console
from test_pair_id import fixtures, offline

from verityprobe import cli, cross_provider, engine, library
from verityprobe.coded import answer_code
from verityprobe.history import HistoryStore
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.registry import _compute_profile_sha256
from verityprobe.report import report_to_json, report_to_markdown


def synthetic(source, tmp_path, monkeypatch):
    six, q, ep = fixtures(source)
    body = json.loads(cross_provider.V3.read_bytes())["payload"]
    for i, p in enumerate(body["profiles"]):
        if i == source:
            p["rows"] = {
                k: {w[1:]: n for w, n in row.counts.items()}
                for k, row in six[source].single_token.items()
            }
        else:
            p["rows"] = {k: {answer_code(k, f"synthetic{i}")[1:]: 10} for k in q.single_token}
    key = Ed25519PrivateKey.generate()
    raw = library.canonical({"payload": body, "signature": key.sign(library.canonical(body)).hex()})
    path = tmp_path / "synthetic.json"
    path.write_bytes(raw)
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    monkeypatch.setattr(cross_provider, "V3", path)
    return list(library.decode_release(raw).profiles), q, ep


@pytest.mark.parametrize(("source", "claim"), [(0, 2), (2, 0), (4, 2), (2, 4)])
async def test_cross_family_screen_keeps_abstentions_and_prior_decisions(
    source, claim, tmp_path, monkeypatch
):
    refs, q, ep = synthetic(source, tmp_path, monkeypatch)
    # Do not use a provider label, alias or an echoed model as positive evidence.
    q.protocol_dna.echoed_models = [refs[claim].model_id]
    q.family = refs[claim].family
    q.model_id = refs[claim].model_id
    client = offline(monkeypatch, q)

    async def check(group):
        return await client.verify_against_registry(
            ep, claimed_model=refs[claim].model_id, candidate_profiles=group
        )

    r = await check(refs)
    assert r.verdict == "FAKE_SPOOFED"
    info = r.reference_info
    assert info["sampling_mismatch"] and info["family_review"]["original_verdict"] == "INCONCLUSIVE"
    s = info["cross_provider"]
    assert s["original_verdict"] == "SUSPICIOUS_MODIFIED" and s["same_samples"]
    assert s["matched_family"] == refs[source].family and s["varying_prompts"] == 18
    assert s["choice_gap"] >= 0.06 and s["other_gap"] >= 0.06
    assert min(s["minimum_drop_gap"], s["minimum_varying_gap"]) > 0
    assert r.confidence == 0 and r.composite_similarity is None
    assert r.identification.level == "unknown" and r.identification.model_id is None
    assert r.probe_stats["total_calls"] == 203 and r.similarity_status == "sampling_mismatch"
    assert (await check(refs[::-1])).reference_info["cross_provider"] == s
    assert "Possible cross-provider substitution" in r.summary_en
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(r)
    saved = store.get_report(r.report_id)
    row = json.loads(report_to_json(saved))
    assert row["reference_info"]["cross_provider"] == s and row["composite_similarity"] is None
    sink = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=sink, width=280))
    cli._render_report(saved)
    for text in (report_to_markdown(saved), sink.getvalue()):
        assert "疑似跨厂商换模" in text and "不适用" in text and "pair-test-key" not in text
    monkeypatch.setattr(engine, "attach_cross_provider", lambda *args: None)
    prior = await check(refs)
    assert prior.verdict == "SUSPICIOUS_MODIFIED"
    assert (r.identification, r.layers, r.red_flags) == (
        prior.identification,
        prior.layers,
        prior.red_flags,
    )


@pytest.mark.parametrize(
    "kind",
    [
        "replay",
        "unstable",
        "missing",
        "tamper",
        "corrupt",
        "unreadable",
        "template",
        "mixed",
        "wrong_meter",
        "one_delta",
        "ten_only",
        "all_same",
        "one_group",
        "only_five",
        "settings",
        "partial",
        "tasks",
        "demo",
        "missing_baseline",
        "settings_only",
        "usage_only",
        "both",
    ],
)
async def test_cross_family_vetoes(kind, tmp_path, monkeypatch):
    refs, q, ep = synthetic(0, tmp_path, monkeypatch)
    claim = refs[2]
    if kind == "missing":
        refs.pop()
    elif kind == "tamper":
        refs[-1].display_name = "altered"
        refs[-1].content_sha256 = _compute_profile_sha256(refs[-1])
    elif kind == "corrupt":
        cross_provider.V3.write_bytes(b"bad")
    elif kind == "unreadable":
        monkeypatch.setattr(cross_provider, "V3", tmp_path / "missing")
    elif kind == "template":
        q.protocol_dna.constant_template_suspect = True
    elif kind == "mixed":
        q.protocol_dna.mixed_backend_suspect = True
    elif kind == "wrong_meter":
        q.tokenizer = deepcopy(refs[4].tokenizer)
    elif kind == "one_delta":
        q.tokenizer.deltas["digits_long"] += 1
    elif kind == "ten_only":
        for _ in range(2):
            q.tokenizer.deltas.popitem()
    elif kind in ("only_five", "one_group", "all_same"):
        keep = {
            "all_same": set(),
            "one_group": CHOICES,
            "only_five": set(sorted(CHOICES)[:3] + sorted(OTHER)[:2]),
        }[kind]
        for k, d in q.single_token.items():
            if k not in keep:
                d.counts = {next(iter(d.counts)): 10}
    elif kind == "replay":
        for row in q.single_token.values():
            a, b = row.counts
            row.counts = {a: 8, b: 2}
    elif kind == "settings":
        q.sampling_settings["reasoning_effort"] = "high"
    elif kind == "partial":
        row = next(iter(q.single_token.values()))
        row.counts[next(iter(row.counts))] -= 1
        row.error_count = 1
    elif kind == "tasks":
        q.stylometry.features.clear()
    elif kind == "missing_baseline":
        q.tokenizer.baseline_prompt_tokens = None
    elif kind == "demo":
        q.source = "demo"
    elif kind in ("settings_only", "usage_only", "both"):
        claim = refs[0]
        if kind != "usage_only":
            q.sampling_settings = refs[2].sampling_settings.copy()
        if kind != "settings_only":
            q.tokenizer = deepcopy(refs[2].tokenizer)
    r = await offline(monkeypatch, q, shift=kind == "unstable").verify_against_registry(
        ep, claimed_model=claim.model_id, candidate_profiles=refs
    )
    assert "cross_provider" not in r.reference_info
    if kind in ("both", "settings_only", "usage_only"):
        assert r.verdict != "FAKE_SPOOFED"
    if kind in (
        "tamper",
        "corrupt",
        "unreadable",
        "ten_only",
        "all_same",
        "one_group",
        "only_five",
        "missing_baseline",
    ):
        assert r.verdict == "SUSPICIOUS_MODIFIED"


def test_stability_requires_reselecting_nearest_rival_and_variable_support():
    keys = sorted(CHOICES)
    d0 = {k: 0.1 for k in keys}
    d1 = {k: 0.3 for k in keys}
    rows = [("x", d0), ("y", d1)]
    calc = cross_provider._group_margins
    assert calc(rows, "x", CHOICES, CHOICES)
    assert not calc(rows, "x", CHOICES, frozenset(keys[:1]))
    # One decisive question and a different runner-up after deletion.
    rows.append(("z", {**d0, keys[0]: 1.0}))
    assert not calc(rows, "x", CHOICES, CHOICES)
    # A strong overall gap, but a tie on the only variable prompts.
    rows[-1] = ("z", {**d1, keys[0]: 0.1, keys[1]: 0.1})
    assert not calc(rows, "x", CHOICES, frozenset(keys[:2]))
    assert calc(rows, "x", CHOICES, CHOICES)


def test_original_bundle_gates_stronger_decision():
    refs = list(library.decode_release(cross_provider.V3.read_bytes()).profiles)
    assert cross_provider._original_panel(refs)
    assert not cross_provider._original_panel(refs[:-1] + [refs[0]])
    assert not cross_provider._original_panel(
        list(library.decode_release(library.BUNDLED.read_bytes()).profiles)
    )
    refs[1].tokenizer.deltas["digits_long"] += 1
    assert not cross_provider._original_panel(refs)


@pytest.mark.parametrize("signal", ["routing", "history", "followup", "burst"])
async def test_unstable_route_cannot_be_escalated(signal, tmp_path, monkeypatch):
    refs, q, ep = synthetic(0, tmp_path, monkeypatch)
    compare = engine._compare_layers

    def unstable(*args, **kwargs):
        result = compare(*args, **kwargs)
        short = result[0]
        if signal == "burst":
            short["burst"] = {
                "available": True,
                "target": {"suspect": True},
                "reference": {"suspect": False},
            }
        elif signal == "history":
            short["routing"] = {"available": False, "history_pool": {"suspect": True}}
        elif signal == "followup":
            short["routing"] = {"available": False, "followup": {"available": False}}
        else:
            short["routing"] = {"available": False, "suspect": True}
        return result

    monkeypatch.setattr(engine, "_compare_layers", unstable)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[2].model_id, candidate_profiles=refs
    )
    assert r.verdict != "FAKE_SPOOFED"
    assert "cross_provider" not in r.reference_info


def test_personal_observations_and_reencoded_tampering(tmp_path, monkeypatch):
    refs, q, _ = synthetic(0, tmp_path, monkeypatch)
    from verityprobe.coded import align

    extra = q.model_copy(deep=True)
    extra.single_token["animal_en"].counts = {"synthetic1": 10}
    joined = [align(r, q, extra) for r in refs]
    assert not cross_provider._original_panel(joined, (q,))
    assert cross_provider._original_panel(joined, (q, extra))
    joined[0].single_token["animal_en"].counts = {"dog": 9, "cat": 1}
    assert not cross_provider._original_panel(joined, (q, extra))
