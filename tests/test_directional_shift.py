"""Regression tests using in-memory synthetic responses and reference profiles."""

import io
import json
import math
from copy import deepcopy

import pytest
from rich.console import Console
from test_pair_id import fixtures, offline
from test_sibling_direction import panel

from verityprobe import cli, engine
from verityprobe import directional_shift as ds
from verityprobe.coded import align, answer_code
from verityprobe.history import HistoryStore
from verityprobe.registry import _compute_profile_sha256
from verityprobe.report import report_to_json, report_to_markdown


def local_profile(ref, n, label):
    p = ref.model_copy(
        deep=True,
        update={
            "profile_id": "local_" + label,
            "model_id": label,
            "display_name": label,
            "source": "user",
            "single_token": panel(n),
        },
    )
    p.content_sha256 = _compute_profile_sha256(p)
    return p


def setup(index=0, local=False):
    refs, q, ep = fixtures(index, n=7)
    near = refs[index]
    far = next(x for x in refs if x.family == near.family and x is not near)
    if local:
        near = local_profile(near, 7, "near")
        far = local_profile(far, 3, "far")
        refs = [near, far]
    else:
        for p, n in ((near, 7), (far, 3)):
            for pid, d in panel(n).items():
                p.single_token[pid].counts = {answer_code(pid, w): v for w, v in d.counts.items()}
    return refs, q, ep, near, far


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("local", [False, True])
async def test_weak_individual_shifts_agree_across_groups(index, local, monkeypatch, tmp_path):
    refs, q, ep, near, far = setup(index, local)
    q.model_id = far.model_id
    q.protocol_dna.echoed_models = [far.model_id]
    app = offline(monkeypatch, q)
    collect = app.collect_fingerprint
    calls = []

    async def capture(*a, **kw):
        calls.append(kw["depth"])
        return await collect(*a, **kw)

    app.collect_fingerprint = capture

    async def run(rows):
        return await app.verify_against_registry(
            ep, claimed_model=far.model_id, candidate_profiles=rows
        )

    report = await run(refs)
    assert calls == ["standard"] and report.probe_stats["total_calls"] == 203
    assert report.verdict == "FAKE_SPOOFED"
    assert report.reference_info["prompt_shift"]["triggered"] is False
    check = report.reference_info["directional_shift"]
    assert check["original_verdict"] == "SUSPICIOUS_MODIFIED"
    assert check["reference"] == ("local" if local else "signed")
    assert check["rivals"] == 1 and check["varying_prompts"] == 18 and check["same_samples"]
    assert check["choice_p"] <= 0.05 and check["other_p"] <= 0.05 and check["toward_p"] <= 0.001
    assert (
        check["reverse_p"] >= 0.05 and check["varying_p"] <= 0.05 and check["alternative_p"] >= 0.05
    )
    assert "model_id" not in check and near.model_id not in json.dumps(check)
    assert (await run(refs[::-1])).reference_info["directional_shift"] == check
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["directional_shift"] == check
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, width=290))
    cli._render_report(saved)
    for text in [report_to_markdown(saved), buf.getvalue()]:
        assert "同一份同厂商参考" in text and "pair-test-key" not in text
    monkeypatch.setattr(engine, "attach_directional_shift", lambda *a, **kw: None)
    prior = await run(refs)
    assert prior.verdict == "SUSPICIOUS_MODIFIED"
    assert (
        report.identification,
        report.confidence,
        report.composite_similarity,
        report.layers,
        report.red_flags,
    ) == (
        prior.identification,
        prior.confidence,
        prior.composite_similarity,
        prior.layers,
        prior.red_flags,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "mixed",
        "wrong_checksum",
        "duplicate",
        "family",
        "conflict",
        "wrong_provider",
        "different_limit",
        "unstable_query",
        "unstable_peer",
        "template",
        "few_counts",
        "bad_token",
        "mismatch",
        "repeated",
        "empty",
        "unanimous",
        "near_copy",
        "tasks",
        "ambiguous",
        "clone",
        "incomplete",
        "single_group",
    ],
)
def test_bad_or_ambiguous_reference_evidence(bad):
    refs, q, ep, near, far = setup(local=True)
    if bad == "missing":
        refs.remove(near)
    elif bad == "extra":
        refs.extend(local_profile(near, 5, "extra" + str(n)) for n in range(3))
    elif bad == "mixed":
        refs.append(setup()[-1])
    elif bad == "wrong_checksum":
        near.content_sha256 = ""
    elif bad == "duplicate":
        refs.append(deepcopy(near))
    elif bad == "family":
        far.family = "unknown"
    elif bad == "conflict":
        refs.append(near.model_copy(update={"family": "google", "model_id": " NEAR "}))
    elif bad == "wrong_provider":
        near.provider = "gemini"
    elif bad == "different_limit":
        q.sampling_settings["min_tokens_single"] = 512
    elif bad == "unstable_query":
        q.protocol_dna.mixed_backend_suspect = True
    elif bad == "unstable_peer":
        near.protocol_dna.mixed_backend_suspect = True
    elif bad == "template":
        q.protocol_dna.constant_template_suspect = True
    elif bad == "few_counts":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif bad == "bad_token":
        q.tokenizer.deltas["digits_long"] = False
    elif bad == "mismatch":
        q.tokenizer.deltas["digits_long"] += 1
    elif bad == "repeated":
        q.single_token = deepcopy(near.single_token)
    elif bad == "empty":
        q.single_token.clear()
    elif bad == "unanimous":
        for row in q.single_token.values():
            row.counts = {next(iter(row.counts)): 10}
    elif bad == "near_copy":
        q.single_token = deepcopy(near.single_token)
        q.single_token["planet_en"] = panel(6)["planet_en"]
    elif bad == "tasks":
        q.stylometry.features.clear()
    elif bad == "ambiguous":
        refs.append(local_profile(near, 7, "other_alias"))
    elif bad == "clone":
        near.single_token = deepcopy(far.single_token)
    elif bad == "incomplete":
        next(iter(q.single_token.values())).error_count = 1
    elif bad == "single_group":
        for pid in ds.OTHER:
            q.single_token[pid] = deepcopy(far.single_token[pid])
    assert ds.directional_shift(q, far, refs, compare=engine._compare_layers) is None


@pytest.mark.parametrize("k", [1, 2, 3])
def test_multiplicity_limits_and_boundary(k, monkeypatch):
    refs, q, ep, near, far = setup()
    args = q.single_token, align(far, q).single_token, align(near, q).single_token, k
    trial = {
        "available": True,
        "reason": "other",
        "toward_other_p": 0.001 / k,
        "toward_claim_p": 0.05,
    }
    monkeypatch.setattr(ds, "paired_evidence", lambda *a: trial)
    monkeypatch.setattr(ds, "stable_direction", lambda *a: True)
    monkeypatch.setattr(ds, "_direction", lambda *a: (0.05 / k, 9))
    assert ds._support(*args)
    for key, limit in (
        ("toward_other_p", math.nextafter(0.001 / k, 1)),
        ("toward_claim_p", 0.0499),
    ):
        prev = trial[key]
        for bad in (limit, False, 0, None, -1, math.nan, math.inf, 1.00001):
            trial[key] = bad
            assert ds._support(*args) is None
        trial[key] = prev
    for i in range(3):
        checks = iter((0.05 / k if j != i else math.nextafter(0.05 / k, 1)) for j in range(3))
        monkeypatch.setattr(ds, "_direction", lambda *a, checks=checks: (next(checks), 9))
        assert ds._support(*args) is None


@pytest.mark.parametrize("kind", ["alt_p", "alt_count", "alt_data", "drop", "separation", "long"])
def test_secondary_veto(kind, monkeypatch):
    refs, q, ep, near, far = setup()

    def compare(*a, **kw):
        result = engine._compare_layers(*a, **kw)
        if kind == "alt_p":
            result[0]["permutation_p"] = 0.04999
        if kind == "alt_count":
            result[0]["paired_answers"] = 179
        if kind == "alt_data":
            result[0]["sufficient_data"] = False
        return result

    if kind == "drop":
        monkeypatch.setattr(ds, "stable_direction", lambda *a: False)
    if kind == "separation":
        monkeypatch.setattr(ds, "separation", lambda *a: math.nan)
    if kind == "long":
        monkeypatch.setattr(ds, "task_routing", lambda *a, **kw: {"status": "review"})
    assert ds.directional_shift(q, far, refs, compare=compare) is None


@pytest.mark.parametrize(
    "bad",
    [
        "verified",
        "unknown",
        "live",
        "identity",
        "mismatch",
        "bad_short",
        "drift",
        "task_review",
        "earlier",
        "other_review",
        "missing",
        "p",
        "small",
        "mislabeled",
        "boundary",
    ],
)
async def test_does_not_override_prior_outcomes(bad, monkeypatch):
    refs, q, ep, near, far = setup()
    monkeypatch.setattr(engine, "attach_directional_shift", lambda *a, **kw: None)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=far.model_id, candidate_profiles=refs
    )
    info = r.reference_info
    short = r.layers[0].details
    if bad == "verified":
        r.verdict = "VERIFIED_GENUINE"
    elif bad == "unknown":
        r.verdict = "INCONCLUSIVE"
    elif bad == "live":
        r.mode = "live_ab"
    elif bad == "identity":
        r.mode = "identify"
    elif bad == "mismatch":
        info["sampling_mismatch"] = True
    elif bad == "bad_short":
        short["paired_answers"] = 179
    elif bad == "drift":
        short["within_scan"] = {"suspect": True}
    elif bad == "task_review":
        info["task_routing"] = {"status": "review"}
    elif bad == "earlier":
        info["prompt_shift"]["triggered"] = True
    elif bad == "other_review":
        info["metering_review"] = {"test": True}
    elif bad == "missing":
        info.pop("prompt_shift")
    elif bad == "p":
        short["permutation_p"] = float("nan")
    elif bad == "small":
        short["excess_jsd"] = 0.0599
    elif bad == "mislabeled":
        info["prompt_shift"]["original_verdict"] = "INCONCLUSIVE"
    elif bad == "boundary":
        info["boundary_recheck"] = {"review": True}

    def forbid(*args, **kw):
        pytest.fail("Unexpected rival comparison")

    old = r.model_copy(deep=True)
    ds.attach_directional_shift(r, q, far, refs, compare=forbid)
    assert r == old


@pytest.mark.parametrize("k", [1, 2, 3])
async def test_single_qualifier_with_multiple_local_references(k, monkeypatch):
    refs, q, ep, near, far = setup(local=True)
    for i in range(1, k):
        refs.append(local_profile(near, 1 + i, "distractor_" + str(i)))
    app = offline(monkeypatch, q)
    for rows in (refs, refs[::-1]):
        r = await app.verify_against_registry(
            ep, claimed_model=far.model_id, candidate_profiles=rows
        )
        assert r.reference_info["directional_shift"]["rivals"] == k
        assert r.verdict == "FAKE_SPOOFED"


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("rivals", 0),
        ("rivals", 4),
        ("rivals", True),
        ("varying_prompts", 19),
        ("toward_p", math.nan),
        ("toward_p", 0.0011),
        ("choice_p", 0.051),
        ("other_p", -1),
        ("varying_p", 0),
        ("alternative_p", 0.049),
        ("reverse_p", math.inf),
        ("same_samples", False),
        ("original_verdict", "VERIFIED_GENUINE"),
    ],
)
async def test_report_ignores_invalid_evidence(field, bad, monkeypatch):
    from verityprobe.report import directional_evidence

    refs, q, ep, near, far = setup()
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=far.model_id, candidate_profiles=refs
    )
    assert "整体方向检验" in directional_evidence(r)
    assert "Directional p" in directional_evidence(r, english=True)
    r.reference_info["directional_shift"][field] = bad
    assert directional_evidence(r) == ""


def test_unanimous_prompts_cannot_be_the_only_directional_support():
    refs, q, ep, near, far = setup(local=True)
    # The leading alternative dominates on a subset of constant answers.
    # The remaining varying prompts exactly copy the claim.
    for group in (ds.CHOICES, ds.OTHER):
        for i, pid in enumerate(sorted(group)):
            if i < 6:
                row = q.single_token[pid]
                row.counts = {next(iter(row.counts)): 10}
            else:
                q.single_token[pid] = deepcopy(far.single_token[pid])
    assert ds.directional_shift(q, far, refs, compare=engine._compare_layers) is None
