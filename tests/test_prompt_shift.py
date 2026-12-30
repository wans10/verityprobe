"""Independent assignment counts, registry controls and offline output checks."""

import math
from collections import Counter
from itertools import combinations

import pytest
from test_pair_id import fixtures, offline
from test_sibling_direction import panel

from verityprobe import engine
from verityprobe.coded import answer_code
from verityprobe.history import HistoryStore
from verityprobe.prompt_shift import CHOICES, OTHER, _bound, _prompt_p, _tail, prompt_shift
from verityprobe.registry import _compute_profile_sha256
from verityprobe.report import report_to_markdown


@pytest.mark.parametrize("sizes", [(20,), (10, 10), (9, 8, 3), (8, 7, 2, 2, 1), (1,) * 20])
def test_exact_maximum_tail_matches_enumeration(sizes):
    # Each set of ten positions is equally likely. Enumerate the raw assignments
    # directly to check every tie-inclusive tail independently of the recursion.
    words = [j for j, n in enumerate(sizes) for _ in range(n)]
    hist = Counter()
    for positions in combinations(range(20), 10):
        counts = [0] * len(sizes)
        for i in positions:
            counts[words[i]] += 1
        hist[max(abs(2 * x - y) for x, y in zip(counts, sizes, strict=True))] += 1
    assert hist.total() == 184756
    for gap in range(11):
        assert (
            _tail(tuple(sorted(sizes)), gap)
            == sum(n for k, n in hist.items() if k >= gap) / hist.total()
        )


def test_multiple_testing_and_symmetry():
    assert len(CHOICES) == len(OTHER) == 9 and not CHOICES & OTHER
    assert _bound([0.01, 0.02] + [1.0] * 7, 2) == pytest.approx(0.16)
    assert _bound([0.001] * 6 + [1.0] * 12, 6) == pytest.approx(0.013)
    assert _bound([0] * 5 + [0.1] * 13, 6) == 1
    assert _prompt_p({"a": 10}, {"a": 10}) == 1
    assert _prompt_p({"a": 10}, {"b": 10}) == 2 / math.comb(20, 10)
    a, b = {"a": 8, "b": 2}, {"b": 3, "c": 7}
    assert _prompt_p(a, b) == _prompt_p(b, a)


def inputs(n=4, m=4, *, local=False):
    refs, q, ep = fixtures(0)
    ref = refs[0]
    q.single_token = panel(1)
    raw = panel(1)
    changed = panel(9)
    for key in sorted(CHOICES)[:n] + sorted(OTHER)[:m]:
        raw[key] = changed[key]
    if local:
        ref.single_token = raw
        ref.source = "user"
        ref.content_sha256 = _compute_profile_sha256(ref)
    else:
        for k, d in raw.items():
            ref.single_token[k].counts = {answer_code(k, w): v for w, v in d.counts.items()}
    return q, ref, ep


@pytest.mark.parametrize(
    ("n", "m", "expected"),
    [
        (0, 0, False),
        (9, 0, False),
        (1, 9, False),
        (9, 1, False),
        (2, 2, False),
        (2, 3, False),
        (4, 2, True),
        (3, 3, True),
        (2, 4, True),
        (9, 9, True),
    ],
)
@pytest.mark.parametrize("local", [True, False])
def test_disjoint_groups_and_six_prompt_minimum(n, m, expected, local):
    q, ref, _ = inputs(n, m, local=local)
    evidence = prompt_shift(q, ref)
    assert evidence["triggered"] is expected
    assert evidence["same_samples"] is True
    assert evidence["reference"] == ("local" if local else "signed")


@pytest.mark.parametrize("local", [True, False])
async def test_verified_path_only_strengthens_existing_registry_warning(
    local, monkeypatch, tmp_path
):
    q, ref, ep = inputs(local=local)
    app = offline(monkeypatch, q)
    calls = []
    capture = app.collect_fingerprint

    async def count(*args, **kw):
        calls.append(kw["depth"])
        return await capture(*args, **kw)

    app.collect_fingerprint = count

    async def run():
        return await app.verify_against_registry(
            ep, claimed_model=ref.model_id, candidate_profiles=[ref]
        )

    r = await run()
    assert calls == ["standard"] and r.probe_stats["total_calls"] == 203
    assert r.verdict == "FAKE_SPOOFED" and r.reference_info["prompt_shift"]["triggered"]
    assert "两组短答" in report_to_markdown(r) and "Both short-answer groups" in r.summary_en
    store = HistoryStore(tmp_path / "hist.json")
    store.add_report(r)
    saved = store.get_report(r.report_id)
    assert saved.reference_info["prompt_shift"] == r.reference_info["prompt_shift"]
    monkeypatch.setattr(engine, "attach_prompt_shift", lambda *a: None)
    old = await run()
    assert (
        old.verdict == r.reference_info["prompt_shift"]["original_verdict"] == "SUSPICIOUS_MODIFIED"
    )
    assert (old.layers, old.confidence, old.composite_similarity, old.identification) == (
        r.layers,
        r.confidence,
        r.composite_similarity,
        r.identification,
    )


@pytest.mark.parametrize(
    "case",
    [
        "local_no_checksum",
        "local_changed",
        "wrong_version",
        "mixed_encoding",
        "missing_setting",
        "reasoning",
        "changed_pack",
        "schema",
        "template",
        "unstable",
        "demo",
        "mock",
        "missing_tasks",
        "short",
        "missing_count",
        "invalid_count",
        "shifted_count",
        "missing_usage",
        "baseline",
        "cache",
        "bad_answer",
        "broken_histogram",
        "no_short",
        "wrong_depth",
        "zero_variation",
        "coded_target",
    ],
)
def test_safety_gates(case):
    q, ref, _ = inputs(local=case.startswith("local"))
    if case == "local_no_checksum":
        ref.content_sha256 = ""
    elif case == "local_changed":
        ref.display_name = "edited"
    elif case == "wrong_version":
        next(iter(ref.single_token.values()))._release_version = 1
    elif case == "mixed_encoding":
        ref.single_token.update({k: v for k, v in list(q.single_token.items())[:1]})
    elif case == "missing_setting":
        q.sampling_settings.pop("token_param")
    elif case == "reasoning":
        q.sampling_settings["reasoning_effort"] = "high"
    elif case == "changed_pack":
        q.probe_pack_version = "other"
    elif case == "schema":
        q.schema_version = "other"
    elif case == "template":
        q.protocol_dna.constant_template_suspect = True
    elif case == "unstable":
        ref.protocol_dna.mixed_backend_suspect = True
    elif case == "demo":
        q.source = "demo"
    elif case == "mock":
        q.provider = "mock"
    elif case == "missing_tasks":
        ref.stylometry.features.clear()
    elif case == "short":
        q.single_token.pop("planet_en")
    elif case == "missing_count":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif case == "invalid_count":
        q.tokenizer.deltas["digits_long"] = True
    elif case == "shifted_count":
        q.tokenizer.deltas["digits_long"] += 1
    elif case == "missing_usage":
        ref.tokenizer.available = False
    elif case == "baseline":
        q.tokenizer.baseline_prompt_tokens = 0
    elif case == "cache":
        for r in q.single_token.values():
            r.counts = {next(iter(r.counts)): 10}
    elif case == "bad_answer":
        q.single_token["planet_en"].counts = {"error": 10}
    elif case == "broken_histogram":
        q.single_token["planet_en"].counts = {"mars": 9, "earth": True}
    elif case == "no_short":
        ref.single_token = {}
    elif case == "wrong_depth":
        q.depth = "quick"
    elif case == "zero_variation":
        for r in ref.single_token.values():
            r.counts = {next(iter(r.counts)): 10}
    elif case == "coded_target":
        q = ref.model_copy(deep=True)
    assert prompt_shift(q, ref) is None


@pytest.mark.parametrize(
    "case",
    [
        "clean",
        "unknown",
        "prior_alarm",
        "mismatch",
        "identity",
        "live",
        "task",
        "metering",
        "counts",
        "within",
        "reference",
        "p",
        "nan",
        "excess",
        "partial",
        "unavailable",
    ],
)
async def test_report_vetoes(case, monkeypatch):
    from verityprobe.prompt_shift import attach_prompt_shift

    q, ref, ep = inputs()
    monkeypatch.setattr(engine, "attach_prompt_shift", lambda *a: None)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=ref.model_id, candidate_profiles=[ref]
    )
    assert r.verdict == "SUSPICIOUS_MODIFIED"
    short = r.layers[0].details
    if case == "clean":
        r.verdict = "VERIFIED_GENUINE"
    elif case == "unknown":
        r.verdict = "INCONCLUSIVE"
    elif case == "prior_alarm":
        r.verdict = "FAKE_SPOOFED"
    elif case == "mismatch":
        r.reference_info["sampling_mismatch"] = True
    elif case == "identity":
        r.mode = "identify"
    elif case == "live":
        r.mode = "live_ab"
    elif case == "task":
        r.reference_info["task_routing"] = {"status": "review"}
    elif case == "metering":
        r.reference_info["metering_review"] = {"same_samples": True}
    elif case == "counts":
        r.reference_info["count_conflict"] = {"common": 12}
    elif case == "within":
        short["within_scan"] = {"suspect": True}
    elif case == "reference":
        short["reference_window"] = {"suspect": True}
    elif case == "p":
        short["permutation_p"] = 0.0021
    elif case == "nan":
        short["permutation_p"] = math.nan
    elif case == "excess":
        short["excess_jsd"] = 0.0599
    elif case == "partial":
        short["paired_answers"] = 179
    elif case == "unavailable":
        short["sufficient_data"] = False
    before = r.verdict
    attach_prompt_shift(r, q, ref)
    assert r.verdict == before and "prompt_shift" not in r.reference_info


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "missing",
        "negative",
        "nan",
        "too_large",
        "bool",
        "wrong_flag",
        "wrong_verdict",
        "wrong_origin",
        "small",
    ],
)
async def test_display_checks_recorded_bounds(case, monkeypatch):
    from verityprobe.report import prompt_shift_evidence

    q, ref, ep = inputs()
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=ref.model_id, candidate_profiles=[ref]
    )
    info = r.reference_info["prompt_shift"]
    if case == "missing":
        info.pop("choice_bound")
    if case == "negative":
        info["choice_bound"] = -0.001
    if case == "nan":
        info["other_bound"] = math.nan
    if case == "too_large":
        info["six_bound"] = 1.1
    if case == "bool":
        info["six_bound"] = True
    if case == "wrong_flag":
        info["triggered"] = False
    if case == "wrong_verdict":
        r.verdict = "INCONCLUSIVE"
    if case == "wrong_origin":
        info["original_verdict"] = "VERIFIED_GENUINE"
    if case == "small":
        info.update(six_bound=0.08, triggered=False)
        r.verdict = "SUSPICIOUS_MODIFIED"
    if case in ("valid", "small"):
        assert "校正后 p 值上界" in prompt_shift_evidence(r)
        assert "Adjusted p-value bounds" in prompt_shift_evidence(r, english=True)
        assert "分组短答复核" in report_to_markdown(r)
    else:
        assert not prompt_shift_evidence(r)


async def test_cli_has_diagnostics_without_tokens(monkeypatch):
    import io

    from rich.console import Console

    from verityprobe import cli

    q, ref, ep = inputs()
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=ref.model_id, candidate_profiles=[ref]
    )
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, width=220))
    cli._render_report(r)
    text = buf.getvalue()
    assert "分组短答复核" in text and "校正后 p 值上界" in text
    assert "pair-test-key" not in text


@pytest.mark.parametrize("block", [CHOICES, OTHER])
def test_cached_group_cannot_supply_evidence(block):
    q, ref, _ = inputs(9, 9)
    for pid in block:
        row = q.single_token[pid]
        row.counts = {max(row.counts, key=row.counts.get): 10}
    evidence = prompt_shift(q, ref)
    assert (
        evidence["choice_bound"] <= 0.01
        and evidence["other_bound"] <= 0.01
        and evidence["six_bound"] <= 0.05
    )
    assert evidence["varying_bound"] == 1 and evidence["triggered"] is False


@pytest.mark.parametrize(
    ("initial", "revised", "excess", "review"),
    [
        (0.0023, 0.00199, 0.045, True),
        (0.005, 0.002, 0.04, True),
        (0.0023, 0.00201, 0.049, False),
        (0.0023, 0.00199, 0.0399, False),
        (0.0051, 0.0001, 0.06, False),
        (0.0023, math.nan, 0.05, False),
    ],
)
async def test_refinement_is_bounded_and_never_promotes_to_substitution(
    initial, revised, excess, review, monkeypatch
):
    from verityprobe import prompt_shift as check

    q, ref, ep = inputs(0, 0)
    r = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=ref.model_id, candidate_profiles=[ref]
    )
    assert r.verdict == "VERIFIED_GENUINE"
    short = r.layers[0].details
    short.update(permutation_p=initial, excess_jsd=0.0498)
    calls = []

    def fake(a, b, **kw):
        calls.append(kw)
        return dict(
            sufficient_data=True, paired_answers=180, permutation_p=revised, excess_jsd=excess
        )

    monkeypatch.setattr(check, "compare_single_token_profiles", fake)
    check.attach_prompt_shift(r, q, ref)
    assert r.verdict == ("SUSPICIOUS_MODIFIED" if review else "VERIFIED_GENUINE")
    assert calls == ([dict(n_permutations=99999, seed=1427)] if initial <= 0.005 else [])
    assert "prompt_shift" not in r.reference_info
    assert ("boundary_recheck" in r.reference_info) == (initial <= 0.005 and math.isfinite(revised))
    assert short["permutation_p"] == initial and r.probe_stats["total_calls"] == 203
