"""Rejection checks for unrepresented families and asymmetric answer loss."""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from collections import Counter

import pytest

from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import (
    EndpointConfig,
    FingerprintProfile,
    IdentificationMatch,
    SingleTokenDistribution,
)
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.stats import _family_evidence, assess_identification, rank_candidate_models


def answer(key, values, attempts):
    return SingleTokenDistribution(
        probe_id=key,
        total_trials=attempts,
        counts=dict(Counter(values)),
        error_count=attempts - len(values),
    )


def profile(model, family, prefix, valid=10):
    return FingerprintProfile(
        profile_id=model,
        family=family,
        provider="mock",
        source="demo",
        model_id=model,
        display_name=model,
        single_token={str(i): answer(str(i), [f"{prefix}-{i}"] * valid, 10) for i in range(18)},
    )


def samples():
    return (
        profile("alias", "unknown", "a"),
        profile("near", "glm", "a", 8),
        profile("sibling", "glm", "b"),
        profile("other", "qwen", "c"),
    )


@pytest.fixture
def ranking():
    target, *refs = samples()
    _, matches = rank_candidate_models(target, refs)
    return matches


def test_validity_statistic_against_complete_within_question_permutations():
    # Two tiny prompts including one with no valid target answers.
    left, right = {}, {}
    draws = []
    for key, (n, m, x, y) in enumerate([(4, 3, 3, 1), (3, 2, 0, 2)]):
        k = str(key)
        left[k] = answer(k, ["a"] * x, n)
        right[k] = answer(k, ["a"] * y, m)
        pool = [1] * (x + y) + [0] * (n + m - x - y)
        draws.append([sum(s) for s in itertools.combinations(pool, n)])
    distribution = [sum(x) for x in itertools.product(*draws)]
    expected = abs(3 - statistics.mean(distribution)) / statistics.pstdev(distribution)
    got = _family_evidence(left, right, {})
    assert got["valid_rate_z"] == pytest.approx(expected)
    assert got["valid_rate_gap"] == pytest.approx(abs(3 - 16 / 7 - 6 / 5) / (12 / 7 + 6 / 5))
    assert got["trimmed_l2_squared"] is None
    assert _family_evidence(right, left, {}) == got


def test_opposite_imbalances_cancel_and_unequal_plans_do_not_fake_a_gap():
    a = {"x": answer("x", ["x"] * 6, 10), "y": answer("y", ["y"] * 10, 10)}
    b = {"x": answer("x", ["x"] * 10, 10), "y": answer("y", ["y"] * 6, 10)}
    for lhs, rhs in [
        (a, b),
        (a, {"x": answer("x", ["x"] * 3, 5), "y": answer("y", ["y"] * 20, 20)}),
    ]:
        got = _family_evidence(lhs, rhs, {"x": 3, "y": 6})
        assert got["valid_rate_gap"] == got["valid_rate_z"] == 0
        assert got["trimmed_l2_squared"] == 0
    a["x"].total_trials = 0  # Older profiles can use valid + error counts.
    assert _family_evidence(a, b, {"x": 6, "y": 6})["valid_rate_gap"] == 0


def test_corrected_distance_matches_explicit_pairs_after_every_possible_deletion():
    rng = random.Random(4712)
    for _ in range(75):
        left, right, distances = {}, {}, []
        for i in range(8):
            key = str(i)
            a, b = [rng.choices("abc", k=rng.randint(3, 8)) for _ in range(2)]
            left[key] = answer(key, a, len(a))
            right[key] = answer(key, b, len(b))
            same_a = statistics.mean(x == y for x, y in itertools.combinations(a, 2))
            same_b = statistics.mean(x == y for x, y in itertools.combinations(b, 2))
            across = statistics.mean(x == y for x, y in itertools.product(a, b))
            distances.append(same_a + same_b - 2 * across)
        expected = min(
            statistics.mean(distances[:i] + distances[i + 1 :]) for i in range(len(distances))
        )
        paired = {k: min(left[k].total_trials, right[k].total_trials) for k in left}
        got = _family_evidence(left, right, paired)
        assert got["trimmed_l2_squared"] == pytest.approx(expected)
        assert _family_evidence(dict(reversed(list(right.items()))), left, paired) == got


def test_unshared_prompts_and_one_extreme_question_do_not_supply_persistent_shift():
    left = {"a": answer("a", "xxyy", 4), "b": answer("b", "aaaa", 4), "c": answer("c", "aaaa", 4)}
    right = {"a": answer("a", "xxyy", 4), "b": answer("b", "bbbb", 4)}
    got = _family_evidence(left, right, {"a": 4, "b": 4})
    assert got["valid_rate_gap"] == got["valid_rate_z"] == 0
    assert got["trimmed_l2_squared"] == pytest.approx(-1 / 3)


@pytest.mark.parametrize("enabled", [False, True])
def test_identical_valid_answers_do_not_override_missingness(ranking, enabled):
    best = ranking[0]
    next(m for m in ranking if m.family != best.family).composite_similarity = 0.80
    assert best.model_id == "near" and best.composite_similarity == best.answer_overlap == 1
    assert best.valid_rate_gap == pytest.approx(0.20) and best.valid_rate_z > 4
    for order in itertools.permutations(ranking):
        d = assess_identification(list(order), recheck_siblings=enabled)
        assert d.level == "unknown" and d.reason == "valid_rate_mismatch" and d.model_id is None
        assert "20.0 个百分点" in d.summary_zh and "20.0 percentage points" in d.summary_en
    legacy = [
        IdentificationMatch(
            **m.model_dump(exclude={"valid_rate_gap", "valid_rate_z", "trimmed_l2_squared"})
        )
        for m in ranking
    ]
    assert assess_identification(legacy).model_id == "near"


@pytest.mark.parametrize(
    "gap,z,blocked", [(0.09999, 6, False), (0.1, 3.999, False), (0.1, 4, True), (0.15, 5, True)]
)
def test_valid_rate_guard_requires_both_conditions(ranking, gap, z, blocked):
    next(m for m in ranking if m.family != "glm").composite_similarity = 0.80
    ranking[0].valid_rate_gap = gap
    ranking[0].valid_rate_z = z
    assert (assess_identification(ranking).level == "unknown") == blocked


@pytest.mark.parametrize(
    "p,margin,overlap,trim,blocked",
    [
        (0.049, 0.2499, 0.65, 0.025, True),
        (0.05, 0.2499, 0.65, 0.025, False),
        (0.049, 0.25, 0.65, 0.025, False),
        (0.049, 0.2499, 0.65, 0.02499, False),
        (0.049, 0.2499, 0.6499, -0.02, True),
        (0.049, 0.25, 0.6499, -0.02, False),
    ],
)
def test_weak_family_evidence_boundaries(ranking, p, margin, overlap, trim, blocked):
    top = ranking[0]
    top.valid_rate_gap = top.valid_rate_z = 0
    top.permutation_p = p
    top.answer_overlap = overlap
    top.trimmed_l2_squared = trim
    other = next(x for x in ranking if x.family != "glm")
    other.composite_similarity = 1 - margin
    d = assess_identification(ranking)
    if blocked:
        assert d.level == "unknown" and d.reason == "weak_family_evidence"
    else:
        assert d.family == "glm"


@pytest.mark.parametrize(
    "changes",
    [
        {"valid_rate_gap": math.nan},
        {"valid_rate_gap": 1.01},
        {"valid_rate_z": -1},
        {"valid_rate_z": math.inf},
        {"valid_rate_z": None},
        {"trimmed_l2_squared": math.nan},
        {"trimmed_l2_squared": 2.01},
    ],
)
def test_invalid_family_metrics_cannot_assign_identity(ranking, changes):
    ranking[0] = ranking[0].model_copy(update=changes)
    assert assess_identification(ranking).reason == "invalid_evidence"


@pytest.mark.parametrize(
    "changes",
    [
        {"model_id": " NEAR "},
        {"sampling_mismatch": True},
        {"conflicting_model_id": True},
        {"compatible": False},
        {"answer_overlap": 0.49},
        {"composite_similarity": 0.74},
        {"permutation_p": None},
        {"permutation_p": math.nan},
        {"valid_rate_gap": 0.2, "valid_rate_z": 5},
        {"trimmed_l2_squared": None},
        {"paired_by_probe": None},
    ],
)
def test_only_a_distinct_reliable_version_can_support_family(ranking, changes):
    top = ranking[0]
    top.permutation_p = 0.04
    support = top.model_copy(
        update=dict(
            model_id="another",
            profile_id="support",
            valid_rate_gap=0,
            valid_rate_z=0,
            composite_similarity=0.92,
        )
    )
    d = assess_identification([*ranking, support], recheck_siblings=True)
    assert d.reason == "family_only_support" and d.family == "glm" and d.model_id is None
    broken = support.model_copy(update=changes)
    assert assess_identification([*ranking, broken]).level == "unknown"
    assert assess_identification([*ranking, support], mixed_backend=True).level == "unknown"
    assert assess_identification([*ranking, support], distribution_shift=True).level == "unknown"


async def test_rejection_is_preserved_in_reports_and_history(tmp_path, monkeypatch):
    t, *refs = samples()
    engine = VerityProbeEngine(FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    collect = engine.collect_fingerprint

    async def fixed(ep, **kwargs):
        _, stats = await collect(ep, **kwargs)
        return t, stats

    monkeypatch.setattr(engine, "collect_fingerprint", fixed)
    ep = EndpointConfig(base_url="mock://alias", model="alias", provider="mock")
    report = await engine.identify(ep, candidate_profiles=refs)
    assert report.probe_stats["total_calls"] == 203
    assert report.identification.reason == "family_only_rate_gap"
    exported = json.loads(report_to_json(report))
    assert exported["identification"]["family"] == "glm"
    assert exported["closest_models"][0]["valid_rate_gap"] == pytest.approx(0.2)
    assert "20.0 个百分点" in report_to_markdown(report)
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert saved.identification == assess_identification(saved.closest_models)
    assert store.list_summaries()[0]["identification"]["model_id"] is None


def test_loss_control_preserves_planned_trials_and_input():
    from benchmarks.answer_loss import drop_answers

    original = profile("control", "glm", "A", 9)
    mild = drop_answers(original, "same", 0.10)
    severe = drop_answers(original, "same", 0.20)
    for key, row in original.single_token.items():
        assert row.error_count == 1
        assert row.total_trials == mild.single_token[key].total_trials == 10
        assert (
            row.error_count
            <= mild.single_token[key].error_count
            <= severe.single_token[key].error_count
        )
        for run in (mild, severe):
            answer = run.single_token[key]
            assert sum(answer.counts.values()) + answer.error_count == 10


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("expanded", [False, True])
def test_unseen_benchmark_excludes_library_labels_and_blinds_queries(
    tmp_path, monkeypatch, limited, expanded
):
    from benchmarks import sibling_checks as bench

    path = tmp_path / "labels.jsonl"
    languages = "zh-ru" if expanded else "en-ru"
    with path.open("w") as stream:
        for model in ("openai/key", "qwen/key2", "google/extra", "new/model"):
            for lang in languages.split("-"):
                for j in range(9):
                    for rep in range(30):
                        stream.write(
                            json.dumps(
                                dict(
                                    model=model,
                                    task_id=str(j),
                                    rep=rep,
                                    lang=lang,
                                    run_id="main-02",
                                    temperature=1,
                                    answer_class="valid",
                                    normalized=str(rep),
                                )
                            )
                            + "\n"
                        )

    seen = []

    def rank(target, refs):
        assert target.family == target.model_id == "unknown"
        assert {ref.family for ref in refs} == {"openai", "qwen"}
        for ref in refs:
            for key, row in ref.single_token.items():
                assert not (row.counts.keys() & target.single_token[key].counts.keys())
                assert row.total_trials == (10 if limited else 15)
        seen.append(True)
        return [], []

    monkeypatch.setattr(bench, "rank_candidate_models", rank)
    result = bench.outside_registry(path, languages, limited=limited, expanded=expanded)
    assert result["counts"]["queries"] == len(seen) == (2 if expanded else 1)
    assert result["swapped"] == (limited and expanded)
    assert result["reasons"] == {"insufficient_data": len(seen)}


@pytest.mark.parametrize(
    "p,margin,expected",
    [
        (0.05, 0.25, "family_only_rate_gap"),
        (0.049, 0.25, "valid_rate_mismatch"),
        (0.05, 0.2499, "valid_rate_mismatch"),
        (None, 0.5, "valid_rate_mismatch"),
        (math.nan, 0.5, "valid_rate_mismatch"),
        (1.01, 0.5, "valid_rate_mismatch"),
    ],
)
def test_rate_gap_retains_only_a_well_separated_family(ranking, p, margin, expected):
    best = ranking[0]
    best.permutation_p = p
    next(m for m in ranking if m.family != best.family).composite_similarity = 1 - margin
    for enabled in [False, True]:
        decision = assess_identification(ranking, recheck_siblings=enabled)
        assert decision.reason == expected and decision.model_id is None
        assert decision.family == ("glm" if expected == "family_only_rate_gap" else "unknown")


@pytest.mark.parametrize(
    "cause", ["valid_rate_mismatch", "family_only_rate_gap", "weak_family_evidence"]
)
def test_cli_and_web_render_explanation_and_no_model(tmp_path, monkeypatch, ranking, cause):
    import io
    import shutil
    import subprocess

    from rich.console import Console

    from verityprobe import cli
    from verityprobe.models import VerificationReport
    from verityprobe.web.app import STATIC_DIR

    if cause != "family_only_rate_gap":
        ranking[0].permutation_p = 0.02
    if cause == "weak_family_evidence":
        ranking[0].valid_rate_gap = ranking[0].valid_rate_z = 0
        ranking[0].answer_overlap = 0.6
        next(m for m in ranking if m.family != "glm").composite_similarity = 0.80
    d = assess_identification(ranking)
    assert d.reason == cause
    report = VerificationReport(
        report_id="family",
        mode="identify",
        claimed_model="alias",
        target_base_url="mock://target",
        confidence=0,
        composite_similarity=1,
        verdict="INCONCLUSIVE",
        identification=d,
        closest_models=ranking,
        summary_zh=d.summary_zh,
        summary_en=d.summary_en,
        probe_stats={"total_calls": 203},
        reference_info={"type": "identify"},
    )
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=260, force_terminal=False))
    cli._render_report(report)
    for text in [stream.getvalue(), report_to_markdown(report)]:
        assert d.summary_zh in text and "本次未给出具体型号" in text
    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline renderer")
    code = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const report = JSON.parse(fs.readFileSync(0, "utf8"));
const el = {classList:{remove(){}}, scrollIntoView(){}};
const document = {addEventListener(){}, getElementById:()=>el};
const ctx = vm.createContext({document, report});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
for (const lang of ["zh","en"]) {
  ctx.lang = lang;
  vm.runInContext("state.lang=lang;renderReport(report,'report')",ctx);
  assert.ok(el.innerHTML.includes(report["summary_"+lang]));
  assert.ok(el.innerHTML.includes(lang==="zh"?"本次未给出具体型号":"No model ID assigned"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(STATIC_DIR / "app.js")],
        cwd=tmp_path,
        check=True,
        text=True,
        input=report_to_json(report),
    )
