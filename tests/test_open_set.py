"""Open-set attribution should reject poor comparisons without changing the ranking."""

from __future__ import annotations

import itertools
import json
from collections import Counter

import pytest

from benchmarks.public_fingerprints import EXTRA_FAMILIES, FAMILIES, load_samples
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
from verityprobe.stats import (
    _answer_overlap,
    assess_identification,
    rank_candidate_models,
)


def profile(name, family, tag, *, keys=range(12), n=10):
    return FingerprintProfile(
        profile_id=f"{family}/{name}",
        family=family,
        model_id=name,
        display_name=name,
        provider="mock",
        source="demo",
        sampling_settings={"supports_temperature": True},
        single_token={
            str(i): SingleTokenDistribution(
                probe_id=str(i), total_trials=n, counts={f"{tag}{i}": n}
            )
            for i in keys
        },
    )


def setup_profiles():
    target = profile("opaque", "unknown", "A")
    top = profile("version-a", "qwen", "A")
    sibling = profile("version-b", "qwen", "B")
    other = profile("other", "glm", "C")
    return target, top, sibling, other


def candidates():
    t, a, b, c = setup_profiles()
    _, rank = rank_candidate_models(t, [a, b, c])
    rows = {r.model_id: r for r in rank}
    return rows[a.model_id], rows[b.model_id], rows[c.model_id]


@pytest.mark.parametrize(
    ("gap", "level"),
    [
        (0.0999, "family"),
        (0.2999, "family"),
        (0.30, "model_candidate"),
        (0.3001, "model_candidate"),
    ],
)
def test_model_gap_threshold_and_order(gap, level):
    a, b, c = candidates()
    b.composite_similarity = 1 - gap
    for items in itertools.permutations([a, b, c]):
        result = assess_identification(list(items))
        assert result.level == level and result.family == "qwen"
        assert result.model_margin == gap
        if level == "family":
            assert result.model_id is None and result.reason == "narrow_model_margin"
            assert "0.30" in result.summary_zh and "0.30" in result.summary_en


def test_fractional_overlap_weights_questions_equally_and_is_symmetric():
    a = profile("a", "qwen", "a", n=10).single_token
    b = profile("b", "qwen", "b", n=20).single_token
    a["0"].counts = {"x": 6, "y": 4}
    b["0"].counts = {"x": 4, "z": 16}
    b["1"].counts = {"a1": 20}
    b["2"].counts = {"a2": 5}
    overlap = _answer_overlap(a, b, {"0": 10, "1": 10, "2": 5})
    assert overlap == pytest.approx((0.2 + 1 + 1) / 3)
    assert _answer_overlap(b, a, {"1": 10, "0": 10, "2": 5}) == overlap
    assert _answer_overlap(a, b, {}) is None


@pytest.mark.parametrize(
    ("overlap", "expected"), [(0.4999, "unknown"), (0.50, "qwen"), (0.5001, "qwen")]
)
def test_positive_overlap_is_required_despite_high_similarity(overlap, expected):
    a, b, c = candidates()
    a.answer_overlap = overlap
    result = assess_identification([a, b, c])
    assert result.family == expected
    if expected == "unknown":
        assert result.reason == "low_answer_overlap" and result.model_id is None
        assert "不足 50%" in result.summary_zh and "below 50%" in result.summary_en


@pytest.mark.parametrize("family", ["qwen", "glm"])
@pytest.mark.parametrize("failure", ["settings", "conflict", "disjoint", "four-questions"])
def test_broken_contrasts_cannot_supply_evidence(family, failure):
    target, a, b, c = setup_profiles()
    rival = b if family == "qwen" else c
    refs = [a, b, c]
    if failure == "settings":
        rival.sampling_settings["supports_temperature"] = False
    elif failure == "conflict":
        refs.append(profile(rival.model_id, "kimi", "X", n=1))
    else:
        target = profile("alias", "unknown", "A", keys=range(24))
        start = 12 if failure == "disjoint" else 8
        rival.single_token = profile("x", family, "X", keys=range(start, start + 12)).single_token
    _, rank = rank_candidate_models(target, refs)
    decision = assess_identification(rank)
    assert decision.model_id is None
    if family == "qwen":
        assert decision.level == "family" and decision.reason == "incomparable_sibling"
    else:
        assert decision.level == "unknown" and decision.reason == "incomparable_family"
    restored = [IdentificationMatch.model_validate_json(m.model_dump_json()) for m in rank]
    assert assess_identification(restored) == decision


@pytest.mark.parametrize("n", [0, 1, 2, 3, 10])
def test_cross_family_collision_survives_quality_filter_and_missing_prompts(n):
    target, a, b, c = setup_profiles()
    wrong = profile(" VERSION-A ", "kimi", "X", n=n)
    if not n:
        wrong.single_token.clear()
    _, rank = rank_candidate_models(target, [a, b, c, wrong])
    assert rank[0].conflicting_model_id
    assert assess_identification(rank).reason == "conflicting_model_id"
    if n < 3:
        assert not any(m.family == "kimi" for m in rank)
    wrong.probe_pack_version = "unrelated"
    _, unrelated = rank_candidate_models(target, [a, b, c, wrong])
    assert not unrelated[0].conflicting_model_id
    assert assess_identification(unrelated).model_id == "version-a"


def test_duplicate_id_is_not_a_sibling_and_cannot_hide_real_competition():
    a, b, c = candidates()
    b.model_id = "  VERSION-A  "
    first = assess_identification([a, b, c])
    assert first.model_id is None and first.reason == "no_sibling"
    assert first.compared_models == 2
    near = b.model_copy(update={"model_id": "near", "composite_similarity": 0.85})
    far = b.model_copy(update={"model_id": "far", "composite_similarity": 0.2})
    items = [a, far, b, c, near]
    result = assess_identification(items)
    assert result.reason == "narrow_model_margin" and result.model_margin == 0.15
    assert items == [a, far, b, c, near]


@pytest.mark.parametrize(
    "changes",
    [
        {"model_id": " "},
        {"family": "unknown"},
        {"composite_similarity": float("nan")},
        {"composite_similarity": 1.01},
        {"jsd_distance": float("inf")},
        {"jsd_distance": -0.01},
        {"shared_probes": 1},
        {"paired_answers": 29},
        {"paired_answers": float("nan")},
        {"answer_overlap": float("nan")},
        {"answer_overlap": 1.1},
    ],
)
def test_malformed_scores_abstain(changes):
    a, b, c = candidates()
    result = assess_identification([a.model_copy(update=changes), b, c])
    assert result.reason == "invalid_evidence" and result.level == "unknown"


def test_legacy_and_current_evidence_must_not_be_mixed():
    a, b, c = candidates()
    b.paired_by_probe = None
    assert assess_identification([a, b, c]).reason == "incomparable_sibling"
    legacy = [
        IdentificationMatch.model_validate(
            x.model_dump(exclude={"answer_overlap", "conflicting_model_id", "paired_by_probe"})
        )
        for x in (a, b, c)
    ]
    assert assess_identification(legacy).model_id == a.model_id
    a.paired_by_probe["1"] = 0
    assert assess_identification([a, b, c]).reason == "incomparable_family"


async def test_identify_with_close_sibling_keeps_family_in_exports(tmp_path, monkeypatch):
    target, a, b, c = setup_profiles()
    b.single_token = profile("near", "qwen", "A").single_token
    b.single_token["0"].counts = {"different": 10}
    engine = VerityProbeEngine(FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    original = engine.collect_fingerprint

    async def fixed(ep, **kwargs):
        _, stats = await original(ep, **kwargs)
        return target, stats

    monkeypatch.setattr(engine, "collect_fingerprint", fixed)
    ep = EndpointConfig(base_url="mock://relay", model="opaque", provider="mock")
    report = await engine.identify(ep, candidate_profiles=[a, b, c])
    decision = report.identification
    assert report.verdict == "INCONCLUSIVE" and decision.family == "qwen"
    assert decision.reason == "narrow_model_margin" and decision.model_id is None
    assert 0.1 < decision.model_margin < 0.3
    assert report.closest_models[0].model_id == "version-a"
    assert report.probe_stats["total_calls"] == 203
    assert "仅给出家族候选" in report_to_markdown(report)
    exported = json.loads(report_to_json(report))
    assert exported["identification"]["model_id"] is None
    assert exported["closest_models"][0]["answer_overlap"] == 1
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.get_report(report.report_id).identification == decision
    assert store.list_summaries()[0]["identification"]["level"] == "family"


def test_limited_benchmark_split_preserves_missing_and_splits_repetitions(tmp_path):
    assert FAMILIES.keys().isdisjoint(EXTRA_FAMILIES)
    path = tmp_path / "answer.jsonl"
    with path.open("w") as f:
        for model in ["openai/a", "qwen/b"]:
            for lang in ("zh", "en"):
                for q in range(11):
                    for i in range(30):
                        if model == "qwen/b" and i != 14:
                            continue
                        f.write(
                            json.dumps(
                                dict(
                                    model=model,
                                    lang=lang,
                                    task_id=f"task{q}",
                                    rep=i,
                                    run_id="main-02",
                                    temperature=1,
                                    answer_class="bad" if i == 2 else "valid",
                                    normalized=f"a{i}",
                                )
                            )
                            + "\n"
                        )
    refs, targets, size = load_samples(path, "en-zh", standard_seed=24)
    assert len(refs) == len(targets) == size["models"] == 2
    assert size["prompts"] == 18 and size["valid"] == 18 * 19
    assert Counter(k.split(".")[-1] for k in refs[0].single_token) == {"en": 9, "zh": 9}
    for k, first in refs[0].single_token.items():
        second = targets[0].single_token[k]
        assert first.total_trials == second.total_trials == 10 and first.error_count == 1
        assert set(first.counts) == {f"a{i}" for i in range(10) if i != 2}
        assert set(second.counts) == {f"a{i}" for i in range(15, 25)}
        assert refs[1].single_token[k].error_count == 10


@pytest.mark.parametrize(("count", "expected"), [(4, "family"), (7, "model_candidate")])
def test_overlap_counts_only_shared_usable_prompts_and_is_order_independent(count, expected):
    t, a, b, c = setup_profiles()
    a.single_token["11"].counts = {"unused": 2}
    a.single_token["10"].counts = {"A10": count, "alt": 10 - count}
    for reverse in [False, True]:
        if reverse:
            a.single_token = dict(reversed(list(a.single_token.items())))
        _, matches = rank_candidate_models(t, [b, c, a])
        top = matches[0]
        assert top.model_id == a.model_id
        assert top.answer_overlap == pytest.approx((10 + count / 10) / 11)
        assert top.paired_by_probe == {str(k): 10 for k in range(11)}
        assert sum(top.paired_by_probe.values()) == top.paired_answers
        assert assess_identification(matches).level == expected


def test_incomparable_competitor_cannot_be_skipped_for_a_more_distant_one():
    top, sibling, other = candidates()
    close = sibling.model_copy(
        update={
            "model_id": "other-version",
            "composite_similarity": 0.80,
            "sampling_mismatch": True,
        }
    )
    assert assess_identification([sibling, other, close, top]).reason == "incomparable_sibling"
    outside = close.model_copy(update={"family": "deepseek"})
    assert assess_identification([top, sibling, other, outside]).reason == "incomparable_family"


@pytest.mark.parametrize(
    ("n", "pairs", "ok"), [(5, 8, False), (6, 4, False), (6, 5, True), (7, 5, True)]
)
def test_rival_needs_joint_questions_and_pairs(n, pairs, ok):
    top, rival, other = candidates()
    top.shared_probes = rival.shared_probes = other.shared_probes = 10
    top.paired_by_probe = other.paired_by_probe = {str(i): 12 for i in range(10)}
    rival.paired_by_probe = {str(i): pairs for i in range(10 - n, 20 - n)}
    rival.paired_answers = 10 * pairs
    result = assess_identification([top, rival, other])
    assert (result.level == "model_candidate") == ok


def test_ranking_explanation_on_cli_and_web(tmp_path, monkeypatch):
    import io
    import shutil
    import subprocess

    from rich.console import Console

    from verityprobe import cli
    from verityprobe.models import VerificationReport
    from verityprobe.web.app import STATIC_DIR

    a, b, c = candidates()
    b.composite_similarity = 0.79
    decision = assess_identification([a, b, c])
    report = VerificationReport(
        report_id="comparison",
        mode="identify",
        claimed_model="opaque",
        target_base_url="mock://target",
        confidence=0,
        composite_similarity=1,
        verdict="INCONCLUSIVE",
        identification=decision,
        closest_models=[a, b, c],
        summary_zh=decision.summary_zh,
        summary_en=decision.summary_en,
        probe_stats={"total_calls": 203},
        reference_info={"type": "identify"},
    )
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=250, force_terminal=False))
    cli._render_report(report)
    for text in [stream.getvalue(), report_to_markdown(report)]:
        assert "本次未给出具体型号" in text
        assert "version-a" in text
    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline renderer")
    code = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const report=JSON.parse(fs.readFileSync(0,"utf8"));
const el={classList:{remove(){}},scrollIntoView(){}};
const document={addEventListener(){},getElementById:()=>el};
const ctx=vm.createContext({document,report});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
for (const lang of ["zh","en"]) {
  ctx.lang=lang;
  report.identification.model_id=null;
  vm.runInContext("state.lang=lang;renderReport(report,'report')",ctx);
  const note=lang==="zh"?"本次未给出具体型号":"No model ID assigned";
  assert.ok(el.innerHTML.includes(note));
  assert.ok(el.innerHTML.includes("version-a"));
  report.identification.model_id="version-a";
  vm.runInContext("renderReport(report,'report')",ctx);
  assert.ok(!el.innerHTML.includes(note));
}
"""
    subprocess.run(
        ["node", "-e", code, str(STATIC_DIR / "app.js")],
        cwd=tmp_path,
        check=True,
        text=True,
        input=report_to_json(report),
    )


def _near_profiles():
    # Only the last two answers per sibling prompt differ. One perturbation
    # repeated across the panel is enough to produce a gap near 0.20.
    target = profile("hidden", "unknown", "A", keys=range(18))
    top = profile("version-a", "qwen", "A", keys=range(18))
    sibling = profile("version-b", "qwen", "A", keys=range(18))
    for key, row in sibling.single_token.items():
        row.counts = {f"A{key}": 8, f"B{key}": 2}
    other = profile("other", "glm", "C", keys=range(18))
    return target, top, sibling, other


@pytest.fixture
def narrow():
    t, a, b, c = _near_profiles()
    _, ranked = rank_candidate_models(t, [c, b, a])
    assert [m.model_id for m in ranked] == ["version-a", "version-b", "other"]
    return ranked


def recheck(matches, **kwargs):
    return assess_identification(matches, recheck_siblings=True, **kwargs)


def test_stable_sibling_decision_survives_roundtrip_and_order(narrow):
    a, b, c = narrow
    assert a.jsd_by_probe == dict.fromkeys(a.paired_by_probe, 0.0)
    assert "A17" not in a.model_dump_json()
    restored = [IdentificationMatch.model_validate_json(m.model_dump_json()) for m in narrow]
    assert assess_identification(restored).reason == "narrow_model_margin"
    assert not assess_identification(restored).recheck_siblings
    decision = recheck(restored)
    assert decision.recheck_siblings
    assert 0.20 <= decision.model_margin < 0.30
    assert decision.reason == "leave_one_out_candidate" and decision.model_id == a.model_id
    for order in itertools.permutations(narrow):
        assert recheck(list(order)) == decision
    legacy = [IdentificationMatch(**m.model_dump(exclude={"jsd_by_probe"})) for m in narrow]
    assert recheck(legacy).reason == "narrow_model_margin"
    assert recheck([b, c]).reason == "weak_match"
    assert recheck([a, c]).reason == "no_sibling"
    assert recheck([a, b]).reason == "single_family"
    assert recheck(narrow, mixed_backend=True).level == "unknown"
    assert recheck(narrow, distribution_shift=True).level == "unknown"
    assert recheck(narrow, sampling_mismatch=True).level == "unknown"


@pytest.mark.parametrize(
    ("index", "field", "value", "admit"),
    [
        (1, "composite_similarity", 0.8001, False),
        (1, "composite_similarity", 0.80, True),
        (0, "answer_overlap", 0.7499, False),
        (0, "answer_overlap", 0.75, True),
        (0, "permutation_p", 0.749, False),
        (0, "permutation_p", 0.75, True),
        (1, "permutation_p", 0.005, True),
        (1, "permutation_p", 0.006, False),
        (1, "permutation_p", 0, False),
        (1, "permutation_p", float("nan"), False),
        (1, "permutation_p", None, False),
        (1, "compatible", True, False),
        (1, "conflicting_model_id", True, False),
        (1, "sampling_mismatch", True, False),
        (0, "jsd_by_probe", None, False),
        (1, "jsd_by_probe", None, False),
        (1, "jsd_distance", 0.3, False),
    ],
)
def test_narrow_margin_gates(narrow, index, field, value, admit):
    setattr(narrow[index], field, value)
    decision = recheck(narrow)
    assert (decision.model_id is not None) is admit
    assert decision.family == "qwen"


@pytest.mark.parametrize("n,pairs,admit", [(17, 170, False), (18, 149, False), (18, 150, True)])
def test_narrow_margin_requires_joint_sample_size(narrow, n, pairs, admit):
    for m in narrow[:2]:
        m.shared_probes = n
        m.paired_answers = pairs
        m.paired_by_probe = {str(i): pairs // n + int(i < pairs % n) for i in range(n)}
        m.jsd_by_probe = dict.fromkeys(m.paired_by_probe, m.jsd_distance)
    assert bool(recheck(narrow).model_id) is admit


@pytest.mark.parametrize(
    "issue", ["missing", "different", "short", "nan", "infinite", "negative", "high"]
)
def test_narrow_missing_or_unusable_prompt_blocks_supplement(narrow, issue):
    b = narrow[1]
    if issue == "missing":
        b.jsd_by_probe.pop("0")
    elif issue == "different":
        b.paired_by_probe["new"] = b.paired_by_probe.pop("0")
        b.jsd_by_probe["new"] = b.jsd_by_probe.pop("0")
    elif issue == "short":
        b.paired_by_probe["0"] = 5
        b.paired_answers -= 5
    else:
        value = {"nan": float("nan"), "infinite": float("inf"), "negative": -0.1, "high": 1.1}
        b.jsd_by_probe["0"] = value[issue]
    assert recheck(narrow).reason == "narrow_model_margin"


@pytest.mark.parametrize(
    "top,near,outlier,admit",
    [
        (0.0, 0.0, 0.90, False),  # one prompt supplies all of the gap
        (0.0, 0.0399, 0.9, False),
        (0.0, 0.04, 0.9, True),
        (0.08, 0.1599, 0.9, False),
        (0.08, 0.16, 0.9, True),
        (0.0, 0.0, 0.0, False),
    ],
)
def test_remove_the_most_influential_prompt(narrow, top, near, outlier, admit):
    for m, base, last in [(narrow[0], top, top), (narrow[1], near, outlier)]:
        m.jsd_by_probe = dict.fromkeys(m.paired_by_probe, base)
        m.jsd_by_probe["17"] = last
        m.jsd_distance = round((17 * base + last) / 18, 4)
    narrow[1].jsd_by_probe = dict(reversed(list(narrow[1].jsd_by_probe.items())))
    assert bool(recheck(narrow).model_id) is admit


def test_every_close_sibling_must_pass_even_if_the_nearest_passes(narrow):
    third = narrow[1].model_copy(
        update={"model_id": "third", "composite_similarity": 0.75, "jsd_by_probe": None}
    )
    assert recheck([*narrow, third]).reason == "narrow_model_margin"
    third.composite_similarity = 0.70
    assert recheck([*narrow, third]).reason == "leave_one_out_candidate"


@pytest.mark.parametrize("seed", [None, 0, 71357])
def test_shuffled_repetition_split_is_disjoint_and_order_independent(tmp_path, seed):
    path = tmp_path / "rows.jsonl"
    lines = [
        json.dumps(
            dict(
                model="qwen/a",
                lang=lang,
                task_id=str(q),
                rep=i,
                run_id="main-02",
                temperature=1,
                normalized=str(i),
                answer_class="valid",
            )
        )
        for lang in ("en", "ru")
        for q in range(9)
        for i in range(30)
    ]

    def halves(rows, limited=None):
        path.write_text("\n".join(rows))
        r, t, size = load_samples(path, "en-ru", standard_seed=limited, split_seed=seed)
        assert size["models"] == 1 and size["valid"] == (540 if limited is None else 360)
        return {
            k: (set(v.counts), set(t[0].single_token[k].counts))
            for k, v in r[0].single_token.items()
        }

    full = halves(lines)
    assert full == halves(reversed(lines))
    short = halves(lines, limited=17)
    for key, (a, b) in full.items():
        assert len(a) == len(b) == 15 and a.isdisjoint(b)
        assert len(short[key][0]) == len(short[key][1]) == 10
        assert short[key][0] < a and short[key][1] < b
    if seed is not None:
        assert len({frozenset(a) for a, _ in full.values()}) > 1


async def test_supplement_report_and_history_are_consistent(tmp_path, monkeypatch):
    import io
    import shutil
    import subprocess

    from rich.console import Console

    from verityprobe import cli
    from verityprobe.web.app import STATIC_DIR

    t, a, b, c = _near_profiles()
    engine = VerityProbeEngine(FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    original = engine.collect_fingerprint

    async def fixture_target(ep, **kwargs):
        _, stats = await original(ep, **kwargs)
        return t, stats

    monkeypatch.setattr(engine, "collect_fingerprint", fixture_target)
    ep = EndpointConfig(base_url="mock://relay", model="opaque", provider="mock")
    baseline = await engine.identify(ep, candidate_profiles=[c, b, a])
    assert baseline.identification.model_id is None
    report = await engine.identify(ep, candidate_profiles=[c, b, a], recheck_siblings=True)
    assert baseline.closest_models == report.closest_models
    assert baseline.probe_stats["total_calls"] == report.probe_stats["total_calls"]
    assert report.verdict == "INCONCLUSIVE" and report.probe_stats["total_calls"] == 203
    decision = report.identification
    assert decision.reason == "leave_one_out_candidate" and decision.model_id == a.model_id
    data = report_to_json(report)
    assert json.loads(data)["identification"] == decision.model_dump()
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert saved.identification == recheck(saved.closest_models) == decision
    assert store.list_summaries()[0]["identification"]["reason"] == decision.reason
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=260, force_terminal=False))
    cli._render_report(saved)
    for text in [stream.getvalue(), report_to_markdown(saved)]:
        assert "去掉任意一道题" in text and "真实版本未入库时容易误认" in text
        assert "本次未给出具体型号" not in text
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
  assert.ok(vm.runInContext("historyModeLabel(report)",ctx).includes(lang==="zh"?"逐题复核":"Recheck"));
  assert.ok(el.innerHTML.includes(lang==="zh"?"去掉任意一道题":"dropping any one prompt"));
  assert.ok(el.innerHTML.includes("version-a"));
  assert.ok(!el.innerHTML.includes(lang==="zh"?"本次未给出具体型号":"No model ID assigned"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(STATIC_DIR / "app.js")],
        cwd=tmp_path,
        check=True,
        text=True,
        input=data,
    )


async def test_only_explicit_rechecks_in_identify_mode(tmp_path, monkeypatch):
    import asyncio
    import importlib

    from fastapi import HTTPException
    from pydantic import ValidationError

    web = importlib.import_module("verityprobe.web.app")
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    ep = EndpointConfig(base_url="mock://relay", model="opaque", provider="mock")
    engine = VerityProbeEngine(registry)
    with pytest.raises(ValueError, match="逐题复核"):
        await engine.verify_against_registry(ep, recheck_siblings=True)
    with pytest.raises(ValueError, match="逐题复核"):
        await engine.identify(ep, depth="quick", recheck_siblings=True)

    params = dict(
        target_base_url="mock://relay",
        target_model="opaque",
        target_api_key="",
        target_provider="mock",
    )
    with pytest.raises(ValidationError):
        web.IdentifyJobRequest(**params, recheck_siblings="true")
    req = web.IdentifyJobRequest(**params, depth="quick", recheck_siblings=True)
    with pytest.raises(HTTPException, match="逐题复核"):
        await web.start_identify_job(req)
    assert not web._JOBS
    for settings in [{}, {"depth": "deep", "recheck_siblings": True}]:
        req = web.IdentifyJobRequest(**params, **settings)
        job = await web.start_identify_job(req)
        record = web._JOBS[job["job_id"]]
        await asyncio.wait_for(record["queue"].get(), timeout=5)
        assert record["status"] == "completed", record["error"]
        result = record["result"]
        assert result["probe_stats"]["total_calls"] == 0
        assert result["identification"]["recheck_siblings"] == bool(settings)


def test_recheck_cli_requires_opt_in_and_rejects_quick(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from verityprobe import cli

    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(registry))
    runner = CliRunner()
    path = tmp_path / "output.json"
    args = [
        "identify",
        "--base-url",
        "mock://relay",
        "--model",
        "masked",
        "--api-key",
        "mock",
        "--provider",
        "mock",
        "--json-out",
        str(path),
    ]
    for extra in [[], ["--recheck-siblings"]]:
        result = runner.invoke(cli.app, [*args, *extra])
        assert result.exit_code == 0, result.output
        assert json.loads(path.read_text())["identification"]["recheck_siblings"] == bool(extra)
    bad = runner.invoke(cli.app, [*args, "--recheck-siblings", "--depth", "quick"])
    assert bad.exit_code != 0 and "标准或深度" in bad.output


def test_recheck_matches_literal_drop_one_calculation(narrow):
    import random

    rng = random.Random(20261222)
    flags = set()
    a, b, _ = narrow
    for _ in range(200):
        dist = [rng.randint(0, 1500) for _ in range(18)]
        competitor = [max(0, 2 * v + rng.randint(-400, 500)) for v in dist]
        for m, values in [(a, dist), (b, competitor)]:
            m.jsd_by_probe = {str(i): v / 10000 for i, v in enumerate(values)}
            m.jsd_distance = round(sum(values) / 180000, 4)
        # Remove each prompt explicitly instead of using the production sums.
        admit = True
        for i in range(18):
            left = sum(dist[:i] + dist[i + 1 :])
            right = sum(competitor[:i] + competitor[i + 1 :])
            if right < 2 * left or right - left < 17 * 400:
                admit = False
        flags.add(admit)
        assert bool(recheck(narrow).model_id) is admit
    assert flags == {False, True}


def test_missing_version_simulation_counts_every_call_as_an_error():
    from benchmarks.sibling_checks import simulations

    results = simulations("standard", repeats=2)
    assert results["present"]["queries"] == results["missing"]["queries"] > 0
    for setting in ("recheck", "default"):
        assert results["missing"][setting + "_correct"] == 0
        for key in ("present", "missing"):
            counts = results[key]
            assert counts["queries"] == sum(
                counts[f"{setting}_{suffix}"] for suffix in ("correct", "wrong", "abstained")
            )
