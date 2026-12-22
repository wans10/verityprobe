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
