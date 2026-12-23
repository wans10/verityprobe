"""Probe quality uses only existing counts. Validate it independently of scan outcomes."""

from __future__ import annotations

import itertools
import json
import random
import shutil
import subprocess
from collections import Counter
from statistics import fmean

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from verityprobe import cli
from verityprobe.models import FingerprintProfile, ProtocolDNA, SingleTokenDistribution
from verityprobe.probe_quality import measure_probes, usable_row
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.registry import FingerprintRegistry
from verityprobe.stats import (
    jensen_shannon_divergence,
    probe_quality_report,
    rank_probes_by_discriminative_power,
)


def row(key, counts, n=None):
    return SingleTokenDistribution(
        probe_id=key, counts=counts, total_trials=sum(counts.values()) if n is None else n
    )


def profile(name, family, entries, **updates):
    return FingerprintProfile(
        profile_id=name,
        model_id=name,
        display_name=name,
        family=family,
        provider="openai_compat",
        single_token={k: row(k, v) for k, v in entries.items()},
    ).model_copy(update=updates)


def pair():
    return [
        profile(
            "abc", "qwen", {"month_en": {"april": 18, "january": 2}, "fruit_en": {"apple": 10}}
        ),
        profile("def", "glm", {"month_en": {"may": 18, "january": 2}, "fruit_en": {"apple": 10}}),
    ]


def test_repeated_answers_rank_above_a_completely_disjoint_random_sample():
    a, b = pair()
    words = [
        "dog",
        "cat",
        "horse",
        "pig",
        "chicken",
        "monkey",
        "tiger",
        "lion",
        "fox",
        "elephant",
        "gorilla",
        "dolphin",
        "wolf",
        "cow",
        "shark",
        "duck",
        "hen",
        "camel",
        "goat",
        "mouse",
        "snake",
        "owl",
        "rabbit",
        "frog",
        "whale",
        "panda",
        "jaguar",
        "turtle",
        "deer",
        "moose",
        "donkey",
        "ant",
        "bee",
        "zebra",
        "bear",
        "parrot",
        "eagle",
        "otter",
        "crab",
        "goose",
    ]
    for p, values in [(a, words[:20]), (b, words[20:])]:
        p.single_token["animal_en"] = row("animal_en", dict.fromkeys(values, 1))

    def raw(key):
        return jensen_shannon_divergence(a.single_token[key].counts, b.single_token[key].counts)

    assert raw("animal_en") > raw("month_en") > 0.8
    ranking = rank_probes_by_discriminative_power([a, b])
    assert ranking == [("month_en", 0.8779), ("animal_en", 0.0), ("fruit_en", 0.0)]
    _, random_row, constant = probe_quality_report([a, b])["probes"]
    assert random_row["same_unseen"] == random_row["other_unseen"] == 1
    assert constant["same_unseen"] == constant["other_unseen"] == 0


def enumerate_rates(left, right):
    own, foreign = [], []
    for indices in itertools.combinations(range(len(left)), 7):
        seen = {left[i] for i in indices}
        own.append(fmean(v not in seen for i, v in enumerate(left) if i not in indices))
        foreign.append(fmean(v not in seen for v in right))
    return fmean(own), fmean(foreign)


def test_exact_expectation_matches_exhaustive_seven_draw_oracle():
    rng = random.Random(417803)
    for _ in range(45):
        left, right = [rng.choices("abcd", k=rng.randint(8, 11)) for _ in range(2)]
        data = {"qwen": [{"k": row("k", Counter(left))}], "glm": [{"k": row("k", Counter(right))}]}
        (score,) = measure_probes(data)
        rates = [enumerate_rates(left, right), enumerate_rates(right, left)]
        same, other = [fmean(values) for values in zip(*rates, strict=True)]
        assert score.same_unseen == pytest.approx(same, abs=1e-12)
        assert score.other_unseen == pytest.approx(other, abs=1e-12)
        assert score.gap == pytest.approx(other - same, abs=1e-12)


def test_history_with_identical_laws_has_near_zero_mean_excess():
    rng = random.Random(851932)
    gaps = []
    for _ in range(1200):
        rows = [{"k": row("k", Counter(rng.choices("abcdefghijkl", k=n)))} for n in (8, 20)]
        gaps.append(measure_probes({"qwen": rows[:1], "glm": rows[1:]})[0].gap)
    assert abs(fmean(gaps)) < 0.012


def test_family_and_model_weights_are_not_proportional_to_sample_volume():
    # Half the Qwen IDs give the same answer as GLM. Kimi gives a third answer.
    data = [
        profile("a", "qwen", {"fruit_en": {"apple": 1000}}),
        profile("b", "qwen", {"fruit_en": {"banana": 8}}),
        profile("c", "glm", {"fruit_en": {"apple": 10}}),
        profile("d", "kimi", {"fruit_en": {"orange": 12}}),
    ]
    orig = probe_quality_report(data)
    (score,) = orig["probes"]
    assert score["models"] == 4 and score["families"] == 3
    assert score["same_unseen"] == 0 and score["other_unseen"] == pytest.approx(5 / 6, abs=1e-6)
    for order in itertools.permutations(data):
        assert probe_quality_report(list(order)) == orig
    duplicate = data[0].model_copy(update={"model_id": " A ", "profile_id": "duplicate"})
    assert probe_quality_report([*data, duplicate])["probes"] == [score]


@pytest.mark.parametrize(
    "n,total,errors,ok",
    [
        (7, 7, 0, False),
        (8, 10, 2, True),
        (8, 11, 3, False),
        (8, 7, 0, False),
        (9, 10, 2, False),
        (10, 10, -1, False),
        (16, 20, 4, True),
        (15, 20, 5, False),
    ],
)
def test_minimum_counts_and_coverage(n, total, errors, ok):
    sample = row("key", {"answer": n}, total)
    sample.error_count = errors
    assert usable_row("key", sample) == ok
    assert not usable_row("wrong", sample)


@pytest.mark.parametrize("bad", [{"": 10}, {" ": 10}, {"a": 0, "b": 10}, {"a": -1, "b": 11}])
def test_bad_counts_cannot_support_a_score(bad):
    assert not usable_row("key", row("key", bad))


@pytest.mark.parametrize(
    "updates",
    [
        {"source": "demo"},
        {"provider": "mock"},
        {"family": "unknown"},
        {"model_id": " "},
        {"probe_pack_version": "different"},
        {"schema_version": "0.1"},
        {"protocol_dna": ProtocolDNA(constant_template_suspect=True)},
        {"protocol_dna": ProtocolDNA(mixed_backend_suspect=True)},
        {"sampling_settings": {"supports_temperature": True}},
        {"sampling_settings": {"reasoning_effort": None}},
        {"sampling_settings": {"supports_temperature": "false"}},
        {"sampling_settings": {"reasoning_effort": ["low"]}},
    ],
)
def test_incompatible_records_are_not_compared(updates):
    a, b = pair()
    assert not probe_quality_report([a, b.model_copy(update=updates)])["probes"]


def test_unknown_keys_bad_formats_and_conflicted_model_ids_are_excluded():
    a, b = pair()
    a.single_token["private_hint"] = b.single_token["private_hint"] = row(
        "private_hint", {"hidden": 10}
    )
    a.single_token["month_en"] = row("month_en", {"please wait": 20})
    report = probe_quality_report([a, b])
    assert [r["probe_id"] for r in report["probes"]] == ["fruit_en"]
    assert "private_hint" not in json.dumps(report)
    conflict = profile("other", "kimi", {"fruit_en": {"apple": 1}}, model_id=" AbC ")
    assert probe_quality_report([a, b, conflict])["probes"] == []


def test_best_cohort_counts_only_contributors_and_keeps_unknown_settings_separate():
    a, b = pair()
    disjoint = profile("extra", "kimi", {"letter_az_en": {"g": 10}})
    result = probe_quality_report([a, b, disjoint])
    assert result["models"] == result["families"] == 2
    settings = {"supports_temperature": True, "reasoning_effort": None}
    peers = [
        profile(f"id-{f}", f, {"color_en": {c: 10}}, sampling_settings=settings)
        for f, c in zip(("glm", "qwen", "kimi"), ("red", "blue", "cyan"), strict=True)
    ]
    combined = probe_quality_report([*peers, a, b, disjoint])
    assert combined["models"] == combined["families"] == 3
    assert [r["probe_id"] for r in combined["probes"]] == ["color_en"]


def test_mock_only_python_tools_do_not_leak_into_real_reports():
    sims = [p.model_copy(update=dict(provider="mock", source="demo")) for p in pair()]
    assert rank_probes_by_discriminative_power(sims)
    assert not probe_quality_report(sims)["probes"]
    assert (
        probe_quality_report([*sims, *pair()])["probes"] == probe_quality_report(pair())["probes"]
    )


def test_lower_than_natural_novelty_is_not_positive_evidence():
    profiles = [profile(f, f, {"fruit_en": {"apple": 7, "orange": 1}}) for f in ("glm", "kimi")]
    (score,) = probe_quality_report(profiles)["probes"]
    assert score["gap"] < 0 and rank_probes_by_discriminative_power(profiles) == [("fruit_en", 0.0)]


async def test_offline_cli_and_web_share_statistics_without_answers(tmp_path, monkeypatch):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: registry)
    runner = CliRunner()
    empty = runner.invoke(cli.app, ["probe-quality", "--json"])
    assert json.loads(empty.output)["probes"] == []
    assert "没有可比题目" in runner.invoke(cli.app, ["probe-quality"]).output
    for p in pair():
        registry.save_profile(p)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    result = runner.invoke(cli.app, ["probe-quality", "--json"])
    assert result.exit_code == 0
    assert "题目区分力" in runner.invoke(cli.app, ["probe-quality"]).output
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://test"
    ) as client:
        response = await client.get("/api/profiles")
        assert response.status_code == 200
        data = response.json()["probe_quality"]
    assert json.loads(result.output) == data == probe_quality_report(pair())
    assert not any(s in result.output for s in ["apple", "april", "january", "abc", "def"])
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before


def test_bilingual_quality_table_handles_untrusted_text_and_refresh(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Node needed for offline rendering")
    report = probe_quality_report(pair())
    script = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const data=JSON.parse(fs.readFileSync(0,"utf8"));
const items={};
const element=id=>items[id]??={textContent:"",innerHTML:"",open:false,hidden:false};
const document={getElementById:element,addEventListener(){}};
const ctx=vm.createContext({document,data});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
const render=()=>vm.runInContext("state.probeQuality=data;renderProbeQuality()",ctx);
const body=element("probeQualityContent"), box=element("probeQuality");
render();
assert.ok(!box.hidden && body.innerHTML.includes("同型号") && body.innerHTML.includes("+87.8"));
box.open=true;
vm.runInContext('state.lang="en"',ctx);
render();
assert.ok(box.open && body.innerHTML.includes("Same model") && body.innerHTML.includes("Other family"));
data.probes[0].label_en="<img src=x>";
data.probes[0].gap=-0.25;
render();
assert.ok(!body.innerHTML.includes("<img") && body.innerHTML.includes("&lt;img") && body.innerHTML.includes("-25.0"));
assert.ok(body.innerHTML.includes("width:0%"));
data.probes=[];
render();
assert.ok(body.textContent.includes("80%"));
data.total_profiles=0;
render();
assert.ok(box.hidden && !box.open && !body.innerHTML);
"""
    subprocess.run(
        ["node", "-e", script, str(web.STATIC_DIR / "app.js")],
        cwd=tmp_path,
        input=json.dumps(report),
        text=True,
        check=True,
    )


def test_probe_audit_never_changes_standard_or_focused_scan_plans():
    def schedule():
        return [
            (tuple(p.probe_id for p in prompts), repeats)
            for focused in (True, False)
            for prompts, repeats in [get_probes_for_depth("standard", focused=focused)]
        ]

    original = schedule()
    probe_quality_report(pair())
    assert schedule() == original and all(len(ids) * n == 180 for ids, n in original)


def test_panel_selection_never_uses_held_out_answers():
    from benchmarks import probe_replay
    from benchmarks.focus_replay import TASKS

    languages = ["en", "zh"]
    keys = [
        f"{topic}.{lang}"
        for topic in (
            *TASKS,
            "num10-random",
            "coin-flip",
            "color-favorite",
            "coord-color",
            "coord-city",
            "num-favorite",
        )
        for lang in languages
    ]
    labels = {"a": "qwen", "b": "glm", "c": "google", "d": "mistral"}
    blocks = {k: {key: [k] * 30 for key in keys} for k in labels}
    original = probe_replay.plans(blocks, labels, keys, languages, 17)
    # Only answers in the primary cohort change. The panel for testing it
    # must be frozen while the independently computed diagnostic can change.
    for name in ["a", "b"]:
        for key in keys:
            if key.startswith(("letter-random", "city-random")):
                blocks[name][key] = ["same"] * 30
    changed = probe_replay.plans(blocks, labels, keys, languages, 17)
    assert original["primary"]["selected"] == changed["primary"]["selected"]
    assert original["primary"]["held_gap"] != changed["primary"]["held_gap"]
    assert original["extra"]["selected"] != changed["extra"]["selected"]
    for group in changed.values():
        assert len(set(group["selected"])) == 12
        assert Counter(k.rsplit(".", 1)[1] for k in group["selected"]) == {"en": 6, "zh": 6}


def test_simulated_panels_keep_slots_and_budget(monkeypatch):
    from benchmarks import probe_replay
    from verityprobe.probes.single_token import CONSTRAINED_PROBES, PROBE_BY_ID

    seen = []

    def inspect(target, reference):
        assert sum(row.total_trials for row in target.values()) == 180
        assert sum(row.total_trials for row in reference.values()) == 180
        assert target.keys() == reference.keys()
        assert {PROBE_BY_ID[k].lang for k in target.keys() & CONSTRAINED_PROBES} == {"en", "zh"}
        seen.append(len(target))
        return "INCONCLUSIVE"

    monkeypatch.setattr(probe_replay, "verdict", inspect)
    data = probe_replay.simulations(73, 1, [0, 10, 100])
    assert seen == [18, 12, 12] * 12
    assert data["results"][-1]["replaced"] == 4 * 180
    for result in data["results"]:
        assert result["trials"] == result["ranked_inconclusive"] == 4
        assert result["gained"] == result["lost"] == 0
    with pytest.raises(ValueError):
        probe_replay.simulations(42, 0, [0])


@pytest.mark.parametrize("wrong", [None, False, 3.1, -2])
def test_invalid_unvalidated_counts_are_skipped(wrong):
    sample = row("k", {"v": 10})
    sample.counts["bad"] = wrong
    assert not usable_row("k", sample)
