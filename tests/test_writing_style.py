"""Small synthetic checks for the offline EQ-Bench replay. No corpus download."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from itertools import permutations
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks import writing_style as ws
from verityprobe.models import ProtocolDNA
from verityprobe.stats import fuse_verification_verdict


def dataset():
    runs = {}
    for group in ("qwen", "deepseek", "google/gemini-"):
        for number in range(4):
            name = f"{group}/m{number}"
            variants = {}
            for slot in ws.SLOTS:
                tasks = {}
                for pid in range(1, 15):
                    key = str(pid)
                    modifier = f"variant{slot}"
                    text = f"PRIVATE {len(runs)}-{slot}-{key} " + ("the " * pid + "a! ") * (
                        number + 1
                    )
                    tasks[key] = dict(
                        prompt_id=key,
                        base_prompt=f"Write {pid}",
                        seed_modifiers=[modifier],
                        test_model=name,
                        status="completed",
                        error=None,
                        iteration_index=int(slot),
                        results_by_modifier={
                            modifier: dict(
                                generation_failed=False, model_response=text, raw_judge_text="JUDGE"
                            )
                        },
                    )
                variants[slot] = tasks
            runs[name] = dict(status="completed", test_model=name, creative_tasks=variants)
    return runs


def task(data, pid):
    return data["qwen/m0"]["creative_tasks"]["2"][str(pid)]


def test_complete_case_filter_checks_prompts_modifiers_answers_and_run_status():
    data = dataset()
    data["a"] = {"test_model": "openai/x", "status": "running"}
    data["b"] = {"test_model": "unknown/x", "status": "completed"}
    task(data, 1)["base_prompt"] = "Different"
    task(data, 2)["results_by_modifier"]["variant2"]["model_response"] = " "
    task(data, 3)["results_by_modifier"]["variant2"]["generation_failed"] = True
    del data["qwen/m0"]["creative_tasks"]["1"]["4"]
    altered = task(data, 5)
    altered["seed_modifiers"] = ["other"]
    altered["results_by_modifier"] = {"other": altered["results_by_modifier"]["variant2"]}
    task(data, 6)["error"] = "timeout"
    task(data, 7)["status"] = "running"
    panel, info = ws.collect(data)
    assert info["families"] == {"qwen": 4, "deepseek": 4, "gemini": 4}
    assert info["failed"] == 4
    assert info["changed"] == [1, 5]
    assert info["incomplete"] == [2, 3, 4, 6, 7]
    assert info["answers"] == 12 * 7 * 3
    assert all(len(row) == 21 for row in panel.values())


@pytest.mark.parametrize(
    "error", ["label", "prompt", "iteration", "modifier", "duplicate", "copied"]
)
def test_cross_label_and_repeated_samples_are_rejected(error):
    data = dataset()
    t = task(data, 1)
    if error == "duplicate":
        data["extra"] = data["qwen/m0"]
    elif error == "copied":
        task(data, 2)["results_by_modifier"] = t["results_by_modifier"]
    elif error == "modifier":
        t["seed_modifiers"] = ["unexpected"]
    else:
        t[dict(label="test_model", prompt="prompt_id", iteration="iteration_index")[error]] = (
            "wrong"
        )
    with pytest.raises(ValueError):
        ws.collect(data)


def test_archive_is_pinned_and_report_contains_no_response_or_judge_text(tmp_path, monkeypatch):
    archive = tmp_path / "example.zip"
    with ZipFile(archive, "w") as out:
        out.writestr(ws.MEMBER, json.dumps(dataset()))
    with pytest.raises(ValueError, match="pinned"):
        ws.read_archive(archive)
    monkeypatch.setattr(ws, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    report = ws.run(archive)
    assert report["coverage"]["answers"] == 12 * 14 * 3
    assert "PRIVATE" not in json.dumps(report) and "JUDGE" not in json.dumps(report)
    assert report["transfer"]["results"]["six"]["queries"] == 4
    for part in ("full", "prefix_600", "transfer"):
        group = report[part]
        for key in ("current", "six", "selected", "all", "unseen"):
            d = group["results"][key]
            assert d["queries"] == d["same"]
            assert d["same"] + d["sibling"] + d["other"] == sum(
                p["testing"] ** 2 for p in group["plans"]
            )
            assert d["accepted_correct"] <= d["accepted"] <= d["queries"]
        total = sum((Counter(v) for v in group["selected_by_family"].values()), Counter())
        assert all(group["results"]["selected"][k] == v for k, v in total.items())


def test_selection_and_thresholds_are_independent_of_test_answers_and_variant_three():
    panel, info = ws.collect(dataset())
    train, test = ws.folds(panel)
    assert ws.folds(list(reversed(panel))) == (train, test)
    assert not set(train) & set(test)
    assert len(train) + len(test) == len(panel)
    before = ws.evaluate(panel, info["prompts"], [(train, test)])
    changed = deepcopy(panel)
    for name, rows in changed.items():
        for key in rows:
            if name in test or key[1] == "3":
                rows[key] = "the same"
    after = ws.evaluate(changed, info["prompts"], [(train, test)])
    assert before["plans"] == after["plans"]
    assert after["results"]["selected"]["ties"] == len(test)
    assert after["results"]["selected"]["accepted"] == 0
    with pytest.raises(ValueError, match="disjoint"):
        ws.evaluate(panel, info["prompts"], [(train, train)])
    with pytest.raises(ValueError, match="12"):
        ws.evaluate(panel, info["prompts"][:6], [(train, test)])


def test_ranking_abstains_on_ties_and_rechecks_after_removal():
    assert ws.choose(np.array([0, 0, 1]), 1) is None
    assert ws.choose(np.array([0.1]), 1) is None
    assert ws.choose(np.array([0.11, 0.50]), 0.1) is None
    assert ws.choose(np.array([0.8, 1.0]), 0.8) == 0
    assert ws.choose(np.array([0.81, 1.0]), 1) is None
    names = ["openai/a", "openai/b", "qwen/a", "qwen/b"]
    d = np.array(
        [[0.1, 0.1, 0.2, 0.6], [0.2, 0.1, 0.3, 0.4], [0.5, 0.6, 0.1, 0.4], [0.5, 0.7, 0.45, 0.1]]
    )
    counts = ws.summarize(d, names, 0.25)
    assert counts["ties"] == 1 and counts["id_correct"] == 3
    assert (
        counts["same_alerts"] == 0 and counts["sibling_alerts"] == 2 and counts["other_alerts"] == 7
    )
    assert counts["wrong_if_id_removed"] == 2 and counts["wrong_if_family_removed"] == 1
    assert counts["other_id_within_cutoff"] == 2


def test_one_answer_replacement_matches_independent_nested_loop():
    rng = np.random.default_rng(20261223)
    direct, query = rng.random((2, 7, 6, 5))
    calibration = rng.random((25, 6))
    threshold = 0.36
    scale = np.median(calibration, axis=0)
    high = np.quantile(np.max(calibration / scale, axis=1), 0.95, method="inverted_cdf")
    actual = ws.mixed_scores(direct, query, threshold, calibration)

    def flags(i, answers):
        return {
            "mean": np.linalg.norm(direct[i].mean(axis=0) - answers.mean(axis=0)) > threshold,
            "peak": max(np.linalg.norm(direct[i] - answers, axis=1) / scale) > high,
        }

    for key, result in actual.items():
        expected = Counter()
        for i, j in permutations(range(len(query)), 2):
            for k in range(6):
                altered = query[i].copy()
                altered[k] = query[j, k]
                old = flags(i, query[i])[key]
                new = flags(i, altered)[key]
                expected.update(
                    mixtures=1,
                    clean_alerts=int(old),
                    alerts=int(new),
                    new_alerts=int(new and not old),
                    lost_alerts=int(old and not new),
                )
        expected.update(
            clean_queries=7, clean_alarms=sum(int(flags(i, query[i])[key]) for i in range(7))
        )
        assert result == expected


def test_high_style_match_alone_does_not_authenticate():
    verdict, _, _, layers, *_ = fuse_verification_verdict(
        {"available": False},
        {"available": False},
        {"available": True, "similarity": 1.0},
        ProtocolDNA(),
    )
    style = next(item for item in layers if item.name == "stylometry")
    assert verdict == "INCONCLUSIVE" and style.status == "pass"
    assert "无法确认身份" in style.summary_zh and "cannot confirm identity" in style.summary_en
