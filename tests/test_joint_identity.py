"""Deterministic controls for public-label alignment and separate Arena splits."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks import arena_transfer as arena
from benchmarks import joint_identity as joint
from verityprobe.models import FingerprintProfile, IdentificationDecision, IdentificationMatch


def test_pinned_jsonl_and_zip(tmp_path, monkeypatch):
    raw = tmp_path / "normalized.jsonl"
    raw.write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="pinned"):
        joint.verify_short(raw)
    monkeypatch.setattr(joint, "SHORT_SHA256", hashlib.sha256(raw.read_bytes()).hexdigest())
    joint.verify_short(raw)
    archive = tmp_path / "archive.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr(joint.short.MEMBER, raw.read_bytes())
    joint.verify_short(archive)


def test_label_intersection_never_guesses_version_or_supplier():
    names = {"openai/gpt": "openai", "z-ai/glm": "glm", "google/gemma-4": "google"}
    refs = [SimpleNamespace(model_id=k, family=v) for k, v in names.items()]
    panel = dict.fromkeys([*names, "gpt", "openai/gpt-2025-01-01", "OpenAI/GPT"])
    assert joint.align(refs, panel) == names
    with pytest.raises(ValueError, match="Ambiguous"):
        joint.align(refs + [refs[0]], panel)
    refs[0].family = "qwen"
    with pytest.raises(ValueError, match="Inconsistent"):
        joint.align(refs, panel)


def test_ranking_hides_request_name_and_retains_unpaired_entrants(monkeypatch):
    query = FingerprintProfile(
        profile_id="target",
        display_name="secret-label",
        model_id="openai/x",
        provider="openai",
        family="openai",
    )
    refs = [query, query.model_copy(update={"model_id": "qwen/y"})]

    def check(blind, gallery):
        assert [r.model_id for r in gallery] == ["openai/x", "qwen/y"]
        assert blind.model_id == blind.family == "unknown"
        assert blind.profile_id != "target" and not blind.display_name
        return [], []

    monkeypatch.setattr(joint, "rank_candidate_models", check)
    assert dict(joint.rankings(refs, [query], {"openai/x": "openai"})) == {"openai/x": []}
    assert query.model_id == "openai/x"


def test_calibration_uses_only_disjoint_labels_and_variants():
    labels = {"openai/a": "openai", "openai/b": "openai", "qwen/c": "qwen"}
    data = {
        k: {(pid, s): "the cat and I!" * (pid + 1) for pid in range(12) for s in ("1", "2", "3")}
        for k in [*labels, "cal"]
    }
    # Query labels have no second variant, calibration label has no third.
    for k, row in data.items():
        for key in list(row):
            if key[1] == ("3" if k == "cal" else "2"):
                del row[key]
    prompts = list(range(12))
    original, base = joint.style_scores(data, prompts, labels)
    data["openai/a"][0, "3"] = "a completely different response"
    now, rows = joint.style_scores(data, prompts, labels)
    assert original == now and base != rows
    assert base == joint.style_scores(data, prompts, labels, change_topic=True)[1]
    data["cal"][0, "2"] = "the the the"
    changed, fixed = joint.style_scores(data, prompts, labels)
    assert changed != now and fixed == rows


@pytest.mark.parametrize(
    "reason",
    [
        "single_family",
        "ambiguous_model",
        "sampling_mismatch",
        "conflicting_model_id",
        "no_sibling",
        "weak_match",
    ],
)
def test_style_cannot_override_rejections(reason):
    d = IdentificationDecision(reason=reason, model_margin=0.2)
    assert not any(joint.identify(d, "a", {"a": 0, "b": 1}, 1).values())


def test_confirm_is_distinct_from_coverage_and_promotion():
    baseline = IdentificationDecision(model_id="a", reason="distinct_candidate")
    assert joint.identify(baseline, "a", {"b": 0.1, "c": 0.2}, 1) == dict(
        short="a", covered=None, confirm=None, joint=None
    )
    assert joint.identify(baseline, "a", {"a": 0.1, "b": 0.1}, 1) == dict(
        short="a", covered="a", confirm=None, joint=None
    )
    assert joint.identify(baseline, "a", {"a": 0.1, "b": 0.11}, 1)["confirm"] == "a"
    assert joint.identify(baseline, "a", {"a": 0.1, "b": 0.5}, 0.05)["joint"] is None
    near = IdentificationDecision(
        reason="narrow_model_margin", model_margin=0.2, family="openai", level="family"
    )
    assert joint.identify(near, "a", {"a": 0.1, "b": 0.11}, 1)["joint"] is None
    assert joint.identify(near, "a", {"a": 0.1, "b": 0.2}, 1) == dict(
        short=None, covered=None, confirm=None, joint="a"
    )
    near.model_margin = 0
    assert joint.identify(near, "a", {"a": 0.1, "b": 0.2}, 1)["joint"] is None


def test_remove_from_both_sources_and_recompute_family_and_model_decisions():
    names = {"a": "openai", "b": "openai", "c": "qwen", "d": "qwen"}

    def match(name, sim):
        return IdentificationMatch(
            profile_id=name,
            model_id=name,
            display_name=name,
            family=names[name],
            composite_similarity=sim,
            jsd_distance=1 - sim,
            shared_probes=12,
            paired_answers=120,
            permutation_p=0.9,
            compatible=sim > 0.9,
            sufficient_data=True,
        )

    ranked = {k: [match(k, 1)] + [match(r, 0.1) for r in names if r != k] for k in names}
    distances = {k: {m: float(k != m) for m in names} for k in names}
    stats = joint.compare(ranked, names, 1, distances)
    assert stats["results"]["joint"] == dict(
        correct=4, wrong=0, abstained=0, missing_id=0, missing_family=0, sibling_mix=0, other_mix=0
    )
    assert stats["results"]["short"]["sibling_mix"] == stats["sibling_mix"] == 4
    assert stats["results"]["short"]["other_mix"] == stats["other_mix"] == 8
    # Removing a can make c the top choice in both modalities.
    ranked["a"] = [match("a", 1), match("c", 0.99), match("b", 0.2), match("d", 0.1)]
    distances["a"]["c"] = 0.05
    stats = joint.compare(ranked, names, 1, distances)
    assert stats["results"]["joint"]["missing_id"] == 1
    assert stats["results"]["joint"]["missing_family"] == 0
    del distances["a"]["c"]
    with pytest.raises(ValueError, match="Incomplete"):
        joint.compare(ranked, names, 1, distances)


def message(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def battle(i):
    return dict(
        language="zh-Hant",
        is_code=True,
        category_tag={"math_v0.1": {"math": True}},
        evaluation_session_id=str(i),
        model_a="alpha",
        model_b="beta",
        conversation_a=[
            message("user", f"Question {i}"),
            message("assistant", f"PRIVATE {i} " + "the " * 95),
        ],
        conversation_b=[
            message("user", f"Question {i}"),
            message("assistant", f"PRIVATE {i} " + "a! " * 105),
        ],
    )


def test_arena_excludes_duplicates_overlaps_and_partial_conversations():
    first = battle(1)
    repeated = battle(2)
    repeated["evaluation_session_id"] = "1"
    duplicate = battle(3)
    duplicate["conversation_b"][1] = first["conversation_b"][1]
    mismatch = battle(4)
    mismatch["conversation_a"][0] = message("user", "changed")
    image = battle(5)
    image["conversation_a"][0]["content"][0]["type"] = "image"
    short = battle(6)
    short["conversation_b"][1] = message("assistant", "...")
    counts, groups = arena.collect([first, repeated, duplicate, mismatch, image, short])
    assert counts == dict(rows=6, tagged=6, session=1, duplicate=1, ineligible=3, retained=1)
    assert {k: len(v) for k, v in groups.items()} == {"zh": 1, "math": 1, "code": 1}


def test_arena_split_keeps_both_answers_together_and_is_reproducible():
    _, data = arena.collect(battle(i) for i in range(60))
    pairs = data["zh"]
    panel = arena.split(pairs, 0)
    assert panel == arena.split(list(reversed(pairs)), 0)
    for key in panel["alpha"]:
        assert panel["alpha"][key].split()[1] == panel["beta"][key].split()[1]
    assert len({v.split()[1] for v in panel["alpha"].values()}) == 12
    stats = arena.evaluate(pairs)
    assert stats["queries"] == 10 and stats["correct"]["multilingual"] == 10
    assert "PRIVATE" not in json.dumps(stats)
    with pytest.raises(ValueError):
        arena.split(pairs[:5], 0)


def test_arena_avoids_order_bias_on_ties_and_handles_zero_words():
    assert np.isfinite(arena.multilingual("...")).all()
    _, groups = arena.collect(battle(i) for i in range(60))
    identical = [(k, m, a, n, a) for k, m, a, n, _ in deepcopy(groups["zh"])]
    stats = arena.evaluate(identical, repeats=1)
    for key in ["current", "english", "multilingual"]:
        assert stats["correct"][key] == 0
        assert stats["correct"][key + "_ties"] == 2


def test_existing_control_calls_real_ranking_with_vectors_only(monkeypatch):
    names = {"openai/a": "openai", "openai/b": "openai", "qwen/c": "qwen"}
    refs = [
        FingerprintProfile(
            profile_id=id_, model_id=id_, display_name=id_, provider="openai", family=family
        )
        for id_, family in {**names, "openai/unpaired": "openai"}.items()
    ]
    panel = {
        k: {
            (p, s): ("REFERENCE " if s == "1" else "QUERY ") * 12
            for p in range(6)
            for s in ("1", "3")
        }
        for k in names
    }
    captured = []
    rank = joint.rank_candidate_models

    def observe(target, candidates):
        captured.append((target, candidates))
        return rank(target, candidates)

    monkeypatch.setattr(joint, "rank_candidate_models", observe)
    counts = joint.existing_scores(refs, refs, names, panel, range(6))
    assert counts["abstained"] == len(names) == len(captured)
    for target, candidates in captured:
        assert target.model_id == "unknown" and not target.stylometry.sample_outputs
        assert (
            target.stylometry.features["avg_chars_norm"]
            < candidates[0].stylometry.features["avg_chars_norm"]
        )
        assert not candidates[-1].stylometry.features
        assert "REFERENCE" not in candidates[0].model_dump_json()
    assert all(not r.stylometry.features for r in refs)
