"""Independent small-panel oracle, privacy, exclusion and diagnostic regression tests."""

import itertools
import json
import math
import socket
import sys
from collections import Counter
from copy import deepcopy

import pytest

from benchmarks import pooled_identification as p
from benchmarks.version_drift import sample
from verityprobe.library import BUNDLED, decode_release
from verityprobe.models import SingleTokenDistribution
from verityprobe.public_registry import prepare_public, public_bytes
from verityprobe.registry import _compute_profile_sha256, enrollment_id
from verityprobe.stats import compute_self_split_half_jsd


def tiny(words):
    return {
        str(i): SingleTokenDistribution(
            probe_id=str(i), total_trials=len(data), counts=dict(Counter(data))
        )
        for i, data in enumerate(words)
    }


@pytest.mark.parametrize(
    "left,right,prior",
    [
        (["ab", "aa", "bb"], ["abbb", "bbcc", "aabb"], ["aaab", "abbb", "bbbb"]),
        (["a", "b", "a"], ["ba", "aa", "bc"], ["ab", "bb", "aa"]),
        (["aa", "aa", "aa"], ["bbbb"] * 3, ["aaaa"] * 3),
    ],
)
def test_exact_tail_with_unequal_group_sizes(left, right, prior):
    observed = 0
    options = []
    for q, r, other in zip(left, right, prior, strict=True):
        pooled = q + r
        weights = {
            w: round(
                8 * math.log1p((other.count(w) / len(other)) / (pooled.count(w) / len(pooled)))
            )
            for w in set(pooled)
        }
        assert len(set(weights.values())) > 1
        observed += sum(weights[w] for w in q)
        options.append(
            [
                sum(weights[w] for w in allocation)
                for allocation in itertools.combinations(pooled, len(q))
            ]
        )
    sums = [sum(x) for x in itertools.product(*options)]
    assert p.direction(tiny(left), tiny(right), tiny(prior)) == sum(
        x >= observed for x in sums
    ) / len(sums)


def test_no_varying_or_too_few_prompts():
    a = tiny(["a"] * 3)
    b = tiny(["bb"] * 3)
    assert p.direction(a, b, tiny(["abb"] * 3)) is None
    assert p.direction(a, b, tiny(["aa", "aa", "abb"])) is None
    assert p.direction(a, b, {}) is None
    a["1"].counts["a"] = 0
    assert p.direction(a, b, b) is None


@pytest.mark.parametrize("bad", [0, -1, True, None, 1.1])
def test_invalid_rival_count(bad):
    a = tiny(["aa"] * 3)
    with pytest.raises(ValueError):
        p.contrast(a, a, a, bad)


def fixture():
    refs = list(decode_release(BUNDLED.read_bytes()).profiles)

    def make(ref, i):
        profile = ref.model_copy(deep=True)
        profile.source = "user"
        profile.profile_id = enrollment_id(ref.family, ref.model_id, ref.depth)
        profile.single_token = sample(i).single_token
        profile.self_jsd_baseline = compute_self_split_half_jsd(profile.single_token)
        profile.content_sha256 = _compute_profile_sha256(profile)
        return profile

    a = {x.model_id: make(x, i) for i, x in enumerate(refs)}
    b = {x.model_id: make(x, 10 + i) for i, x in enumerate(refs)}
    return make(refs[0], 99), a, b


def test_pool_counts_are_independent_and_symmetric():
    q, a, b = fixture()
    x, y = a[q.model_id], b[q.model_id]
    pair = p.merge(x, y)
    assert pair == p.merge(y, x)
    assert sum(r.total_trials for r in pair.values()) == 360
    for k, r in pair.items():
        assert r.counts == Counter(x.single_token[k].counts) + Counter(y.single_token[k].counts)
        assert r.counts is not x.single_token[k].counts
    with pytest.raises(ValueError):
        p.merge(x, deepcopy(x))
    y.sampling_settings["reasoning_effort"] = "high"
    with pytest.raises(ValueError):
        p.merge(x, y)


@pytest.mark.parametrize(
    "defect",
    [
        "same_ref",
        "query_is_ref",
        "invalid",
        "missing",
        "incompatible",
        "shortfall",
        "different_family",
        "not_unique",
        "counts",
        "template",
        "unstable",
        "trials",
        "missing_usage",
        "one_family",
        "unpaired",
    ],
)
def test_bad_controls_abstain(defect):
    q, a, b = fixture()
    k = q.model_id
    if defect == "same_ref":
        b[k] = deepcopy(a[k])
    elif defect == "query_is_ref":
        q = deepcopy(b[k])
    elif defect == "invalid":
        row = next(iter(q.single_token.values()))
        row.counts["value"] = 123
    elif defect == "missing":
        del a[k]
    elif defect == "incompatible":
        q.sampling_settings["reasoning_effort"] = "high"
    elif defect == "shortfall":
        q.stylometry.features = {}
    elif defect == "different_family":
        b[k].family = "unknown"
    elif defect == "not_unique":
        a["alias"] = deepcopy(a[k])
        b["alias"] = deepcopy(b[k])
    elif defect == "counts":
        b[k].tokenizer.deltas["digits_long"] += 1
    elif defect == "template":
        b[k].protocol_dna.constant_template_suspect = True
    elif defect == "unstable":
        q.protocol_dna.mixed_backend_suspect = True
    elif defect == "trials":
        next(iter(q.single_token.values())).total_trials = 9
    elif defect == "missing_usage":
        q.tokenizer.available = False
    elif defect == "one_family":
        a = {k: v for k, v in a.items() if v.family == q.family}
        b = {k: b[k] for k in a}
    elif defect == "unpaired":
        del a[k], b[k]
    assert p.analyze(q, a, b)["candidate"] is None


@pytest.mark.parametrize(
    "veto,isolated,expected",
    [
        ("VERIFIED_GENUINE", False, "supported"),
        ("SUSPICIOUS_MODIFIED", True, "review"),
        ("SUSPICIOUS_MODIFIED", False, "ambiguous"),
        ("INCONCLUSIVE", True, "ambiguous"),
        ("FAKE_SPOOFED", True, "ambiguous"),
    ],
)
def test_no_alert_overwrite(veto, isolated, expected, monkeypatch):
    q, a, b = fixture()
    real = q.model_id

    def mock_measure(item, ref, group):
        assert item.model_id == "hidden"
        return {"verdict": veto if group is a else "VERIFIED_GENUINE"}

    def mock_pool(item, ref, *args):
        return {"clean": ref.model_id == real, "separated": ref.model_id != real}

    monkeypatch.setattr(p, "measure", mock_measure)
    monkeypatch.setattr(p, "pooled_check", mock_pool)
    monkeypatch.setattr(p, "_isolated", lambda *args: isolated)
    row = p.analyze(q, a, b)
    assert row["reason"] == expected
    assert row["review"] == (expected == "review")
    assert row["comparisons"][real]["first"] == veto
    assert row["candidate"] == (None if expected == "ambiguous" else real)


def test_exclusion_denominators_and_no_reuse(monkeypatch):
    q, a, b = fixture()
    seen = []

    def sample_call(query, one, two):
        assert one.keys() == two.keys()
        seen.append(len(one))
        return {"candidate": None, "review": False}

    monkeypatch.setattr(p, "analyze", sample_call)
    info = p.study(a, b, {q.model_id: q})
    assert seen == [6, 5, 4]
    assert all(c["skip"] == 1 for c in info["results"].values())
    with pytest.raises(ValueError):
        p.study(a, b, {q.model_id: b[q.model_id]})


def test_offline_cli_does_not_print_model_or_answers(tmp_path, capsys, monkeypatch):
    q, a, b = fixture()
    argv = ["benchmark"]
    for folder, items in (("primary", a), ("secondary", b), ("queries", {q.model_id: q})):
        root = tmp_path / folder
        for profile in items.values():
            safe = prepare_public(profile)
            child = root / safe.family
            child.mkdir(parents=True, exist_ok=True)
            (child / (safe.profile_id + ".json")).write_bytes(public_bytes(safe))
        argv.extend(["--" + folder, str(root)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("Unexpected network"))
    p.main()
    raw = capsys.readouterr().out
    assert q.model_id not in raw and "answer" not in raw and "http" not in raw
    result = json.loads(raw)
    assert result["evaluated"] == {"all": 1, "without_id": 1, "without_family": 1}
    assert result["results"]["without_id"]["skip"] == 1
    assert result["results"]["without_family"]["skip"] == 1
