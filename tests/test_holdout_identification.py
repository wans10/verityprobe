"""A disjoint query must not influence reference choice or exclusion controls."""

import copy
import json
import math
import socket
import sys
from pathlib import Path

import pytest

from benchmarks import holdout_identification as h
from benchmarks.version_drift import sample
from verityprobe.library import BUNDLED, decode_release
from verityprobe.public_registry import prepare_public, public_bytes
from verityprobe.registry import _compute_profile_sha256, enrollment_id
from verityprobe.stats import compute_self_split_half_jsd


def inventory():
    return {p.model_id: p for p in decode_release(BUNDLED.read_bytes()).profiles}


def fixtures():
    a = inventory()
    q = h.hide(next(iter(a.values())))
    expected, peer = list(a)[:2]
    rows = {
        k: {
            "verdict": "VERIFIED_GENUINE" if k == expected else "SUSPICIOUS_MODIFIED",
            "meter": "pass" if k in (expected, peer) else "fail",
            "short": "pass" if k == expected else "fail",
            "p": 0.5 if k == expected else 0.0001,
        }
        for k in a
    }
    return q, a, rows, expected, peer


@pytest.mark.parametrize(
    "value,chosen",
    [
        (0.0099, False),
        (0.01, True),
        (0.04, True),
        (0.05, True),
        (0.49, True),
        (1, True),
        (None, False),
        (math.nan, False),
        (True, False),
        (math.inf, False),
        (-0.1, False),
        (1.1, False),
    ],
)
def test_two_panels_preserve_primary_cutoff(value, chosen):
    q, a, rows, best, _ = fixtures()
    extra = copy.deepcopy(rows)
    extra[best]["p"] = value
    b = dict(reversed(a.items()))
    first = h.research_choice(q, a, b, rows, extra)
    rev = h.research_choice(q, b, a, extra, rows)
    assert first["first"] == rev["second"] == best
    assert first["joint"] == rev["joint"] == (best if chosen else None)
    if value == 0.04:
        assert h.research_choice(q, a, b, extra, extra)["joint"] is None


@pytest.mark.parametrize(
    "defect",
    [
        "one_count",
        "rival",
        "two_winners",
        "weak_sibling",
        "border",
        "warning",
        "missing",
        "incompatible",
        "no_tasks",
        "different_leader",
        "too_few",
        "tie",
        "same_id",
    ],
)
def test_abstain(defect):
    q, a, rows, best, peer = fixtures()
    b = copy.deepcopy(a)
    extra = copy.deepcopy(rows)
    if defect == "one_count":
        q.tokenizer.deltas["cjk_common"] += 1
    elif defect == "rival":
        extra[list(a)[-1]]["meter"] = "warn"
    elif defect == "two_winners":
        extra[peer] = copy.deepcopy(extra[best])
    elif defect == "weak_sibling":
        extra[peer]["short"] = "warn"
    elif defect == "border":
        extra[peer]["p"] = 0.00201
    elif defect == "warning":
        extra[best]["verdict"] = "SUSPICIOUS_MODIFIED"
    elif defect == "missing":
        del extra[peer]
    elif defect == "incompatible":
        q.sampling_settings = {**q.sampling_settings, "supports_temperature": True}
    elif defect == "no_tasks":
        q.stylometry.features.clear()
    elif defect == "different_leader":
        extra[best], extra[peer] = extra[peer], extra[best]
    elif defect == "too_few":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif defect == "tie":
        b[list(a)[-1]].tokenizer = q.tokenizer
    elif defect == "same_id":
        a[peer].model_id = b[peer].model_id = best
    assert h.research_choice(q, a, b, rows, extra)["joint"] is None


def test_reference_inventory_must_match():
    q, a, rows, _, peer = fixtures()
    b = copy.deepcopy(a)
    del b[peer]
    with pytest.raises(ValueError):
        h.research_choice(q, a, b, rows, rows)


def test_hide_does_not_copy_label():
    p = next(iter(inventory().values()))
    p.protocol_dna.echoed_models = [p.model_id]
    q = h.hide(p)
    assert q.family == "unknown" and q.source == "user" and not q.protocol_dna.echoed_models
    assert p.model_id not in q.model_dump_json()


def example(p, seed):
    # Synthetic labels only. Use the signed profile's public task and count controls.
    p = p.model_copy(deep=True)
    p.source = "user"
    p.profile_id = enrollment_id(p.family, p.model_id, p.depth)
    p.single_token = sample(seed).single_token
    p.self_jsd_baseline = compute_self_split_half_jsd(p.single_token)
    p.content_sha256 = _compute_profile_sha256(p)
    return p


def test_exclusions_recompute_with_remaining_profiles(monkeypatch):
    a = {k: example(p, i) for i, (k, p) in enumerate(inventory().items())}
    b = {k: example(p, i + 12) for i, (k, p) in enumerate(a.items())}
    k = next(iter(a))
    query = example(a[k], 99)
    observed = []

    def evaluate(q, one, two):
        assert one.keys() == two.keys()
        observed.append(set(one))
        return dict.fromkeys(["first", "second", "joint", "default"], "skip"), {}, {}

    monkeypatch.setattr(h, "evaluate", evaluate)
    summary = h.study(a, b, {k: query})
    assert observed == [set(a), set(a) - {k}, {i for i, p in a.items() if p.family != query.family}]
    assert all(n == 1 for n in summary["evaluated"].values())
    with pytest.raises(ValueError):
        h.study(a, a, {k: query})
    with pytest.raises(ValueError):
        h.study(a, b, {k: b[k]})
    with pytest.raises(ValueError):
        h.study(a, b, {k: a[k]})


def test_invalid_files_are_never_printed(tmp_path, monkeypatch, capsys):
    (tmp_path / "PRIVATE_SENTINEL").write_text("PRIVATE_SENTINEL")
    argv = ["check"]
    for name in ["primary", "secondary", "queries"]:
        argv.extend(["--" + name, str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        h.main()
    assert exc.value.code == 2
    cap = capsys.readouterr()
    assert "PRIVATE_SENTINEL" not in cap.out + cap.err


def write_set(root: Path, start: int, limit: int):
    for i, p in enumerate(list(inventory().values())[:limit]):
        profile = prepare_public(example(p, start + i))
        folder = root / profile.family
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (profile.profile_id + ".json")).write_bytes(public_bytes(profile))


def test_end_to_end_summary_only(tmp_path, monkeypatch, capsys):
    def deny(*args):
        pytest.fail("No network")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    argv = ["check"]
    for i, k in enumerate(["primary", "secondary", "queries"]):
        write_set(tmp_path / k, 10 * i, 1 if i == 2 else 6)
        argv.extend(["--" + k, str(tmp_path / k)])
    monkeypatch.setattr(sys, "argv", argv)
    h.main()
    raw = capsys.readouterr().out
    assert "gpt-" not in raw and "PRIVATE" not in raw and "cjk_" not in raw
    info = json.loads(raw)
    assert info["references"] == 6 and info["queries"] == 1
    for drop, group in info["results"].items():
        for r in group.values():
            assert sum(r.values()) == 1
            if drop != "all":
                assert r["right"] == 0
