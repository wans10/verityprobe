"""Pure planning and counter tests. No model traffic."""

import hashlib
import json
import random
from dataclasses import replace
from itertools import product

import pytest

from benchmarks.paired_challenges import (
    PHASES,
    WIDTHS,
    Measurement,
    amounts,
    panel,
    plan,
    residuals,
)
from verityprobe.probes.reasoning_tasks import candidates

DIGESTS = {
    ("ledger", "screen"): "c983456d1cefb443d42630ad288c304f6ded83ac4e03547fc59199525889e8d0",
    ("ledger", "holdout"): "97390ea854dc3819dfedb952b9473008eb338a1cbcd2f2c9504d1cfb2054f83e",
    ("grid", "screen"): "c96315de379f7787a6ee1c4078b65fcf0d02d314c3a233eecb378ff6d0a2b194",
    ("grid", "holdout"): "8dc631ec2930358b76a911ba67262d1291d2384124cd3269088f39e840b35c09",
}


def test_independent_fixed_panels():
    old = {
        t.prompt
        for seed in (
            "transfer-01",
            "vendor-01",
            "compact-01",
            "confirm-ledger-02",
            "confirm-ledger-03",
            "confirm-ledger-04",
            20261225,
        )
        for t in candidates(seed)
    }
    seen = set()
    for task, phase in product(("grid", "ledger"), PHASES):
        group = panel(task, phase)
        raw = json.dumps([vars(t) for t in group], ensure_ascii=False, sort_keys=True).encode()
        assert hashlib.sha256(raw).hexdigest() == DIGESTS[task, phase]
        for i, t in enumerate(group):
            assert t.index == i and t.phase == phase and t.task == task
            assert t.prompt not in old | seen
            seen.add(t.prompt)
            if task == "ledger":
                assert t.copy_prompt.endswith("\n" + t.expected)
                assert t.copy_prompt not in old | seen
                seen.add(t.copy_prompt)
                assert len(json.loads(t.expected)) == WIDTHS[i]
                assert t.check("[1]") == "invalid"
                assert t.check(t.expected.replace(",", ", ")) == "invalid"
                assert t.check(json.dumps([0] * WIDTHS[i], separators=(",", ":"))) == "wrong"
            else:
                assert t.copy_prompt is None and t.check("0") == "wrong"
            assert t.check(t.expected) == "correct"
            assert t.check(t.expected, truncated=True) == "invalid"
            for x in (
                True,
                None,
                0,
                "",
                f" {t.expected}",
                t.expected + "\n",
                "[1,true]",
                "00",
                "[01,2]",
                "1.0",
                "[1.2,2]",
                "[-1,2]",
                "[1,null]",
                "[1,2,]",
                "[一,二]",
                "解答" + t.expected,
            ):
                assert t.check(x) == "invalid"
    assert len(seen) == 24
    assert plan() == {
        "offline": True,
        "requests_sent": 0,
        "panels": {"ledger": {"screen": 8, "holdout": 8}, "grid": {"screen": 4, "holdout": 4}},
    }
    with pytest.raises(ValueError):
        panel("grid", "tune")


def test_amount_boundaries():
    rows = [(1, 1, 9), (1, 2, 35), (1, 2, 35), (2, 1, 36), (3, 1, 37), (3, 2, 0), (4, 1, 5)]
    rng = random.Random(1)
    for _ in range(100):
        rng.shuffle(rows)
        assert amounts(rows, 4) == [33, 30, 0, 8]
    with pytest.raises(ValueError):
        amounts([*rows, (1, 2, 36)], 4)


def test_echo_length_is_not_evidence():
    flat = [
        Measurement("screen", i, n + 2, n, "correct", "correct")
        for i, n in enumerate((4, 6, 9, 15))
    ]
    assert residuals("screen", flat) is None
    varied = [replace(s, solve_output=s.solve_output + s.index) for s in flat]
    assert residuals("screen", varied) == (2, 3, 4, 5)
    assert residuals("holdout", varied) is None
    assert residuals("screen", varied[:-1]) is None
    assert residuals("screen", list(reversed(varied))) is None
    for field in ("copy_output", "solve_output"):
        for bad in (True, 2.1, -1, 2049, None, 0):
            assert residuals("screen", [replace(varied[0], **{field: bad}), *varied[1:]]) is None
    for field in ("solve_status", "copy_status"):
        for bad in ("invalid", "wrong", "truncated", "missing"):
            assert residuals("screen", [replace(varied[0], **{field: bad}), *varied[1:]]) is None
    assert residuals("screen", [replace(varied[0], solve_output=1), *varied[1:]]) is None
    assert residuals("screen", [replace(s, solve_output=50) for s in varied]) is None
    assert residuals("screen", [replace(s, copy_output=2) for s in varied]) is None
    assert residuals("screen", [None, *varied[1:]]) is None
