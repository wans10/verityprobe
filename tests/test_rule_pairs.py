"""Reconstruct solutions from the rendered inputs, independent of generator helpers."""

from itertools import product

import pytest

from benchmarks.rule_pair_audit import audit, printed_answer, sign_check
from verityprobe.probes import rule_pairs as rp


@pytest.mark.parametrize("kind", rp.KINDS)
def test_oracles_and_displayed_prompts(kind):
    for i in range(80):
        q = rp.generate(kind, "printed-check", i)
        assert q == rp.generate(kind, "printed-check", i)
        assert q.language == ("en" if i % 2 else "zh")
        assert q.prompts[0].splitlines()[-1] == q.prompts[1].splitlines()[-1]
        assert sum(a != b for a, b in zip(*q.answers, strict=True)) >= 2
        assert tuple(printed_answer(prompt) for prompt in q.prompts) == q.answers


@pytest.mark.parametrize("kind,arm", list(product(rp.KINDS, range(2))))
def test_strict_grading(kind, arm):
    item = rp.generate(kind, "unit", 2)
    answer = item.answers[arm]
    assert item.grade(arm, answer) == "correct"
    assert item.grade(arm, item.answers[1 - arm]) == "opposite"
    wrong = next(
        c * len(answer)
        for c in ("ABC" if kind in {"tiles", "rewrite"} else "012")
        if c * len(answer) not in item.answers
    )
    assert item.grade(arm, wrong) == "wrong"
    for bad in (
        "",
        None,
        123,
        False,
        "*" + answer,
        answer + "\n",
        answer + " ",
        answer[:-1],
        answer.lower() + "!",
        "答案" + answer,
        "１２３４",
        "[1,2,3,4]",
        "<html>",
    ):
        assert item.grade(arm, bad) == "invalid"
    for bad_arm in (True, False, -1, 2, "0"):
        with pytest.raises(ValueError):
            item.grade(bad_arm, answer)


def test_no_public_identity_or_seed_labels():
    for kind in rp.KINDS:
        for prompt in rp.generate(kind, "private-test", 3).prompts:
            assert not any(
                x in prompt.lower()
                for x in (
                    "private-test",
                    "holdout",
                    "blind",
                    "claude",
                    "gemini",
                    "model",
                    "haiku",
                    "opus",
                    "helium",
                )
            )


def test_reject_invalid_and_conflicting_sources(monkeypatch):
    for args in [
        ("unknown", "test", 0),
        ("tiles", "", 0),
        ("rewrite", None, 0),
        ("scope", "test", True),
        ("pulse", "test", -1),
    ]:
        with pytest.raises(ValueError):
            rp.generate(*args)
    monkeypatch.setattr(
        rp, "_pulse", lambda *_: ("test", "", ("a", "b"), "", lambda _: ("1", "2"), "0")
    )
    with pytest.raises(ValueError, match="oracle disagreement"):
        rp.generate("pulse", "test", 2)
    monkeypatch.setattr(
        rp, "_pulse", lambda *_: ("test", "", ("a", "b"), "", lambda _: ("1", "1"), "0")
    )
    with pytest.raises(ValueError, match="contrasting"):
        rp.generate("pulse", "test", 2)


def test_development_audit():
    results = audit(10)
    assert results["cases"] == 40 and results["verified_prompts"] == 80
    assert results["previous_prompts_checked"] > 60
    rows = sign_check()
    assert sum(row["sequences"] for row in rows) == 2047
    assert [row["passed"] for row in rows] == [0] * 8 + [1] * 3
    assert max(row["union_bound"] for row in rows) == 0.0390625
    with pytest.raises(ValueError):
        audit(3)
