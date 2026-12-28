import json
import socket
from itertools import product

import pytest
from typer.testing import CliRunner

from benchmarks.choice_audit import audit, check_decks, solve
from verityprobe.cli import app
from verityprobe.models import LLMResponse
from verityprobe.probes import choice as lab

KINDS = [k for k in lab.KINDS for _ in range(8)]
GOOD = [1] * 24
WRONG = [2] * 24
Q = lab.decks("testing")[0][0]


def failures(*indices):
    return [2 if i in indices else 1 for i in range(24)]


def test_solve_and_reproduce():
    assert lab.decks("test") == lab.decks("test")
    assert check_decks(lab.decks("test")) < 320
    assert audit(6)["three_pair_bound"] < 0.05


@pytest.mark.parametrize("seed", ["", False, None, 0, "  "])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        lab.decks(seed)


@pytest.mark.parametrize(
    "text", ["", "A.", "a", "Ａ", "Answer A", "A\nB", "**B**", "B. B", "D\x00", "E", "AB"]
)
def test_reject_nonletter(text):
    assert lab.grade(Q, LLMResponse(text=text, finish_reason="STOP")) == lab.Mark.INVALID


def test_grade():
    for q in lab.decks("test")[0]:
        for v in "ABCD":
            m = lab.grade(q, LLMResponse(text=f" {v}\n", finish_reason="STOP"))
            assert m == (lab.Mark.CORRECT if v == q.answer else lab.Mark.WRONG)
    for args in (dict(truncated=True, finish_reason="STOP"), dict(finish_reason="MAX_TOKENS")):
        assert lab.grade(Q, LLMResponse(text=Q.answer, **args)) == lab.Mark.TRUNCATED
    for args in ({}, dict(raw_error="error", finish_reason="STOP"), dict(finish_reason="SAFETY")):
        assert lab.grade(Q, LLMResponse(text=Q.answer, **args)) == lab.Mark.ERROR


def test_direction_is_frozen_and_groups_matter():
    assert lab.compare(KINDS, GOOD, GOOD).result == "not_selected"
    assert lab.compare(KINDS, GOOD, failures(*range(8))).result == "not_selected"
    assert lab.compare(KINDS, GOOD, failures(1, 8, 16)).direction == 0
    for a, b, d in [(GOOD, failures(1, 2, 8, 16), 1), (failures(1, 2, 8, 16), GOOD, -1)]:
        trial = lab.compare(KINDS, a, b)
        assert trial.result == "selected" and trial.direction == d
        assert lab.compare(KINDS, a, b, direction=-d).result == "not_replicated"
    assert lab.compare(KINDS, GOOD, WRONG, direction=-1).result == "not_replicated"
    assert lab.compare(KINDS, WRONG, GOOD, direction=-1).result == "replicated"
    assert lab.compare(KINDS, GOOD, WRONG, blocked=True).result == "blocked"


def test_recheck_after_omissions():
    weak = lab.compare(KINDS, GOOD, failures(0, 1, 2, 8, 9, 16, 17), direction=1)
    assert weak.adjusted_p < 0.05 and weak.result == "not_replicated"
    assert lab.compare(KINDS, GOOD, failures(*range(8)), direction=1).result == "not_replicated"
    assert (
        lab.compare(KINDS, GOOD, failures(0, 1, 2, 8, 9, 16, 17, 18), direction=1).result
        == "replicated"
    )


@pytest.mark.parametrize("missing", [3, 4])
def test_missing_never_strengthens(missing):
    only4 = failures(1, 2, 8, 16)
    only4[20] = missing
    trial = lab.compare(KINDS, GOOD, only4)
    assert (trial.left_only, trial.missing, trial.result) == (4, 1, "not_selected")
    assert lab.compare(KINDS, GOOD, WRONG[:-5] + [missing] * 5).result == "incomplete"
    assert lab.compare(KINDS, GOOD, WRONG[:-4] + [missing] * 4).result == "selected"
    vote = lab.compare(KINDS, GOOD, WRONG[:-1] + [missing], direction=1)
    assert vote.adjusted_p == 3 * 25 / 2**24


@pytest.mark.parametrize("bad", [False, True, -1, 6, 100, 1.0, "1", None])
def test_invalid_mark(bad):
    with pytest.raises(ValueError):
        lab.compare(KINDS, GOOD, [bad] * 24)


def test_invalid_controls():
    for d in (42, False, True, 1.0, "1"):
        with pytest.raises(ValueError):
            lab.compare(KINDS, GOOD, WRONG, direction=d)
    for a, b in [(True, 1), (20, 5), (-1, 4), (2.0, 0)]:
        with pytest.raises(ValueError):
            lab.sign_tail(a, b)
    for marks in ([], GOOD[:-1], GOOD + [1]):
        with pytest.raises(ValueError):
            lab.compare(KINDS, GOOD, marks)
    with pytest.raises(ValueError):
        lab.compare(["order"] * 24, GOOD, WRONG)
    for marker in [0, 5]:
        assert lab.compare(KINDS, GOOD, [marker] + WRONG[1:]).result == "blocked"


def test_pattern_guard():
    for period in range(1, 5):
        for vals in product("ABCD", repeat=period):
            marks = list((vals * 24)[:24])
            assert lab.patterned(marks)
            marks[2] = None
            assert lab.patterned(marks)
    with pytest.raises(ValueError):
        lab.patterned(["X"] * 24)
    with pytest.raises(ValueError):
        lab.patterned(["A"] * 23)


def test_offline_cli(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    runner = CliRunner()
    cmd = ["probe-lab", "--choice"]
    for extra in ("--lexical", "--stops", "--paired-format"):
        assert runner.invoke(app, [*cmd, extra]).exit_code == 2
    assert "practice_only" not in json.loads(runner.invoke(app, cmd).stdout)
    data = json.loads(runner.invoke(app, [*cmd, "--examples", "--demo"]).stdout)
    assert data["offline"] and not data["requests_sent"]
    assert len({p["answer"] for p in data["practice_only"]}) == 3
    for p in data["practice_only"]:
        assert solve(p["text"]) == p["answer"]
    assert data["synthetic_only"] == dict(
        identical="not_selected",
        persistent="replicated",
        reversed="not_replicated",
        truncated="incomplete",
    )
