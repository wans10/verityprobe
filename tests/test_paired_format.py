import json
import socket
from collections import Counter

import pytest
from typer.testing import CliRunner

from benchmarks.paired_format_audit import audit
from verityprobe.cli import app
from verityprobe.models import LLMResponse
from verityprobe.probes import paired_format as lab


def test_schedule_and_exhaustive_audit():
    assert audit()["status_patterns"] == 625
    assert lab.schedule() == lab.PANEL
    for q, p in zip(lab.PANEL[:32], lab.PANEL[32:][::-1], strict=True):
        assert (q.task, q.cell, q.repeat, p.repeat) == (p.task, p.cell, 0, 1)
        assert q.text.splitlines()[::2] == p.text.splitlines()[::2]
        assert [t[2:] for t in q.text.splitlines()[1].split(" | ")] == [
            t[2:] for t in p.text.splitlines()[1].split(" | ")
        ][::-1]
        if q.cell % 2 == 0:
            assert all(x != y for x, y in zip(q.accepted, p.accepted, strict=True))
        else:
            assert all(len(x) == 2 for x in q.accepted)
    for j in range(4):
        assert Counter(
            q.text.splitlines()[1].split(" | ")[j][0] for q in lab.PANEL
        ) == dict.fromkeys("ABCD", 16)


@pytest.mark.parametrize(
    "args,expected",
    [
        (dict(finish_reason="MAX_TOKENS"), 2),
        (dict(finish_reason="STOP", truncated=True, raw_error="partial"), 2),
        (dict(finish_reason="SAFETY"), 4),
        (dict(), 4),
        (dict(finish_reason="STOP", raw_error="failed"), 4),
    ],
)
def test_partial_and_blocked_never_count(args, expected):
    for q in lab.PANEL:
        assert lab.measure(q, LLMResponse(text=q.accepted[0], **args)) == (expected, None)


@pytest.mark.parametrize(
    "text", ["", "A.", "a", "A\nB", "Ａ", "A. 座椅", "**行李**", "行李。", "queue"]
)
def test_strict(text):
    for q in lab.PANEL:
        assert lab.measure(q, LLMResponse(text=text, finish_reason="STOP")) == (3, None)


@pytest.mark.parametrize("invalid", [None, True, False, 1.0, "1", -1, 5])
def test_invalid_states(invalid):
    with pytest.raises(ValueError):
        lab.summarize([invalid] * 64)
    if invalid is not None:
        with pytest.raises(ValueError):
            lab.repeat_counts([invalid] * 64, [0] * 64)


def test_missing_and_bad_length():
    for n in (0, 63, 65):
        with pytest.raises(ValueError):
            lab.summarize([1] * n)
        with pytest.raises(ValueError):
            lab.repeat_counts([1] * 64, [0] * n)
    assert lab.summarize([4] * 64)["zh_vs_en"]["right_minus_left"] is None


def test_semantic_index_not_letter():
    answers = [
        lab.measure(q, LLMResponse(text=" " + q.accepted[0] + "\n", finish_reason="STOP"))[1]
        for q in lab.PANEL
    ]
    assert lab.repeat_counts(answers, [1] * 64) == [[8, 8, 8]] * 4
    assert lab.repeat_counts(answers, [0] * 64) == [[8, 8, 0]] * 4
    assert lab.repeat_counts(answers, [q.repeat for q in lab.PANEL]) == [[8, 0, 0]] * 4
    assert (
        lab.repeat_counts(answers, [None if q.task == 2 else 2 for q in lab.PANEL])
        == [[7, 7, 7]] * 4
    )


def test_offline_cli(monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    cmd = ["probe-lab", "--paired-format"]
    runner = CliRunner()
    for extra in ("--lexical", "--stops"):
        assert runner.invoke(app, [*cmd, extra]).exit_code == 2
    base = json.loads(runner.invoke(app, cmd).stdout)
    assert base["offline"] and base["requests_sent"] == 0 and "synthetic_only" not in base
    data = json.loads(runner.invoke(app, [*cmd, "--examples", "--demo"]).stdout)
    assert len(data["prompts"]) == 64
    summary = data["synthetic_only"]
    assert summary["han_vs_letter"]["right_minus_left"] == 0.5
    assert summary["zh_vs_en"]["right_minus_left"] == 0
    assert summary["cells"]["zh_han"]["complete_tasks"] == 0
    assert summary["cells"]["zh_letter"]["complete_tasks"] == 8
