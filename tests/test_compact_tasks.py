"""Check the offline plan, including the boundary between training and validation."""

import socket

import pytest

from benchmarks.compact_tasks import Pair, evaluate, panel, plan, screen
from verityprobe.probes.reasoning_tasks import candidates
from verityprobe.reasoning import tasks


def test_fresh_panels_and_order(monkeypatch):
    def reject(*args):
        pytest.fail("the planner must stay offline")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    expected = plan()
    assert expected["claude"]["max_requests_for_pair"] == 8
    assert expected["gemini"]["max_requests_for_pair"] == 16
    previous = {t.prompt for t in tasks()} | {t.prompt for t in candidates()}
    for family, kinds in (("claude", ["queue"]), ("gemini", ["queue", "ledger"])):
        cases = panel(family)
        assert [(t.name, t.variant) for t in cases] == [(k, i) for k in kinds for i in range(4)]
        assert not previous.intersection(t.prompt for t in cases)
        assert cases == panel(family)
    with pytest.raises(ValueError):
        panel("other")


def test_holdout_is_never_training_data():
    first = [Pair(99, 49), Pair(120, 40), Pair(100, 48)]
    direction = screen(first)
    assert direction == "left"
    assert screen([Pair(p.right, p.left) for p in first]) == "right"
    assert evaluate(direction, Pair(99, 49)) == "reproduced"
    assert evaluate("right", Pair(49, 99)) == "reproduced"
    assert evaluate(direction, Pair(98, 49)) == "weaker"
    assert evaluate(direction, Pair(40, 100)) == "reversed"
    assert evaluate(direction, None) == "unverified"
    assert evaluate(None, Pair(100, 20)) == "not_selected"
    assert screen([*first[:2], None]) is None
    assert screen([Pair(98, 49), *first[1:]]) is None
    assert screen([Pair(30, 10), Pair(300, 90), Pair(400, 100)]) is None
    with pytest.raises(ValueError):
        screen([*first, Pair(400, 10)])
    with pytest.raises(ValueError):
        screen(first[:2])
    with pytest.raises(ValueError):
        evaluate("unknown", None)


@pytest.mark.parametrize("value", [None, True, -1, 0, 2049, "1", 1.1])
def test_invalid_output_rejected(value):
    with pytest.raises(ValueError):
        Pair(value, 1)
    with pytest.raises(ValueError):
        Pair(1, value)
