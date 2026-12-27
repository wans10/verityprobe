"""Deterministic oracles and split-sample checks. No network."""

import pytest

from benchmarks.task_candidates import NAMES, VARIANTS, Candidate, candidates, score, screen
from verityprobe.models import LLMResponse


@pytest.mark.parametrize("seed", range(12))
def test_oracles_and_strict_scoring(seed):
    items = list(candidates(seed))
    assert len({item.prompt for item in items}) == 16
    assert {(item.name, item.variant) for item in items} == {
        (n, v) for n in NAMES for v in VARIANTS
    }
    for item in items:
        answer = str(item.answer)
        assert score(item, LLMResponse(text=f" {answer}\n")) is True
        assert score(item, LLMResponse(text=str(item.answer + 1))) is False
        assert score(item, LLMResponse(text=answer, truncated=True)) is None
        assert score(item, LLMResponse(text=answer, raw_error="HTTP 503")) is None
        for text in [
            "",
            "Please wait",
            "-1",
            "１２",
            "0" + answer,
            answer + ".00",
            answer + " or 2",
            "The answer is " + answer,
            "1" * 5000,
            "1\n2",
            "2e2",
            "<html>503</html>",
        ]:
            assert score(item, LLMResponse(text=text)) is None


def test_fixed_set_and_distinct_validation_variants():
    items = list(candidates())
    assert items == list(candidates())
    assert [i.answer for i in items] == [
        97,
        84,
        98,
        78,
        87,
        59,
        28,
        119,
        20,
        44,
        24,
        35,
        196,
        253,
        211,
        262,
    ]
    assert score(Candidate("queue", 0, "", 429), LLMResponse(text="429")) is True


@pytest.mark.parametrize(
    ("last", "replicated", "missing", "reversed_count"),
    [
        ((True, False), 4, 0, 0),
        ((True, True), 3, 0, 0),
        ((None, False), 3, 1, 0),
        ((False, True), 3, 0, 1),
    ],
)
def test_validation_is_never_used_for_selection(last, replicated, missing, reversed_count):
    a = {(n, v): True for n in NAMES for v in VARIANTS}
    b = dict.fromkeys(a, False)
    a["grid", 3], b["grid", 3] = last
    assert screen(a, b) == dict(
        selected=4, reproduced=replicated, missing=missing, reversed=reversed_count
    )
    a["queue", 1] = None
    b["ledger", 0] = True
    assert screen(a, b)["selected"] == 2
    b["grid", 3] = 1
    with pytest.raises(ValueError):
        screen(a, b)
    del b["grid", 3]
    with pytest.raises(ValueError):
        screen(a, b)
