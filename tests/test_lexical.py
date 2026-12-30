"""Independent negative controls for the offline preference experiment."""

import json
import socket
from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random

import pytest
from typer.testing import CliRunner

from benchmarks.lexical_audit import audit, controls, survives_two
from benchmarks.rule_pair_audit import historical_prompts
from verityprobe.cli import app
from verityprobe.models import LLMResponse
from verityprobe.probes import lexical as lab
from verityprobe.probes.single_token import PROBE_BY_ID


def panel(prefix):
    return tuple((prefix + str(i),) * 4 for i in range(16))


def test_question_inventory_is_balanced_and_separate():
    q = lab.QUESTIONS
    assert len({p.key for p in q}) == len({p.text for p in q}) == len(q) == 16
    assert set(Counter((p.lang, p.kind) for p in q).values()) == {2}
    assert len(set(p.kind for p in q)) == 4 and set(p.lang for p in q) == {"en", "zh"}
    assert {p.text for p in q}.isdisjoint(
        historical_prompts() | {p.prompt for p in PROBE_BY_ID.values()}
    )
    assert not set(PROBE_BY_ID) & {p.key for p in q}
    assert all(
        len(p.text) < 160
        and not any(
            label in p.text.lower() for label in ("gemini", "helium", "carbon", "neon", "hydrogen")
        )
        for p in q
    )


@pytest.mark.parametrize(
    "key,text,normalized",
    [
        ("bird", " Finch\n", "finch"),
        ("bird", "Two words", None),
        ("bird", "**Finch**", None),
        ("bird", "ERROR", None),
        ("bird", "HTTP 503", None),
        ("bird", "Sorry", None),
        ("bird", "\x00", None),
        ("lantern", "Lantern", None),
        ("station", "站台", None),
        ("rain", "春", None),
        ("rain", "秋天", "秋天"),
        ("shop", "苹果，", None),
        ("shop", "一二三四五", None),
        ("dirty", "has_edits", "has_edits"),
        ("dirty", "class", None),
        ("dirty", "hasEdits", None),
        ("unique", "seen_ids\nother", None),
        ("dirty", "a" * 49, None),
    ],
)
def test_strict_word_formats(key, text, normalized):
    q = next(q for q in lab.QUESTIONS if q.key == key)
    assert lab.normalize(q, LLMResponse(text=text, finish_reason="STOP")) == normalized


@pytest.mark.parametrize(
    "change",
    [
        {"raw_error": "error"},
        {"finish_reason": "MAX_TOKENS"},
        {"finish_reason": None},
        {"truncated": True},
    ],
)
def test_incomplete_cannot_vote(change):
    answer = LLMResponse(text="finch", finish_reason="STOP").model_copy(update=change)
    assert lab.normalize(lab.QUESTIONS[0], answer) is None
    assert lab.normalize(lab.QUESTIONS[0], None) is None


def test_no_signal_for_noise_and_same_answers():
    assert lab.gap(tuple("abcd"), tuple("efgh")) == 0
    assert lab.gap(tuple("aaaa"), tuple("bbbb")) == 48
    assert lab.gap(tuple("abcd"), tuple("abcd")) == -12
    assert lab.gap(("a",) * 3, (None,) * 4) is None
    assert not lab.screen(panel("a"), panel("a")).selected
    assert not lab.screen((("x",) * 4,) * 16, panel("d")).selected
    with pytest.raises(ValueError):
        lab.screen(panel("z")[:-1], panel("a"))


def test_locked_selection_missing_reverse_and_symmetry():
    a, b = panel("alpha"), panel("beta")
    pick = lab.screen(a, b)
    assert pick.indices == tuple(range(16)) and "alpha" not in repr(pick)
    x, y = panel("alpha"), panel("beta")
    ok = lab.validate(pick, x, y)
    assert ok.status == "replicated" and ok.corrected_p == 3 / 65536
    assert lab.validate(lab.screen(b, a), y, x) == ok
    assert lab.validate(pick, y, x).status == "not_replicated"
    assert lab.validate(pick, x, x).status == "not_replicated"
    assert lab.validate(pick, ((None,) * 4, *x[1:]), y).status == "incomplete"
    assert lab.validate(pick, (("constant",) * 4,) * 16, y).status == "invalid"
    with pytest.raises(ValueError):
        lab.validate(replace(pick, indices=pick.indices[:-1]), x, y)
    with pytest.raises(ValueError):
        lab.margins(a[0], b[0], (None,) * 4, y[0])


def test_missing_is_not_used_to_change_selection_or_direction():
    a, b = panel("a"), panel("b")
    for n in (5, 6):
        pick = lab.screen(a, b[:n] + a[n:])
        assert len(pick.indices) == n and pick.selected == (n == 6)
        missing = ((None,) * 4,) * (16 - n)
        result = lab.validate(pick, a[:n] + missing, b[:n] + missing)
        assert result.status == ("replicated" if n == 6 else "not_selected")
    # Every direction agrees, but the sample on the right is not closer
    # to its own training panel. A sign test alone would be misleading.
    ambiguous = tuple((v[0], v[0], v[0], w[0]) for v, w in zip(a, b, strict=True))
    r = lab.validate(lab.screen(a, b), a, ambiguous)
    assert r.corrected_p < lab.ALPHA and r.status == "not_replicated"


@pytest.mark.parametrize("wins,losses", [(True, 0), (1.0, 2), (-1, 1), (16, 1), (0, -1)])
def test_invalid_sign_inputs(wins, losses):
    with pytest.raises(ValueError):
        lab.sign_tail(wins, losses)


def test_pair_deletion_against_exhaustive_recomputation():
    rng = Random(457621)
    for n in range(6, 17):
        for _ in range(16):
            scores = tuple((rng.randrange(-12, 32), rng.randrange(-12, 32)) for i in range(n))

            def passed(omit, scores=scores):
                remaining = [s for i, s in enumerate(scores) if i not in omit]
                wins = sum(a + b > 0 for a, b in remaining)
                losses = sum(a + b < 0 for a, b in remaining)
                return lab.sign_tail(wins, losses) <= lab.ALPHA and all(
                    sum(xs) > max(xs) for xs in zip(*remaining, strict=True)
                )

            assert survives_two(scores) == all(passed(p) for p in combinations(range(n), 2))


def test_audit_and_cli_offline(monkeypatch):
    def reject(*a, **kw):
        pytest.fail("offline CLI made an outbound call")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setattr(socket, "getaddrinfo", reject)
    output = audit()
    assert output["math"] == dict(screen_pairs=225, distance_quartets=50625, sign_sequences=131071)
    assert output["requests_sent"] == 0 and len(output["existing"]) == 18
    assert output["controls"] == controls()
    for state, counts in output["controls"]["counts"].items():
        assert sum(counts.values()) == 300
        assert output["controls"]["after_two"][state] <= counts.get("replicated", 0)
    with pytest.raises(ValueError):
        controls(0)
    runner = CliRunner()
    result = runner.invoke(app, ["probe-lab", "--lexical", "--examples", "--demo"])
    assert result.exit_code == 0
    x = json.loads(result.stdout)
    assert x["offline"] and x["requests_sent"] == 0 and x["screen_prompts"] == 256
    assert (
        len(x["questions_preview"]) == 16 and x["synthetic_controls"]["reverse"] == "not_replicated"
    )
    assert runner.invoke(app, ["probe-lab", "--lexical", "--stops"]).exit_code == 2
