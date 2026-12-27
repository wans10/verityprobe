"""Offline scheduling contracts for the experimental rule pairs."""

import json
from collections import Counter
from itertools import combinations

import pytest
from test_blind_trial import response
from typer.testing import CliRunner

from benchmarks.rule_pair_audit import printed_answer
from verityprobe import blind_trial as lab
from verityprobe.cli import app
from verityprobe.probes.rule_pairs import KINDS, REVISION, generate

ONE = (("pulse", lab.HYDROGEN, lab.HELIUM),)
GEMINI = tuple(row for row in lab.COMPARISONS if row[0] == "tiles")
GROUP = (lab.HYDROGEN, lab.HELIUM, lab.NEON, lab.CARBON)
PANELS = tuple(row for row in lab.COMPARISONS if row[1:] == ONE[0][1:])


def staged_send(trial, grade):
    """Only use packets the scheduler has actually released."""
    seen = []
    while batch := trial.packets():
        assert len({p.prompt for p in batch}) == 1
        assert len({p.target for p in batch}) == len(batch)
        assert all(p.ticket not in seen for p in batch)
        for p in reversed(batch):
            assert p in trial.packets()
            entry = trial._slots[p.ticket]
            trial.submit(p.ticket, grade(entry))
            seen.append(p.ticket)
    return len(seen)


def test_one_round():
    assert REVISION == "rule-pairs-v2"
    for index in range(180):
        q = generate("pulse", "one-round", index)
        digits, rounds = q.prompts[0].splitlines()[1].split(" / ")
        assert rounds == "1" and len(digits) in (6, 7, 8)
        assert all(printed_answer(p) == q.answers[i] for i, p in enumerate(q.prompts))
        assert q.answers[0][0] == q.answers[1][0]
        assert q.answers[0] != q.answers[1]


@pytest.mark.parametrize(
    "value",
    [
        (),
        None,
        (ONE[0], ONE[0]),
        (("pulse", "unknown", lab.HELIUM),),
        (("tiles", lab.HELIUM, lab.HYDROGEN),),
    ],
)
def test_closed_comparisons(value):
    with pytest.raises(ValueError):
        lab.BlindTrial(comparisons=value)
    with pytest.raises(ValueError):
        lab.plan(value)


def test_precommit_and_sealed_schedule():
    trial = lab.BlindTrial(comparisons=ONE)
    assert len(trial.packets()) == 2
    p = lab.plan(ONE)
    assert (p["screen_prompts"], p["max_blind_prompts"], p["correction_count"]) == (16, 40, 10)
    assert p["blind_min_unopposed_wins"] == 8 and p["early_stop_default"]
    future = list(trial._slots)[2]
    with pytest.raises(ValueError, match="outside"):
        trial.submit(future, None)
    with pytest.raises(ValueError, match="pending"):
        trial.freeze()
    trial._comparisons = PANELS
    with pytest.raises(ValueError, match="policy"):
        trial.packets()
    with pytest.raises(ValueError):
        lab.BlindTrial(early_stop=1)


@pytest.mark.parametrize("failure", ["truncated", "invalid", "error", "missing", "unverified"])
@pytest.mark.parametrize("when", ["screen", "blind"])
def test_one_invalid_arm_stops_only_after_both_observations(failure, when):
    t = lab.BlindTrial(comparisons=ONE)
    if when == "blind":
        assert staged_send(t, lambda s: response(s, ok=s.packet.target == lab.HELIUM)) == 16
        assert t.freeze()["selected"] == 1
        with pytest.raises(ValueError, match="pending"):
            t.finish()
    a, b = t.packets()
    first = t._slots[a.ticket]
    actions = {
        "truncated": response(first, truncated=True),
        "invalid": response(first, text="not an answer"),
        "error": response(first, raw_error="sensitive"),
        "missing": None,
        "unverified": response(first, response_id=None),
    }
    t.submit(a.ticket, actions[failure])
    assert t.packets() == (b,)
    t.submit(b.ticket, response(t._slots[b.ticket]))
    assert not t.packets()
    skipped = list(t._slots)[2]
    with pytest.raises(ValueError, match="consumed"):
        t.submit(skipped, None)
    if when == "screen":
        assert t.freeze()["selected"] == 0
    result = t.finish()
    assert result["not_sent"] == (14 if when == "screen" else 38)
    assert result["early_stops"] == [
        {"stage": when, "kind": "pulse", "models": list(ONE[0][1:]), "reasons": [failure]}
    ]
    row = result["results"][0]
    assert row["status"] == ("not_selected" if when == "screen" else "incomplete")
    assert row.get("adjusted_p") is None
    assert all(token not in json.dumps(result) for token in (a.prompt, a.ticket, "sensitive"))
    totals = Counter()
    for m in result[when]:
        totals.update(m["status"])
    assert totals == {failure: 1, "correct": 1, "not_sent": result["not_sent"]}


@pytest.mark.parametrize("bad", [frozenset(s) for n in range(5) for s in combinations(GROUP, n)])
def test_every_shared_target_failure_subset(bad):
    trial = lab.BlindTrial(comparisons=GEMINI)
    first = {p.ticket for p in trial.packets()}
    assert len(first) == 4

    def feed(slot):
        return response(slot, truncated=slot.packet.target in bad and slot.packet.ticket in first)

    seen = staged_send(trial, feed)
    expected = [r for r in GEMINI if bad.isdisjoint(r[1:])]
    surviving = {m for _, a, b in expected for m in (a, b)}
    assert seen == 4 + 7 * len(surviving)
    assert trial.freeze()["selected"] == 0
    result = trial.finish()
    assert result["not_sent"] == 32 - seen
    assert len(result["early_stops"]) == 4 - len(expected)
    for vote in result["screen_votes"]:
        if bad.isdisjoint(vote["models"]):
            assert vote["ties"] == 4 and vote["missing"] == 0
        else:
            assert vote["missing"] >= 1


def test_survivor_can_still_win_validation():
    t = lab.BlindTrial(comparisons=GEMINI)

    def feed(slot):
        model = slot.packet.target
        return response(slot, ok=model == lab.HYDROGEN, truncated=model == lab.HELIUM)

    assert staged_send(t, feed) == 18
    assert t.freeze()["blind_prompts"] == 40
    assert staged_send(t, feed) == 40
    result = t.finish()
    assert result["results"][-1]["status"] == "reproduced"
    assert result["results"][-1]["adjusted_p"] == 10 / 1024
    assert result["not_sent"] == 14
    assert all(x["status"] == "not_selected" for x in result["results"][:-1])


def test_repeated_valid_reply_cancels_only_its_panel():
    trial = lab.BlindTrial(comparisons=(("scope", lab.OPUS, lab.HAIKU),))

    def constant(s):
        return response(s, text="9999") if s.packet.target == lab.OPUS else response(s)

    assert staged_send(trial, constant) == 6
    assert trial.freeze()["selected"] == 0
    report = trial.finish()
    assert report["early_stops"][0]["reasons"] == ["constant"]
    assert report["not_sent"] == 10


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("reverse", [False, True])
def test_agreement_with_bulk_on_identical_valid_replies(kind, reverse):
    row = next(r for r in lab.COMPARISONS if r[0] == kind)

    def run(early):
        t = lab.BlindTrial(comparisons=[row], early_stop=early)

        def score(s):
            ok = s.packet.target == row[1]
            return response(s, ok=not ok if t._stage == "blind" and reverse else ok)

        if early:
            assert staged_send(t, score) == 16
        else:
            for s in t._slots.values():
                t.submit(s.packet.ticket, score(s))
        receipt = t.freeze()
        assert receipt["selected"] == 1
        if early:
            assert staged_send(t, score) == 40
        else:
            for s in t._slots.values():
                t.submit(s.packet.ticket, score(s))
        result = t.finish()
        assert result["not_sent"] == 0 and not result["early_stops"]
        return result["results"]

    assert run(True) == run(False)


def test_rehearsal_and_cli():
    run = CliRunner().invoke(app, ["probe-lab", "--stops"])
    assert run.exit_code == 0
    doc = json.loads(run.stdout)
    assert doc["requests_sent"] == 0 and doc["offline"]
    tasks = doc["synthetic_stops"]
    assert [(s["simulated"], s["not_sent"]) for s in tasks.values()] == [(32, 0), (18, 14), (4, 28)]
    assert lab.plan(PANELS)["screen_prompts"] == 32
