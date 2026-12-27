"""Bulk replay, shuffled submissions and manufactured responses. Staged mode has separate tests."""

import hashlib
import json
import socket
from collections import Counter
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from verityprobe import blind_trial as lab
from verityprobe.cli import app
from verityprobe.models import LLMResponse
from verityprobe.probes.rule_pairs import KINDS, generate


def response(slot, ok=True, **changes):
    values = dict(
        text=slot.case.answers[slot.arm if ok else 1 - slot.arm],
        response_id="private-ID-" + slot.packet.ticket,
        finish_reason="end_turn" if slot.packet.target.startswith("claude-") else "STOP",
        echoed_model="ignore-this-echo",
        prompt_tokens=987654321,
    )
    return LLMResponse(**(values | changes))


def fill(trial, results="LLLL", reverse=False):
    """Vary only scope. L/R are one successful model, T both, X neither, M missing."""
    idx = {}
    slots = list(trial._slots.values())
    for slot in reversed(slots) if reverse else slots:
        case = slot.case
        outcome = "T" if case.kind != "scope" else results[idx.setdefault(case.case_id, len(idx))]
        label = "L" if slot.packet.target == lab.OPUS else "R"
        if outcome == "M" and label == "R" and slot.arm == 0:
            continue
        trial.submit(slot.packet.ticket, response(slot, outcome in ("T", label)))


def examine(trial, size):
    slots = list(trial._slots.values())
    packets = trial.packets()
    assert len(slots) == len(packets) == len({p.ticket for p in packets})
    assert len({(p.target, p.prompt) for p in packets}) == len(slots)
    assert all(set(vars(p)) == {"prompt", "ticket", "target"} for p in packets)
    mid = len(slots) // 2

    def cases(items):
        return {(s.packet.target, s.case.case_id): s.arm for s in items}

    first, second = cases(slots[:mid]), cases(slots[mid:])
    assert len(first) == mid and first == {k: 1 - v for k, v in second.items()}
    assert set(Counter((s.case.kind, s.packet.target, s.arm) for s in slots[:mid]).values()) == {
        size // 2
    }
    assert set(
        Counter((s.case.kind, s.packet.target, s.case.language) for s in slots).values()
    ) == {size}
    for kind in {s.case.kind for s in slots}:
        items = [s for s in slots if s.case.kind == kind]
        assert len({s.case.case_id for s in items}) == size
        assert len({answer for s in items for answer in s.case.answers}) == 2 * size
    return {s.case.case_id for s in slots}


def test_schedule_pairing_holdout_and_disclosure():
    trial = lab.BlindTrial(early_stop=False)
    practice = {generate(k, "practice", i).case_id for k in KINDS for i in (0, 1)}
    with pytest.raises(ValueError):
        trial.finish()
    plan = lab.plan()
    assert plan["screen_prompts"] == len(trial.packets()) == 96
    assert plan["max_blind_prompts"] == 240
    assert len(plan["comparisons"]) == 10
    assert {m for _, a, b in plan["comparisons"] for m in (a, b)} == {
        lab.NEON,
        lab.CARBON,
        lab.HELIUM,
        lab.HYDROGEN,
        lab.OPUS,
        lab.HAIKU,
    }
    assert (plan["screen_min_unopposed_wins"], plan["blind_min_unopposed_wins"]) == (3, 8)
    first = examine(trial, 4)
    assert first.isdisjoint(practice)
    old = trial.packets()[0]
    fill(trial)
    assert not trial.packets()
    receipt = trial.freeze()
    assert receipt["selected"] == 1 and receipt["blind_prompts"] == 40
    assert all(s.case.kind == "scope" for s in trial._slots.values())
    second = examine(trial, 10)
    assert second.isdisjoint(practice | first)
    with pytest.raises(ValueError):
        trial.freeze()
    with pytest.raises(ValueError):
        trial.submit(old.ticket, None)
    fill(trial, "L" * 10, reverse=True)
    report = trial.finish()
    for k in ("commitment", "blind_manifest"):
        assert len(receipt[k]) == 64 and report[k] == receipt[k]
    for secret in (
        old.ticket,
        old.prompt,
        "private-ID-",
        "ignore-this-echo",
        "987654321",
        "https://",
        "answers",
        "response_id",
    ):
        assert secret not in json.dumps(report, ensure_ascii=False)
    assert not trial._slots and not trial._seen_ids and not trial._texts
    assert sum(row["status"] == "not_selected" for row in report["results"]) == 9
    for method in (trial.finish, trial.freeze, trial.packets):
        with pytest.raises(ValueError):
            method()


@pytest.mark.parametrize(
    "screen,blind,status,p",
    [
        ("LLLT", "LLLLLLLLTT", "reproduced", 10 / 256),
        ("RRRX", "RRRRRRRRTT", "reproduced", 10 / 256),
        ("LLLL", "LLLLLLLTTT", "no_separation", 10 / 128),
        ("LLLL", "LLLLLLLLLR", "no_separation", 110 / 1024),
        ("LLLL", "RRRRRRRRTT", "reversed", 1.0),
        ("LLLL", "TTTTTXXXXX", "no_separation", 1.0),
        ("LLLL", "LLLLLLLLLM", "incomplete", None),
        ("LLLR", "", "not_selected", None),
        ("LLLM", "", "not_selected", None),
        ("LLTT", "", "not_selected", None),
    ],
)
@pytest.mark.parametrize("swap", [0, 1])
def test_frozen_direction_and_thresholds(monkeypatch, screen, blind, status, p, swap):
    trial = lab.BlindTrial(early_stop=False)
    fill(trial, screen)
    monkeypatch.setattr(lab.secrets, "randbelow", lambda _: swap)
    receipt = trial.freeze()
    assert bool(receipt["selected"]) == bool(blind)
    if blind:
        fill(trial, blind, reverse=True)
    else:
        with pytest.raises(ValueError):
            trial.packets()
    monkeypatch.setattr(lab.secrets, "randbelow", lambda _: 1 - swap)
    doc = trial.finish()
    assert doc["screen_votes"][0]["wins"] == [screen.count("L"), screen.count("R")]
    row = doc["results"][0]
    assert row["status"] == status and row.get("adjusted_p") == p
    if blind:
        assert row["screen_leader"] == (lab.OPUS if screen[0] == "L" else lab.HAIKU)
        assert row["wins"] == blind.count(screen[0])
        assert row["missing"] == blind.count("M")


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"truncated": True}, "truncated"),
        ({"finish_reason": "MAX_TOKENS"}, "truncated"),
        ({"finish_reason": "max_tokens"}, "truncated"),
        ({"finish_reason": "stop"}, "unverified"),
        ({"finish_reason": "STOP"}, "unverified"),
        ({"finish_reason": None}, "unverified"),
        ({"response_id": " "}, "unverified"),
        ({"text": "Please wait"}, "invalid"),
        ({"text": ""}, "invalid"),
        ({"raw_error": "private-error"}, "error"),
        (None, "missing"),
    ],
)
def test_one_bad_observation_voids_the_pair(change, reason):
    trial = lab.BlindTrial(early_stop=False)
    fill(trial)
    trial.freeze()
    for i, s in enumerate(trial._slots.values()):
        reply = (
            response(s, s.packet.target == lab.OPUS)
            if i
            else (response(s, **change) if change else None)
        )
        trial.submit(s.packet.ticket, reply)
    result = trial.finish()
    row = result["results"][0]
    assert row["status"] == "incomplete" and row["missing"] == 1
    assert sum(t["status"].get(reason, 0) for t in result["blind"]) == 1
    assert "private-error" not in json.dumps(result)


def test_consumed_ticket_and_id_replay_across_phases():
    trial = lab.BlindTrial(early_stop=False)
    original = next(iter(trial._slots.values()))
    with pytest.raises(ValueError):
        trial.submit(original.packet.ticket, {})
    fill(trial)
    with pytest.raises(ValueError, match="consumed"):
        trial.submit(original.packet.ticket, None)
    trial.freeze()
    with pytest.raises(ValueError, match="duplicate response"):
        trial.submit(trial.packets()[0].ticket, response(original))
    with pytest.raises(ValueError):
        trial.finish()


@pytest.mark.parametrize(
    "mutation", ["screen_slots", "blind_slots", "order", "votes", "choice", "summary"]
)
def test_phase_receipts_fail_closed(mutation):
    trial = lab.BlindTrial(early_stop=False)
    fill(trial)
    if mutation == "screen_slots":
        trial._slots.popitem()
        with pytest.raises(ValueError, match="schedule"):
            trial.freeze()
    else:
        trial.freeze()
        fill(trial, "L" * 10)
        if mutation == "choice":
            trial._selected = ()
        if mutation == "votes":
            trial._votes[0]["ties"] = 5
        if mutation == "summary":
            trial._screen.clear()
        if mutation == "blind_slots":
            key = next(iter(trial._slots))
            slot = trial._slots[key]
            trial._slots[key] = replace(slot, arm=1 - slot.arm)
        if mutation == "order":
            trial._slots = dict(reversed(trial._slots.items()))
        with pytest.raises(ValueError, match="changed"):
            trial.finish()
    with pytest.raises(ValueError):
        trial.finish()


@pytest.mark.parametrize("failure", ["case", "practice", "ticket", "collision"])
def test_malformed_schedule_rejected(monkeypatch, failure):
    q = generate("scope", "practice" if failure == "practice" else "dev", 0)
    if failure == "ticket":
        monkeypatch.setattr(lab.secrets, "token_hex", lambda n: "X" * n)
    elif failure == "collision":
        monkeypatch.setattr(
            lab, "generate", lambda kind, seed, i: replace(q, case_id=f"{seed}-{i}")
        )
    else:
        monkeypatch.setattr(
            lab,
            "generate",
            lambda kind, seed, i: q if seed != "practice" else generate(kind, seed, i),
        )
    with pytest.raises(ValueError, match="repeated case|duplicate ticket|distinct answers"):
        lab.BlindTrial()


@pytest.mark.parametrize("repeats", [2, 3, 4])
def test_repeat_guard_counts_distinct_inputs(repeats):
    trial = lab.BlindTrial(early_stop=False)
    ids = {}
    expected = {v for s in trial._slots.values() for v in s.case.answers}
    dummy = next(str(i) * 4 for i in range(10) if str(i) * 4 not in expected)
    for s in trial._slots.values():
        if s.case.kind == "scope" and s.packet.target == lab.HAIKU:
            index = ids.setdefault(s.case.case_id, len(ids))
            text = dummy if index < repeats else s.case.answers[1 - s.arm]
            reply = response(s, text=text)
        else:
            reply = response(s)
        trial.submit(s.packet.ticket, reply)
    assert trial.freeze()["selected"] == int(repeats == 2)
    row = trial.finish()["screen_votes"][0]
    assert row["missing"] == (4 if repeats >= 3 else 0)


def test_tally_rejects_bad_values_and_lengths():
    for bad in ((), ((True, 0),) * 4, ((False,),) * 4, ((None, 2),) * 10, ((0.0, 1.0),) * 10):
        with pytest.raises(ValueError):
            lab.masked_tally(bad)
    for counts in [(3, 0, 1, 1), (4, 0, 1, -1), (3, False, 1, 0), (4.0, 0, 0, 0)]:
        assert lab.Tally(*counts).direction(4) is None
    assert lab.Tally(4, 0, 0, 0).direction(4.0) is None


def test_cli_synthetic_offline(monkeypatch, tmp_path):
    def offline(*args, **kwargs):
        pytest.fail("unexpected connection")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setenv("HOME", str(tmp_path))
    runner = CliRunner()
    args = ["probe-lab"]
    assert json.loads(runner.invoke(app, args).stdout) == lab.plan()
    output = runner.invoke(app, [*args, "--examples", "--demo"])
    assert output.exit_code == 0
    data = json.loads(output.stdout)
    assert data["requests_sent"] == 0 and data["offline"]
    examples = data["practice_only"]
    assert len(examples) == 8
    raw = json.dumps([(q["prompts"], q["answers"]) for q in examples])
    assert (
        hashlib.sha256(raw.encode()).hexdigest()
        == "018c4d2529664b8658d6e0d5976eaee244646aa17723b040b59c52ef1231f591"
    )
    demos = data["synthetic_only"]
    for name, expected in [
        ("separated", "reproduced"),
        ("reversed", "reversed"),
        ("truncated", "incomplete"),
    ]:
        assert demos[name] == {
            "selected": 8,
            "blind_prompts": 240,
            "blind_simulated": 12 if name == "truncated" else 240,
            "outcomes": {expected: 8, "not_selected": 2},
        }
    for name in ("one_rule", "saturated"):
        assert demos[name] == {
            "selected": 0,
            "blind_prompts": 0,
            "blind_simulated": 0,
            "outcomes": {"not_selected": 10},
        }
    assert not list(tmp_path.iterdir())
