"""Offline protocol for selecting rule pairs. No transport, enrollment or production verdict."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections import Counter
from dataclasses import dataclass, field

from verityprobe.models import LLMResponse
from verityprobe.probes.rule_pairs import KINDS, REVISION, RulePair, generate

OPUS, HAIKU = "claude-opus-5-6", "claude-haiku-5-5"
CARBON, NEON, HYDROGEN = ("gemini-4-" + s for s in ("carbon", "neon", "hydrogen"))
HELIUM = "gemini-helium"
COMPARISONS = tuple(
    (kind, a, b)
    for kind in KINDS
    for a, b in (
        ((OPUS, HAIKU),)
        if kind in ("scope", "rewrite")
        else ((CARBON, HELIUM), (NEON, HELIUM), (HYDROGEN, HELIUM), (CARBON, HYDROGEN))
    )
)
SCREEN, BLIND, SCREEN_MIN = 4, 10, 3
ALPHA = 0.05


@dataclass(frozen=True)
class Packet:
    """Confined to the collector. Do not put routing labels in the model's prompt."""

    ticket: str
    target: str
    prompt: str = field(repr=False)


@dataclass(frozen=True)
class _Slot:
    packet: Packet
    case: RulePair
    arm: int


@dataclass(frozen=True)
class Tally:
    left: int
    right: int
    ties: int
    missing: int

    def direction(self, size: int) -> int | None:
        counts = (self.left, self.right, self.ties, self.missing)
        if (
            type(size) is not int
            or size not in (SCREEN, BLIND)
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != size
            or self.missing
            or min(self.left, self.right)
        ):
            return None
        wins = max(self.left, self.right)
        # One direction per comparison is frozen before seeing the second round.
        enough = (
            wins >= SCREEN_MIN if size == SCREEN else 2.0 ** (-wins) * len(COMPARISONS) <= ALPHA
        )
        return int(self.right > self.left) if enough else None


def masked_tally(votes: tuple[tuple[bool | None, bool | None], ...]) -> Tally:
    """One vote per underlying case. Neither the models nor the selected side enter."""
    if len(votes) not in (SCREEN, BLIND):
        raise ValueError("unexpected case count")
    left = right = ties = missing = 0
    for vote in votes:
        if not isinstance(vote, tuple) or len(vote) != 2:
            raise ValueError("invalid vote")
        a, b = vote
        if any(v is not None and type(v) is not bool for v in (a, b)):
            raise ValueError("invalid vote")
        if a is None or b is None:
            missing += 1
        elif a == b:
            ties += 1
        elif a:
            left += 1
        else:
            right += 1
    return Tally(left, right, ties, missing)


def _roster(comparisons):
    return sorted({(kind, model) for kind, a, b in comparisons for model in (a, b)})


def _validate(comparisons):
    if not isinstance(comparisons, (tuple, list)):
        raise ValueError("invalid comparison list")
    rows = tuple(comparisons)
    if not rows or any(row not in COMPARISONS for row in rows) or len(set(rows)) != len(rows):
        raise ValueError("choose distinct registered comparisons")
    return rows


def plan(comparisons=COMPARISONS) -> dict:
    rows = _validate(comparisons)
    return {
        "revision": REVISION,
        "offline": True,
        "requests_sent": 0,
        "screen_cases": SCREEN,
        "blind_cases": BLIND,
        "comparisons": [list(row) for row in rows],
        "screen_prompts": 2 * SCREEN * len(_roster(rows)),
        "max_blind_prompts": 2 * BLIND * len(_roster(rows)),
        "familywise_alpha": ALPHA,
        "correction_count": len(COMPARISONS),
        "pulse_rounds": 1,
        "early_stop_default": True,
        "screen_min_unopposed_wins": SCREEN_MIN,
        "blind_min_unopposed_wins": next(
            n for n in range(1, BLIND + 1) if len(COMPARISONS) / 2**n <= ALPHA
        ),
        "sample_unit": "paired_case",
        "missing_policy": "withhold",
    }


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _schedule(seed: str, comparisons: tuple, size: int, used: set[str]) -> tuple[_Slot, ...]:
    """Separate arms by a full pass. Counterbalance which rule appears first."""
    bucket = {}
    rng = secrets.SystemRandom()
    for kind in sorted({key for key, _ in _roster(comparisons)}):
        # Avoid a false replay alarm even for models that always apply the other rule.
        cases = []
        answers = set()
        for i in range(size):
            for attempt in range(32):
                case = generate(kind, seed, i + attempt * size)
                if case.case_id in used:
                    raise ValueError("repeated case")
                if answers.isdisjoint(case.answers):
                    break
            else:
                raise ValueError("no distinct answers")
            used.add(case.case_id)
            answers.update(case.answers)
            cases.append(case)
        # Equal numbers of each first arm, balanced within language to within one.
        first = [(i // 2 + i % 2) % 2 for i in range(size)]
        if rng.randrange(2):
            first = [1 - x for x in first]
        order = list(zip(cases, first, strict=True))
        rng.shuffle(order)
        bucket[kind] = order
    # All participating models see the same cases. Rotate who goes first.
    slots = []
    for phase in range(2):
        for kind, order in bucket.items():
            models = [model for k, model in _roster(comparisons) if k == kind]
            rng.shuffle(models)
            for case, initial in order:
                arm = initial ^ phase
                for model in models:
                    slots.append(
                        _Slot(Packet(secrets.token_hex(16), model, case.prompts[arm]), case, arm)
                    )
                models = models[1:] + models[:1]
    if len({s.packet.ticket for s in slots}) != len(slots):
        raise ValueError("duplicate ticket")
    return tuple(slots)


_VALID = frozenset(("correct", "opposite", "wrong"))


class BlindTrial:
    """One in-memory study. A private collector handles consent, budgets and provenance.

    The default hands out one rule at a time. Drain packets() before sealing
    each phase. early_stop=False retains bulk scheduling for replay.
    Submit one result per ticket. A sealed phase cannot be reopened. The grader
    retains status codes and transient replay guards, never serialized answer text.
    """

    def __init__(self, *, comparisons=COMPARISONS, early_stop: bool = True):
        if type(early_stop) is not bool:
            raise ValueError("invalid scheduling mode")
        self._comparisons = _validate(comparisons)
        self._early_stop = early_stop
        self._policy = (self._comparisons, self._early_stop)
        self._stops = []
        # Published CLI examples cannot reappear as experimental evidence.
        self._seen_cases = {
            generate(kind, "practice", index).case_id for kind in KINDS for index in (0, 1)
        }
        self._used_tickets: set[str] = set()
        self._seen_ids: set[str] = set()
        self._selected: tuple[tuple[str, str, str, int], ...] = ()
        self._screen: list[dict] = []
        self._votes: list[dict] = []
        self._blind_digest = ""
        self._freeze = ""
        self._open("screen", self._comparisons, SCREEN)
        self._screen_digest = self._manifest()

    def _open(self, stage, comparisons, size):
        self._stage = "aborted"
        slots = _schedule(secrets.token_hex(32), comparisons, size, self._seen_cases)
        self._slots = {s.packet.ticket: s for s in slots}
        if self._used_tickets.intersection(self._slots):
            raise ValueError("repeated ticket across phases")
        self._used_tickets.update(self._slots)
        self._stage = stage
        self._active = comparisons
        self._marks: dict[str, str] = {}
        self._texts: dict[tuple[str, str, str], set[str]] = {}

    def _check_policy(self):
        if self._policy != (self._comparisons, self._early_stop):
            raise ValueError("study policy changed")

    def packets(self) -> tuple[Packet, ...]:
        """Remaining work. In staged mode expose one input and one rule at a time."""
        self._check_policy()
        if self._stage not in ("screen", "blind"):
            raise ValueError("no open phase")
        pending = (s for t, s in self._slots.items() if t not in self._marks)
        if not self._early_stop:
            return tuple(s.packet for s in pending)
        first = next(pending, None)
        if first is None:
            return ()
        batch = [first.packet]
        for s in pending:
            if (s.case.case_id, s.arm) != (first.case.case_id, first.arm):
                break
            batch.append(s.packet)
        return tuple(batch)

    def _prune(self, kind):
        # No winning, losing or tie information enters the stop decision.
        invalid = {}
        for ticket, status in self._marks.items():
            s = self._slots[ticket]
            if s.case.kind == kind and status not in _VALID and status != "not_sent":
                invalid.setdefault(s.packet.target, status)
        for (k, m, _), ids in self._texts.items():
            if k == kind and len(ids) >= 3:
                invalid.setdefault(m, "constant")
        if not invalid:
            return
        surviving = []
        for row in self._active:
            k, a, b = row
            if k != kind or (a not in invalid and b not in invalid):
                surviving.append(row)
                continue
            self._stops.append(
                {
                    "stage": self._stage,
                    "kind": kind,
                    "models": [a, b],
                    "reasons": [invalid[m] for m in (a, b) if m in invalid],
                }
            )
        self._active = tuple(surviving)
        needed = set(_roster(self._active))
        for ticket, s in self._slots.items():
            if (s.case.kind, s.packet.target) not in needed:
                self._marks.setdefault(ticket, "not_sent")

    def submit(self, ticket: str, reply: LLMResponse | None) -> None:
        self._check_policy()
        if (
            self._stage not in ("screen", "blind")
            or ticket not in self._slots
            or ticket in self._marks
        ):
            raise ValueError("unknown or consumed ticket")
        if self._early_stop:
            batch = self.packets()
            if all(p.ticket != ticket for p in batch):
                raise ValueError("ticket outside current batch")
        s = self._slots[ticket]
        result = "missing"
        if reply is not None:
            if not isinstance(reply, LLMResponse):
                raise ValueError("invalid observation")
            rid = (reply.response_id or "").strip()
            reason = reply.finish_reason
            if rid:
                token = _digest(rid)
                if token in self._seen_ids:
                    self._stage = "aborted"
                    raise ValueError("duplicate response ID")
                self._seen_ids.add(token)
            if reply.truncated or reason in (
                "length",
                "max_tokens",
                "MAX_TOKENS",
                "max_output_tokens",
            ):
                result = "truncated"
            elif reply.raw_error is not None:
                result = "error"
            elif not rid or reason != (
                "end_turn" if s.packet.target.startswith("claude-") else "STOP"
            ):
                result = "unverified"
            else:
                result = s.case.grade(s.arm, reply.text)
                if result in _VALID:
                    k = s.case.kind, s.packet.target, _digest(reply.text)
                    self._texts.setdefault(k, set()).add(s.case.case_id)
        self._marks[ticket] = result
        if self._early_stop and len(batch) == 1:
            self._prune(s.case.kind)

    def _measure(self, comparisons):
        """Map private packets to anonymous pairs and seal all tallies before disclosure."""
        flat = {(kind, model) for (kind, model, _), cases in self._texts.items() if len(cases) >= 3}
        grades = {}
        for ticket, s in self._slots.items():
            entry = grades.setdefault((s.case.kind, s.packet.target), {})
            entry.setdefault(s.case.case_id, {})[s.arm] = self._marks.get(ticket, "missing")

        def outcome(kind, model, case_id):
            status = grades[kind, model][case_id].values()
            if (kind, model) in flat or len(status) != 2 or not all(x in _VALID for x in status):
                return None
            return all(x == "correct" for x in status)

        # Submit only binary case outcomes to the decision function. Keep
        # names, usage, target order and screening direction out of its inputs.
        results = []
        for kind, a, b in comparisons:
            ids = sorted(grades[kind, a])
            if set(ids) != grades[kind, b].keys():
                raise ValueError("unpaired cases")
            swap = secrets.randbelow(2)
            models = (b, a) if swap else (a, b)
            votes = tuple((outcome(kind, models[0], i), outcome(kind, models[1], i)) for i in ids)
            score = masked_tally(votes)
            choice = score.direction(len(ids))
            results.append((kind, a, b, score, swap, None if choice is None else choice ^ swap))
        summary = []
        for (kind, model), rows in sorted(grades.items()):
            counts = Counter(s for row in rows.values() for s in row.values())
            summary.append(
                {
                    "kind": kind,
                    "target": model,
                    "status": dict(counts),
                    "constant": (kind, model) in flat,
                }
            )
        self._slots.clear()
        self._marks.clear()
        self._texts.clear()
        return results, summary

    def _manifest(self):
        return _digest(
            json.dumps(
                [
                    (
                        ticket,
                        s.packet.ticket,
                        s.packet.target,
                        s.packet.prompt,
                        s.case.kind,
                        s.case.case_id,
                        s.arm,
                        s.case.answers,
                    )
                    for ticket, s in self._slots.items()
                ]
            )
        )

    def _commitment(self):
        return _digest(
            json.dumps(
                [
                    plan(self._comparisons),
                    self._early_stop,
                    self._screen_digest,
                    self._screen,
                    self._votes,
                    self._selected,
                    [s for s in self._stops if s["stage"] == "screen"],
                ],
                sort_keys=True,
            )
        )

    def freeze(self) -> dict:
        self._check_policy()
        if self._stage != "screen":
            raise ValueError("screening is closed")
        if self._early_stop and self.packets():
            raise ValueError("screening still has pending observations")
        self._stage = "aborted"
        if self._manifest() != self._screen_digest:
            raise ValueError("screen schedule changed")
        rows, self._screen = self._measure(self._comparisons)
        self._selected = tuple((k, a, b, w) for k, a, b, _, _, w in rows if w is not None)
        self._votes = [
            {
                "kind": kind,
                "models": [a, b],
                "wins": [(score.left, score.right)[swap], (score.right, score.left)[swap]],
                "ties": score.ties,
                "missing": score.missing,
            }
            for kind, a, b, score, swap, _ in rows
        ]
        self._freeze = self._commitment()
        self._stage = "sealed"
        if self._selected:
            self._open("blind", tuple(row[:3] for row in self._selected), BLIND)
        self._blind_digest = self._manifest()
        return {
            "commitment": self._freeze,
            "blind_manifest": self._blind_digest,
            "selected": len(self._selected),
            "blind_prompts": len(self._slots),
        }

    def finish(self) -> dict:
        if self._stage not in ("sealed", "blind"):
            raise ValueError("no frozen trial")
        self._check_policy()
        if self._early_stop and self._stage == "blind" and self.packets():
            raise ValueError("validation still has pending observations")
        self._stage = "closed"
        if self._commitment() != self._freeze:
            raise ValueError("frozen plan changed")
        if self._manifest() != self._blind_digest:
            raise ValueError("blind schedule changed")
        rows, summary = self._measure(tuple(row[:3] for row in self._selected))
        validation = {}
        for (kind, a, b, tally, swap, winner), (*_, expected) in zip(
            rows, self._selected, strict=True
        ):
            n = tally.left + tally.right
            wins = (tally.left, tally.right)[swap ^ expected]
            p = (
                sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n
                if not tally.missing
                else None
            )
            status = (
                "incomplete"
                if tally.missing
                else "no_separation"
                if winner is None
                else "reproduced"
                if winner == expected
                else "reversed"
            )
            validation[kind, a, b] = {
                "status": status,
                "wins": wins,
                "losses": n - wins,
                "ties": tally.ties,
                "missing": tally.missing,
                "screen_leader": (a, b)[expected],
                "adjusted_p": min(1.0, p * len(COMPARISONS)) if p is not None else None,
            }
        self._seen_ids.clear()
        self._seen_cases.clear()
        self._used_tickets.clear()
        return {
            "revision": REVISION,
            "commitment": self._freeze,
            "blind_manifest": self._blind_digest,
            "screen": self._screen,
            "screen_votes": self._votes,
            "early_stop": self._early_stop,
            "early_stops": self._stops,
            "not_sent": sum(
                group["status"].get("not_sent", 0) for group in (*self._screen, *summary)
            ),
            "blind": summary,
            "results": [
                {
                    "kind": k,
                    "models": [a, b],
                    **validation.get((k, a, b), {"status": "not_selected"}),
                }
                for k, a, b in self._comparisons
            ],
        }


def rehearsal() -> dict:
    """Exercise the gates with fabricated replies. Never expose a real model ranking."""
    out = {}
    for scenario in ("separated", "reversed", "saturated", "truncated", "one_rule"):
        trial = BlindTrial(early_stop=True)
        for stage in ("screen", "blind"):
            while batch := trial.packets():
                for packet in batch:
                    slot = trial._slots[packet.ticket]
                    # The partition is arbitrary. There are no provider observations here.
                    correct = slot.packet.target in (OPUS, CARBON, NEON)
                    if scenario == "reversed" and stage == "blind":
                        correct = not correct
                    arm = slot.arm if correct or scenario == "saturated" else 1 - slot.arm
                    if scenario == "one_rule":
                        arm = 0
                    reply = LLMResponse(
                        text=slot.case.answers[arm],
                        truncated=scenario == "truncated" and stage == "blind",
                        response_id=slot.packet.ticket,
                        finish_reason="end_turn"
                        if slot.packet.target.startswith("claude-")
                        else "STOP",
                    )
                    trial.submit(slot.packet.ticket, reply)
            if stage == "screen":
                frozen = trial.freeze()
                if not frozen["selected"]:
                    break
        result = trial.finish()
        out[scenario] = {
            "selected": frozen["selected"],
            "blind_prompts": frozen["blind_prompts"],
            "blind_simulated": frozen["blind_prompts"] - result["not_sent"],
            "outcomes": dict(Counter(row["status"] for row in result["results"])),
        }
    return out


def stop_demo() -> dict:
    """Fabricate only invalid or successful responses, with no real service data."""
    comparisons = tuple(row for row in COMPARISONS if row[1:] == (HYDROGEN, HELIUM))
    result = {}
    for label, failed in (
        ("no_truncation", ()),
        ("one_panel", ("pulse",)),
        ("both_panels", ("pulse", "tiles")),
    ):
        trial = BlindTrial(comparisons=comparisons, early_stop=True)
        seen = set()
        while batch := trial.packets():
            for packet in batch:
                s = trial._slots[packet.ticket]
                truncated = s.case.kind in failed and s.case.kind not in seen
                seen.add(s.case.kind)
                trial.submit(
                    packet.ticket,
                    LLMResponse(
                        response_id=packet.ticket,
                        finish_reason="MAX_TOKENS" if truncated else "STOP",
                        text="" if truncated else s.case.answers[s.arm],
                        truncated=truncated,
                    ),
                )
        trial.freeze()
        report = trial.finish()
        total = plan(comparisons)["screen_prompts"]
        result[label] = {
            "scheduled": total,
            "simulated": total - report["not_sent"],
            "not_sent": report["not_sent"],
            "stopped_comparisons": len(report["early_stops"]),
        }
    return result
