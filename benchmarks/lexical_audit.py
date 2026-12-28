"""Offline checks of lexical-v1. Never load user profiles or transmit answers."""

from __future__ import annotations

import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from random import Random

from verityprobe.cross_provider import V3
from verityprobe.library import decode_release
from verityprobe.probes import lexical as lab
from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.sibling import STANDARD


def verify_math():
    """Rebuild frequencies by enumeration; independently check all distance signs."""
    rows = [tuple("a" * i + "b" * j + "c" * (4 - i - j)) for i in range(5) for j in range(5 - i)]

    def squared(x, y):
        return sum((x.count(symbol) - y.count(symbol)) ** 2 for symbol in "abc")

    for a, b in product(rows, repeat=2):
        within = sum(r[i] == r[j] for r in (a, b) for i in range(4) for j in range(4) if i != j)
        between = sum(i == j for i in a for j in b)
        assert Fraction(lab.gap(a, b), 48) == Fraction(within, 24) - Fraction(between, 16)
        for x, y in product(rows, repeat=2):
            assert lab.margins(a, b, x, y) == (
                squared(b, x) - squared(a, x),
                squared(a, y) - squared(b, y),
            )
    sign_sequences = 0
    for n in range(len(lab.QUESTIONS) + 1):
        counts = Counter(map(sum, product([0, 1], repeat=n)))
        sign_sequences += sum(counts.values())
        for wins in counts:
            expected = min(
                1, 3 * sum(freq for k, freq in counts.items() if k >= wins) / sum(counts.values())
            )
            assert lab.sign_tail(wins, n - wins) == expected
    return dict(
        screen_pairs=len(rows) ** 2, distance_quartets=len(rows) ** 4, sign_sequences=sign_sequences
    )


def signed_panel():
    """Describe the existing public 18-question references, never expose answer codes."""
    profiles = {
        p.model_id: p for p in decode_release(V3.read_bytes()).profiles if p.family == "google"
    }
    if len(profiles) != 4 or "gemini-helium" not in profiles:
        raise ValueError("expected four Gemini references")
    focus = profiles.pop("gemini-helium")
    out = {}
    for k in sorted(STANDARD):
        left = focus.single_token[k].counts
        gaps = {}
        for name, p in profiles.items():
            right = p.single_token[k].counts
            if sum(left.values()) != 10 or sum(right.values()) != 10:
                raise ValueError("expected ten short answers per prompt")
            aa = sum(v * (v - 1) for r in (left, right) for v in r.values())
            ab = sum(v * right.get(word, 0) for word, v in left.items())
            gaps[name] = round(aa / 180 - ab / 100, 6)
        out[k] = dict(
            label=PROBE_BY_ID[k].label_zh,
            gaps=gaps,
            identical=all(p.single_token[k].counts == left for p in profiles.values()),
        )
    return out


def survives_two(scores: tuple[tuple[int, int], ...]) -> bool:
    """Exploratory veto only. Dropping two positive votes is the worst sign count."""
    if len(scores) < lab.MIN_QUESTIONS + 2:
        return False
    wins = sum(a + b > 0 for a, b in scores)
    losses = sum(a + b < 0 for a, b in scores)
    if wins < 2 or lab.sign_tail(wins - 2, losses) > lab.ALPHA:
        return False
    # Recheck the original per-side margin requirement on each reduced panel.
    for series in zip(*scores, strict=True):
        for omit in combinations(range(len(series)), 2):
            remaining = [s for i, s in enumerate(series) if i not in omit]
            if sum(remaining) <= max(remaining):
                return False
    return True


def controls(rounds: int = 300, seed: int = 682823) -> dict:
    """Test screening with no separation, reversal, a local change and a stable signal."""
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("rounds must be positive")
    rng = Random(seed)
    total = {}
    sensitivity = {}

    def panel(bias):
        return tuple(
            tuple(f"{i}_{int(rng.random() < bias(i))}" for _ in range(4)) for i in range(16)
        )

    for key in ("null", "reversal", "two_only", "separated"):
        counts = Counter()
        survived = 0
        for _ in range(rounds):

            def low(i, key=key):
                return 0.5 if key == "null" or (key == "two_only" and i >= 2) else 0.15

            def high(i, low=low):
                return 1 - low(i)

            pick = lab.screen(panel(low), panel(high))
            if key == "reversal":
                x, y = panel(high), panel(low)
            else:
                x, y = panel(low), panel(high)
            result = lab.validate(pick, x, y)
            counts[result.status] += 1
            survived += int(result.status == "replicated" and survives_two(result.scores))
        total[key] = dict(counts)
        sensitivity[key] = survived
    return dict(synthetic=True, rounds=rounds, seed=seed, counts=total, after_two=sensitivity)


def audit():
    return dict(
        revision=lab.REVISION,
        requests_sent=0,
        math=verify_math(),
        existing=signed_panel(),
        controls=controls(),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False, sort_keys=True))
