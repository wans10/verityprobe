"""Independently solve printed tasks and verify the paired comparison controls."""

from __future__ import annotations

import json
import re
from collections import Counter
from itertools import product
from math import comb

from verityprobe.probes import choice as lab


def solve(text):
    lines = text.splitlines()
    assert lines[-1] == "Reply with just the correct uppercase letter."
    options = [v.split() for v in lines[-2].split(" | ")]
    assert [letter for letter, _ in options] == list("ABCD")
    menu = [word for _, word in options]
    assert len(set(menu)) == 4
    s = lines[0]
    if s.startswith("Choose"):
        a, b, c, d, e, f, g = re.fullmatch(
            r"Choose the only valid order \(left to right\)\. (.) precedes (.)\. (.) is not next to (.)\. (.) lies somewhere between (.) and (.)\.",
            s,
        ).groups()
        signatures = []
        for w in menu:
            assert len(w) == 5 and set(w) == {a, b, c, d, e, f, g}
            signatures.append(
                (
                    a in w.split(b)[0],
                    c + d not in w and d + c not in w,
                    (f in w.split(e)[0]) != (g in w.split(e)[0]),
                )
            )
        assert sorted(sum(v) for v in signatures) == [2, 2, 2, 3]
        return options[signatures.index((True, True, True))][0]
    if s.startswith("Scan"):
        side, prefix, skip, rank = re.fullmatch(
            r"Scan from the (left|right)\. Skip tokens starting with (.) or ending in an (even|odd) digit\. Which token is (second|third) among the remaining tokens in scan order\?",
            s,
        ).groups()
        digits = "13579" if skip == "even" else "02468"
        tokens = lines[1].split()
        assert len(tokens) == len(set(tokens)) == 8 and set(menu) <= set(tokens)
        choices = [v for v in tokens if not v.startswith(prefix) and v[-1] in digits]
        assert len(choices) == 4
        index = 1 if rank == "second" else 2
        answer = choices[index if side == "left" else -1 - index]
    else:
        start, steps, move, discard, insert = re.fullmatch(
            r"Start with ([A-Z]{4})\. Process ([A-Z]{4}) from left to right\. If a symbol is present, move it to the (left|right) end\. Otherwise discard the (left|right)most symbol and insert the new one at the (left|right) end\. Choose the final list\.",
            s,
        ).groups()
        assert move == discard != insert
        step = 1 if move == "left" else -1
        word = start[::step]
        hits = 0
        for v in steps:
            if v in word:
                hits += 1
                word = v + word.replace(v, "")
            else:
                word = word[1:] + v
        assert hits == 2
        answer = word[::step]
    return "ABCD"[menu.index(answer)]


def check_decks(rounds):
    texts = set()
    for deck in rounds:
        assert Counter((q.kind, q.answer) for q in deck) == Counter(
            dict.fromkeys(product(lab.KINDS, "ABCD"), 2)
        )
        for q in deck:
            assert q.text.isascii() and q.text not in texts and solve(q.text) == q.answer
            texts.add(q.text)
        assert not lab.patterned([q.answer for q in deck])
    assert len(texts) == 48
    return max(len(text) for text in texts)


def audit(batches=50):
    longest = max(check_decks(lab.decks(f"dev-{i}")) for i in range(batches))
    for n in range(25):
        for w in range(n + 1):
            tail = 1 - sum(comb(n, k) for k in range(w)) / 2**n
            assert lab.sign_tail(w, n - w) == min(1, 3 * tail)
    # Enumerate exact type I error under independent fair signs, conditional on
    # how many pairs are discordant in each type. No Monte Carlo estimates.
    maximum = 0
    for sizes in product(range(9), repeat=3):
        numerator = 0
        for wins in product(*(range(s + 1) for s in sizes)):
            total = sum(wins)
            if total < 8 or lab.sign_tail(total - 2, sum(sizes) - total) > 0.05:
                continue
            margins = [2 * w - s for w, s in zip(wins, sizes, strict=True)]
            if sum(margins) > max(margins):
                numerator += (
                    comb(sizes[0], wins[0]) * comb(sizes[1], wins[1]) * comb(sizes[2], wins[2])
                )
        maximum = max(maximum, numerator / 2 ** sum(sizes))
    assert maximum * 3 <= 0.05
    return dict(
        verified_questions=48 * batches,
        longest_ascii_prompt=longest,
        sign_tables=325,
        discordant_profiles=729,
        max_conditional_null=maximum,
        three_pair_bound=3 * maximum,
    )


if __name__ == "__main__":
    print(json.dumps(audit()))
