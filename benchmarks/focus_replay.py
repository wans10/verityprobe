"""Compare fixed-budget sampling plans without enrollments on public answers.

Tomáš Bruckner, Zenodo 21278557, CC BY 4.0. OpenRouter request labels.
Tasks here are proxies. They do not reproduce the application's exact prompts.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.routing import routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS, public_blocks
    from .live_focus import record
    from .panel_simulation import wrap
    from .transfer_gap import _external_blocks, label_pairs
else:
    from history_weighting import ALERTS, public_blocks
    from live_focus import record
    from panel_simulation import wrap
    from transfer_gap import _external_blocks, label_pairs

TASKS = (
    "animal-random",
    "letter-random",
    "word-random",
    "num100-random",
    "color-random",
    "city-random",
)
BUDGET = 180


def panels(keys, languages, seed, label):
    """Draw two nested random panels, plus fixed broad-answer and matched panels."""
    rng = random.Random(f"panel:{seed}:{label}")
    broad, matched, small, large = [], [], [], []
    for lang in languages:
        choices = sorted(k for k in keys if k.endswith("." + lang))
        ordered = rng.sample(choices, 9)
        large.extend(ordered)
        small.extend(ordered[:6])
        broad.extend(f"{task}.{lang}" for task in TASKS)
        matched.extend(
            f"{task}.{lang}" for task in (*TASKS, "num10-random", "coin-flip", "color-favorite")
        )
    if not set(matched) <= set(keys):
        raise ValueError("Missing fixed tasks in the dataset")
    return {"standard": large, "random12": small, "matched18": matched, "focused": broad}


def samples(panel, direct, relay, alternate, flags):
    """Keep missing attempts and original positions, without replacement.

    Read at most 15 observations from each half. Control and relay never
    share an observation, even if the same label supplies all responses.
    """
    if len(panel) not in (12, 18) or len(flags) != BUDGET or len(set(panel)) != len(panel):
        raise ValueError("Invalid schedule")
    n = BUDGET // len(panel)
    base, target = {}, {}
    for i, key in enumerate(panel):
        base[key] = wrap(key, direct[key][:n])
        target[key] = wrap(
            key,
            [alternate[key][j] if flags[j * len(panel) + i] else relay[key][j] for j in range(n)],
        )
    return target, base


def verdict(target, base):
    short = compare_single_token_profiles(target, base)
    if short["sufficient_data"]:
        short["routing"] = routing_test(target, base, supplemental=True)
    return fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0]


def sibling_pairs(labels, seed):
    """Select a different request ID in the same family before reading any answers."""
    pairs = []
    for label in sorted(labels):
        options = sorted(k for k, v in labels.items() if v == labels[label] and k != label)
        if options:
            pairs.append((label, random.Random(f"sibling:{seed}:{label}").choice(options)))
    return pairs


def evaluate(path, languages, cohort, seed, rates, *, swap=False):
    blocks, labels = public_blocks(path, languages)
    keys = sorted(set().union(*(set(v) for v in blocks.values())))
    extra = _external_blocks(path, languages, keys, start=0) if cohort == "external" else None
    pairs = (
        sibling_pairs(labels, seed)
        if cohort == "siblings"
        else label_pairs(labels, cohort, seed, extra)
    )
    direct_start, relay_start = (15, 0) if swap else (0, 15)

    def half(block, start):
        return {k: block[k][start : start + 15] for k in keys}

    totals = defaultdict(Counter)
    seen = set()
    rates = sorted(set(rates))
    for name, other in pairs:
        selected = panels(keys, languages, seed, name)
        direct = half(blocks[name], direct_start)
        primary = half(blocks[name], relay_start)
        alternate = half((extra if extra is not None else blocks)[other], relay_start)
        rng = random.Random(f"slots:{seed}:{name}:{other}")
        positions = [rng.random() for _ in range(BUDGET)]
        for rate in rates:
            if not rate:
                if name in seen:
                    continue
                seen.add(name)
            flags = [value < rate / 100 for value in positions]
            results = {
                mode: verdict(*samples(panel, direct, primary, alternate, flags))
                for mode, panel in selected.items()
            }
            row = totals[rate]
            row.update(record(results["standard"], results["focused"]))
            row["replacements"] += sum(flags)
            for mode in ("random12", "matched18"):
                row[mode] += int(results[mode] in ALERTS)
                row[mode + "_inconclusive"] += int(results[mode] == "INCONCLUSIVE")
    if not totals:
        raise ValueError("No matched trials")
    return [dict(rate=k, **v) for k, v in sorted(totals.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort",
        choices=("original", "cross", "other", "external", "siblings"),
        default="original",
    )
    parser.add_argument(
        "--swap",
        action="store_true",
        help="Use repetitions 15-29 for direct controls and 0-14 for relay answers",
    )
    parser.add_argument("--seed", type=int, default=804120)
    parser.add_argument(
        "--rates", type=int, nargs="+", choices=(0, 5, 10, 25, 100), default=[0, 5, 10, 25, 100]
    )
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.dataset,
                args.languages.split("-"),
                args.cohort,
                args.seed,
                args.rates,
                swap=args.swap,
            ),
            indent=2,
        )
    )
