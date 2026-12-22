"""Compare offline probe rankings and fixed-budget panels on disjoint families.

Bruckner, Zenodo 21278557, CC BY 4.0. All routing is simulated.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from verityprobe.probe_quality import measure_probes
from verityprobe.probes.single_token import CONSTRAINED_PROBES, PROBE_BY_ID, get_probes_for_depth
from verityprobe.providers import MOCK_PERSONAS

if __package__:
    from .focus_replay import BUDGET, panels, samples, sibling_pairs, verdict
    from .history_weighting import ALERTS, PUBLIC_PAIRS, SIM_PAIRS, public_blocks
    from .panel_simulation import draw, wrap
    from .public_fingerprints import FAMILIES
    from .selection import choose_panel
    from .transfer_gap import _external_blocks, label_pairs
else:
    from focus_replay import BUDGET, panels, samples, sibling_pairs, verdict
    from history_weighting import ALERTS, PUBLIC_PAIRS, SIM_PAIRS, public_blocks
    from panel_simulation import draw, wrap
    from public_fingerprints import FAMILIES
    from selection import choose_panel
    from transfer_gap import _external_blocks, label_pairs


def scores_for(blocks, labels, keys, *, primary):
    grouped = defaultdict(list)
    for name, family in sorted(labels.items()):
        if (family in FAMILIES.values()) == primary:
            grouped[family].append({key: wrap(key, blocks[name][key]) for key in keys})
    return {item.probe_id: item.gap for item in measure_probes(grouped)}


def plans(blocks, labels, keys, languages, seed):
    """Use only unrelated families to rank prompts. Never use either live split."""
    fixed = panels(keys, languages, seed, "fixed")["focused"]
    langs = {k: k.rsplit(".", 1)[1] for k in keys}
    controls = {k for k in keys if "num" in k or k.startswith("coin-flip.")}
    scores = {side: scores_for(blocks, labels, keys, primary=side) for side in (False, True)}
    info = {}
    for primary, name in [(True, "primary"), (False, "extra")]:
        training, held = scores[not primary], scores[primary]
        ranked = choose_panel(fixed, training, langs, controls)
        # Summaries from the held-out group do not enter selection.
        bottom = [
            k
            for lang in languages
            for k in sorted(
                (p for p in training if langs[p] == lang), key=lambda p: (training[p], p)
            )[:6]
        ]

        def held_mean(questions, held=held):
            values = [held[k] for k in questions if k in held]
            return round(fmean(values), 6) if len(values) == len(questions) else None

        info[name] = dict(
            selected=ranked,
            held_gap=held_mean(ranked),
            fixed_gap=held_mean(fixed),
            bottom_gap=held_mean(bottom),
        )
    return info


def update(totals, panel, reference, target, alternate, positions, rates):
    for rate in rates:
        flags = [value < rate / 100 for value in positions]
        outcomes = {
            k: verdict(*samples(panel[k], reference, target, alternate, flags))
            for k in ("standard", "focused", "ranked")
        }
        row = totals[rate]
        row["trials"] += 1
        row["replaced"] += sum(flags)
        for key, outcome in outcomes.items():
            row[key] += int(outcome in ALERTS)
            row[key + "_inconclusive"] += int(outcome == "INCONCLUSIVE")
        row["gained"] += int(outcomes["ranked"] in ALERTS and outcomes["focused"] not in ALERTS)
        row["lost"] += int(outcomes["ranked"] not in ALERTS and outcomes["focused"] in ALERTS)


def simulations(seed, repeats, rates):
    """Use the built-in questions and seven personas. No model calls."""
    if repeats < 1:
        raise ValueError("Need a positive number of seeds")
    library = defaultdict(list)
    for name, persona in MOCK_PERSONAS.items():
        library[persona["family"]].append(
            {k: wrap(k, draw(name, k, "probe-quality-library", 20)) for k in PROBE_BY_ID}
        )
    standard = [p.probe_id for p in get_probes_for_depth("standard")[0]]
    focused = [p.probe_id for p in get_probes_for_depth("standard", focused=True)[0]]
    langs = {k: p.lang for k, p in PROBE_BY_ID.items()}
    # Predefined split keeps both members of every test pair on the same side.
    group = {"openai", "deepseek", "glm", "qwen"}
    choices = {}
    for side in (True, False):
        held_out = {k: v for k, v in library.items() if (k in group) != side}
        scores = {r.probe_id: r.gap for r in measure_probes(held_out)}
        choices[side] = choose_panel(focused, scores, langs, CONSTRAINED_PROBES)
    totals = defaultdict(Counter)
    for name, other in SIM_PAIRS["original"] + SIM_PAIRS["cross"]:
        side = MOCK_PERSONAS[name]["family"] in group
        if side != (MOCK_PERSONAS[other]["family"] in group):
            raise ValueError("The alternative must be disjoint from training")
        panel = dict(standard=standard, focused=focused, ranked=choices[side])
        for i in range(seed, seed + repeats):
            rng = random.Random(f"probe-slots:{name}:{i}")
            positions = [rng.random() for _ in range(BUDGET)]
            ref, target, alt = (
                {k: draw(m, k, f"probe:{i}:{role}", 15) for k in PROBE_BY_ID}
                for m, role in [(name, "ref"), (name, "target"), (other, "other")]
            )
            update(totals, panel, ref, target, alt, positions, sorted(set(rates)))
    return dict(
        plans={"first": choices[True], "second": choices[False]},
        results=[dict(rate=rate, **row) for rate, row in sorted(totals.items())],
    )


def panel_trials(path, languages, seed, cohort, rates, *, swap=False):
    blocks, labels = public_blocks(path, languages)
    keys = sorted(set().union(*(set(rows) for rows in blocks.values())))
    info = plans(blocks, labels, keys, languages, seed)
    extra = _external_blocks(path, languages, keys, start=0) if cohort == "external" else None
    if cohort == "siblings":
        pairs = sibling_pairs(labels, seed)
    else:
        sources = PUBLIC_PAIRS if cohort == "regular" else (cohort,)
        pairs = [pair for c in sources for pair in label_pairs(labels, c, seed, extra)]
    first, second = (15, 0) if swap else (0, 15)

    def half(rows, offset):
        return {key: rows[key][offset : offset + 15] for key in keys}

    totals = defaultdict(Counter)
    seen = set()
    for name, other in pairs:
        primary = labels[name] in FAMILIES.values()
        if extra is None and primary != (labels[other] in FAMILIES.values()):
            raise ValueError("A test label is present in the selection cohort")
        panel = panels(keys, languages, seed, name)
        panel["ranked"] = info["primary" if primary else "extra"]["selected"]
        reference = half(blocks[name], first)
        target = half(blocks[name], second)
        alternate = half((extra if extra is not None else blocks)[other], second)
        rng = random.Random(f"slots:{seed}:{name}:{other}")
        positions = [rng.random() for _ in range(BUDGET)]
        selected_rates = [v for v in sorted(set(rates)) if v or name not in seen]
        seen.add(name)
        update(totals, panel, reference, target, alternate, positions, selected_rates)
    if not totals:
        raise ValueError("No matched trials")
    return dict(
        plans=info, results=[dict(rate=rate, **row) for rate, row in sorted(totals.items())]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("dataset", type=Path, nargs="?")
    source.add_argument("--simulate", type=int, metavar="SEEDS", help="Simulate each built-in pair")
    parser.add_argument(
        "--languages", choices=("en-zh", "ar-ru", "en-ar", "zh-ru"), default="en-zh"
    )
    parser.add_argument("--cohort", choices=("regular", "external", "siblings"), default="regular")
    parser.add_argument("--seed", type=int, default=417803)
    parser.add_argument("--swap", action="store_true")
    parser.add_argument(
        "--rates", type=int, nargs="+", choices=(0, 5, 10, 25, 100), default=[0, 5, 10, 25]
    )
    args = parser.parse_args()
    if args.simulate is not None:
        if args.simulate < 1 or args.swap or args.cohort != "regular" or args.languages != "en-zh":
            parser.error("Use --simulate with a positive count and no dataset-specific options")
        result = simulations(args.seed, args.simulate, args.rates)
    else:
        result = panel_trials(
            args.dataset,
            args.languages.split("-"),
            args.seed,
            args.cohort,
            args.rates,
            swap=args.swap,
        )
    print(json.dumps(result, indent=2))
