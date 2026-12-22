"""Match the short-answer budget and measure how novel each source looks.

Public source: Tomáš Bruckner, Zenodo 21278557, CC BY 4.0. Labels are
OpenRouter request names. This script never enrolls records or makes calls.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.routing import historical_answers

if __package__:
    from .history_weighting import (
        PUBLIC_PAIRS,
        SIM_PAIRS,
        alert_counts,
        mix,
        paired,
        profile,
        public_panel,
    )
    from .panel_simulation import draw
    from .public_fingerprints import records
else:
    from history_weighting import (
        PUBLIC_PAIRS,
        SIM_PAIRS,
        alert_counts,
        mix,
        paired,
        profile,
        public_panel,
    )
    from panel_simulation import draw
    from public_fingerprints import records

DEFAULT_SEED = 526400
# Reserved alternative labels only. None is a production registry family.
EXTERNAL = frozenset({"amazon", "cohere", "nvidia", "nousresearch", "ibm-granite", "tencent"})


def novelty(history, direct, genuine, other):
    """Condition on equally sampled questions only for this diagnostic."""
    summary = Counter()
    for key in sorted(history):
        h, r, a, b = (list(filter(None, side[key])) for side in (history, direct, genuine, other))
        if min(map(len, (h, r, a, b))) < 8:
            continue
        seen = set(h) | set(r)
        summary["questions"] += 1
        for name, answers in (("same", a), ("alternative", b)):
            summary[name] += sum(token not in seen for token in answers) / len(answers)
    count = summary["questions"]
    if count < 10:
        return None
    return {name: summary[name] / count for name in ("same", "alternative")}


def synthetic(cohort, seed, n):
    prompts, _ = get_probes_for_depth("standard")
    for c, b in SIM_PAIRS[cohort]:
        for i in range(n):
            tag = f"vp-hist-v1:{seed + i}:{c}:standard"

            def take(name, part, tag=tag):
                return {p.probe_id: draw(name, p.probe_id, tag + part, 10) for p in prompts}

            yield (
                tag,
                tag,
                c,
                MOCK_PERSONAS[c]["family"],
                take(c, "history"),
                take(c, "direct"),
                take(c, "relay"),
                take(b, "alternate"),
            )


def _external_blocks(path, languages, keys, *, start=20):
    if not 0 <= start < 30:
        raise ValueError("Invalid repetition offset")
    rows = defaultdict(lambda: {k: [""] * (30 - start) for k in keys})
    seen = set()
    for row in records(path):
        label = row["model"]
        rep = row["rep"]
        key = row["task_id"] + "." + row["lang"]
        if (
            label.partition("/")[0] not in EXTERNAL
            or row["run_id"] != "main-02"
            or row["temperature"] != 1
            or row["lang"] not in languages
            or row["task_id"] == "secret-password"
            or not 0 <= rep < 30
        ):
            continue
        # Keep the label eligible even if its entire relay split is missing.
        model_rows = rows[label]
        if key not in model_rows or rep < start:
            continue
        observation = (label, key, rep)
        if observation in seen:
            raise ValueError("Repeated alternative observation")
        seen.add(observation)
        values = model_rows[key]
        if row["answer_class"] == "valid" and row["normalized"]:
            values[rep - start] = row["normalized"]
    return rows


def label_pairs(labels, cohort, seed, extra=None):
    if cohort == "external":
        # Sample one model per external provider without checking which answers are present.
        pairs = []
        for a in sorted(labels):
            for prefix in sorted(EXTERNAL):
                options = sorted(m for m in extra if m.partition("/")[0] == prefix)
                if not options:
                    raise ValueError(f"Missing external group {prefix}")
                b = random.Random(f"{seed}:{a}:{prefix}").choice(options)
                pairs.append((a, b))
    else:
        pairs = [
            (a, b)
            for f, g in PUBLIC_PAIRS[cohort]
            for a, b in itertools.product(
                sorted(k for k in labels if labels[k] == f),
                sorted(k for k in labels if labels[k] == g),
            )
        ]
    return pairs


def observed(path, languages, cohort, seed):
    labels, keys, take = public_panel(path, languages, seed)
    extra = _external_blocks(path, languages, keys) if cohort == "external" else None
    pairs = label_pairs(labels, cohort, seed, extra)
    for a, b in pairs:
        yield (
            f"{seed}:{a}:{b}",
            a,
            a,
            labels[a],
            take(a, 0),
            take(a, 10),
            take(a, 20),
            extra[b] if cohort == "external" else take(b, 20),
        )


def evaluate(rows, rates):
    """Missingness exclusions apply to the novelty diagnostic, never to alert counts."""
    rates = sorted(set(rates))
    summary = defaultdict(Counter)
    valid = Counter()
    total = 0
    same_seen = set()
    for tag, control_id, name, family, h, r, t, a in rows:
        total += 1
        result = novelty(h, r, t, a)
        if result is not None:
            valid.update(result)
            valid["pairs"] += 1
        if not rates:
            continue
        ref = profile(name, family, r, "direct")
        prior = profile(name, family, h, "history")
        history = historical_answers(ref, [prior])
        for rate in rates:
            if rate == 0:
                # Public pairs reuse the same genuine batch. Synthetic seeds do not.
                if control_id in same_seen:
                    continue
                same_seen.add(control_id)
            summary[rate].update(paired(mix(t, a, tag, rate), ref.single_token, history, {}))
    if not total:
        raise ValueError("No matched trials")
    return dict(
        pairs=total,
        novelty_pairs=valid["pairs"],
        novelty={
            k: round(valid[k] / valid["pairs"], 6) if valid["pairs"] else None
            for k in ("same", "alternative")
        },
        rates={rate: alert_counts(c) for rate, c in summary.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort", choices=("original", "cross", "other", "external"), default="original"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=int, default=125)
    parser.add_argument("--rates", type=int, choices=(0, 5, 10, 25, 100), nargs="+", default=[])
    args = parser.parse_args()
    if args.dataset:
        rows = observed(args.dataset, args.languages.split("-"), args.cohort, args.seed)
    elif args.cohort in ("original", "cross") and args.seeds > 0:
        rows = synthetic(args.cohort, args.seed, args.seeds)
    else:
        parser.error("Simulation needs a positive seed count and original/cross cohort")
    print(json.dumps(evaluate(rows, args.rates), indent=2))
