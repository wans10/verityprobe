"""Paired first-pass short-answer benchmark for an existing same-ID enrollment.

No API calls. Public records are Bruckner, Zenodo 21278557, CC BY 4.0.
Only use the request labels for forming test cases, never to score the relay.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import FingerprintProfile, ProtocolDNA
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.routing import family_counts, historical_answers, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .confirmation import CROSS_PAIRS, PAIRS
    from .panel_selection import UNSEEN, UNSEEN_PAIRS
    from .panel_simulation import draw, wrap
    from .public_fingerprints import FAMILIES, records
else:
    from confirmation import CROSS_PAIRS, PAIRS
    from panel_selection import UNSEEN, UNSEEN_PAIRS
    from panel_simulation import draw, wrap
    from public_fingerprints import FAMILIES, records

RATES = (0, 5, 10, 25, 100)
PUBLIC_PAIRS = {
    "original": (("openai", "deepseek"), ("anthropic", "kimi")),
    "cross": (("qwen", "glm"), ("doubao", "kimi")),
    "other": UNSEEN_PAIRS,
}
SIM_PAIRS = {
    "original": PAIRS,
    "cross": CROSS_PAIRS,
    "reverse": tuple((b, a) for a, b in PAIRS + CROSS_PAIRS),
}
ALERTS = {"SUSPICIOUS_MODIFIED", "FAKE_SPOOFED"}


def profile(model, family, answers, split):
    return FingerprintProfile(
        profile_id=f"{split}/{model}",
        model_id=model,
        display_name=model,
        family=family,
        provider="mock",
        source="demo",
        probe_pack_version="offline-history-v1",
        sampling_settings={
            "supports_temperature": True,
            "api_mode": "mock",
            "reasoning_effort": None,
        },
        single_token={key: wrap(key, row) for key, row in answers.items()},
    )


def paired(batch, direct, history, bank):
    short = compare_single_token_profiles(batch, direct)
    if not short["sufficient_data"]:
        return Counter(trials=1, inconclusive=1)

    standard = routing_test(batch, direct, bank)
    rare = routing_test(batch, direct, bank, supplemental=True)
    weighted = (
        routing_test(batch, direct, bank, supplemental=True, history=history) if history else rare
    )

    def alert(direction):
        verdict = fuse_verification_verdict({**short, "routing": direction}, {}, {}, ProtocolDNA())[
            0
        ]
        return verdict in ALERTS

    before, fallback, after = map(alert, (standard, rare, weighted))
    return Counter(
        trials=1,
        eligible=int(bool(history)),
        before=int(before),
        rare=int(fallback),
        after=int(after),
        gained=int(after and not before),
        lost=int(before and not after),
        rare_lost=int(before and not fallback),
    )


def mix(primary, alternative, seed, rate):
    batch = {}
    for key, answers in primary.items():
        rng = random.Random(f"{seed}:{key}")
        values = [
            alternate if rng.random() < rate / 100 else genuine
            for genuine, alternate in zip(answers, alternative[key], strict=True)
        ]
        batch[key] = wrap(key, values)
    return batch


def simulations(pairs, start, seeds, rates, depth, library, history_trials=20):
    probes, n = get_probes_for_depth(depth)
    # A reverse cohort can contain the same claimed model twice (e.g. Kimi).
    # Its two negative controls need independent streams even at zero routing.
    multiplicity = Counter(a for a, _ in pairs)
    for claimed, alt in pairs:
        family = MOCK_PERSONAS[claimed]["family"]
        for i in range(start, start + seeds):
            tag = f"vp-hist-v1:{i}:{claimed}:{depth}"
            if multiplicity[claimed] > 1:
                tag += f":{alt}"

            def block(model, label, count, tag=tag):
                return {p.probe_id: draw(model, p.probe_id, tag + label, count) for p in probes}

            direct = profile(claimed, family, block(claimed, "direct", n), "direct")
            prior = profile(claimed, family, block(claimed, "history", history_trials), "history")
            history = historical_answers(direct, [prior])
            groups = {}
            if library:
                groups = family_counts(
                    direct,
                    [
                        profile(
                            name, meta["family"], block(name, "history", history_trials), "history"
                        )
                        for name, meta in MOCK_PERSONAS.items()
                    ],
                )
            a, b = block(claimed, "relay", n), block(alt, "alternate", n)
            for rate in rates:
                yield rate, paired(mix(a, b, tag, rate), direct.single_token, history, groups)


def public_blocks(dataset, languages):
    # Keep the original repetition numbers even when an answer is missing.
    # 0-9 enrollment, 10-19 direct, 20-29 relay (both original and alternative).
    blocks = defaultdict(lambda: defaultdict(lambda: [""] * 30))
    seen = set()
    families = {**FAMILIES, **UNSEEN}
    labels = {}
    for row in records(dataset):
        model = row["model"]
        fam = families.get(model.partition("/")[0])
        rep = row["rep"]
        if (
            not fam
            or row["run_id"] != "main-02"
            or row["temperature"] != 1
            or row["lang"] not in languages
            or row["task_id"] == "secret-password"
            or not 0 <= rep < 30
        ):
            continue
        key = row["task_id"] + "." + row["lang"]
        if (model, key, rep) in seen:
            raise ValueError("Duplicate public observation")
        seen.add((model, key, rep))
        labels[model] = fam
        values = blocks[model][key]
        if row["answer_class"] == "valid" and row["normalized"]:
            values[rep] = row["normalized"]
    if not seen:
        raise ValueError("No usable public records")
    return blocks, labels


def public_panel(dataset, languages, seed):
    blocks, labels = public_blocks(dataset, languages)
    # Select one fixed bilingual panel without consulting response availability.
    prompts = sorted(set().union(*(set(rows) for rows in blocks.values())))
    rng = random.Random(seed)
    keys = [
        k
        for lang in languages
        for k in rng.sample([k for k in prompts if k.endswith("." + lang)], 9)
    ]

    def block(model, offset):
        return {k: blocks[model][k][offset : offset + 10] for k in keys}

    return labels, keys, block


def public_trials(dataset, languages, pairs, seed, rates, library):
    labels, _, block = public_panel(dataset, languages, seed)
    prior = [profile(m, labels[m], block(m, 0), "prior") for m in sorted(labels)]
    for declared, substitute in pairs:
        for model in sorted(m for m, f in labels.items() if f == declared):
            direct = profile(model, declared, block(model, 10), "direct")
            history = historical_answers(direct, prior)
            bank = family_counts(direct, prior) if library else {}
            a = block(model, 20)
            if 0 in rates:
                yield 0, paired(mix(a, a, seed, 0), direct.single_token, history, bank)
            for alt in sorted(m for m, f in labels.items() if f == substitute):
                b = block(alt, 20)
                for rate in rates:
                    if rate:
                        batch = mix(a, b, f"{seed}:{model}:{alt}", rate)
                        yield rate, paired(batch, direct.single_token, history, bank)


def alert_counts(counts):
    fields = (
        "trials",
        "eligible",
        "inconclusive",
        "before",
        "rare",
        "after",
        "gained",
        "lost",
        "rare_lost",
    )
    return {key: counts[key] for key in fields}


def summarize(rows):
    totals = defaultdict(Counter)
    for rate, row in rows:
        totals[rate].update(row)
    return [dict(rate=rate, **alert_counts(c)) for rate, c in sorted(totals.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort", choices=sorted(PUBLIC_PAIRS.keys() | SIM_PAIRS.keys()), default="original"
    )
    parser.add_argument("--library", action="store_true")
    parser.add_argument("--depth", choices=("quick", "standard", "deep"), default="standard")
    parser.add_argument("--rates", type=int, nargs="+", choices=RATES, default=RATES)
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--seeds", type=int, default=250)
    parser.add_argument(
        "--history-trials",
        type=int,
        choices=(10, 20),
        help="Synthetic prior sample size per prompt (default 20, public fixed at 10)",
    )
    args = parser.parse_args()
    rates = sorted(set(args.rates))
    if args.dataset:
        if args.history_trials == 20:
            parser.error("Public records allow only ten history observations per prompt")
        if args.cohort not in PUBLIC_PAIRS or args.depth != "standard":
            parser.error("Public replays support original, cross or other at standard depth")
        rows = public_trials(
            args.dataset,
            args.languages.split("-"),
            PUBLIC_PAIRS[args.cohort],
            args.seed,
            rates,
            args.library,
        )
    else:
        if args.cohort not in SIM_PAIRS or args.seeds < 1:
            parser.error("Use original, cross or reverse and a positive number of seeds")
        rows = simulations(
            SIM_PAIRS[args.cohort],
            args.seed,
            args.seeds,
            rates,
            args.depth,
            args.library,
            args.history_trials or 20,
        )
    print(json.dumps(summarize(rows), indent=2))
