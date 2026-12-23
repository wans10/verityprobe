"""Run the full verification path offline with an independent simulated registry.

Use --mode baseline with either version of the engine. Align comparisons by
pair, rate and seed. No usage data or backend identities reach the verifier.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import MOCK_PERSONAS, MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

if __package__:
    from .confirmation import CROSS_PAIRS, PAIRS
    from .live_history import SimulatedRelay
else:
    from confirmation import CROSS_PAIRS, PAIRS
    from live_history import SimulatedRelay


async def simulate(mode, start, seeds, rates):
    pairs = PAIRS + CROSS_PAIRS
    if seeds < 1 or start < 1:
        raise ValueError("Live streams must be positive and separate from enrollment seed 0")
    rows = []
    with tempfile.TemporaryDirectory() as path:
        registry = FingerprintRegistry(Path(path) / "official", Path(path) / "local")
        ids = {}
        async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=0)) as client:
            engine = VerityProbeEngine(registry, client)
            for model in MOCK_PERSONAS:
                ep = EndpointConfig(base_url="mock://prior", provider="mock", model=model)
                profile, _ = await engine.enroll_official(ep, depth="standard")
                ids[model] = profile.profile_id
        for i, (claimed, other) in enumerate(pairs):
            direct = EndpointConfig(base_url="mock://direct", provider="mock", model=claimed)
            relay = direct.model_copy(update={"base_url": "mock://relay"})
            options = {}
            if mode != "baseline":
                # Cycle through alternatives of unrelated pairs before sampling.
                nominee = other if mode == "matched" else pairs[(i + 1) % len(pairs)][1]
                if mode == "wrong" and nominee in (claimed, other):
                    raise ValueError("Bad negative control")
                options["contrast_profile"] = ids[nominee]
            for rate in rates:
                for j in range(start, start + seeds):
                    seed = j * len(pairs) + i
                    backend = SimulatedRelay(seed, rate, other)
                    async with UnifiedLLMClient(mock_backend=backend) as client:
                        report = await VerityProbeEngine(registry, client).verify_live_ab(
                            relay, direct, **options
                        )
                    short = report.layers[0].details
                    if report.probe_stats["total_calls"] != 406:
                        raise RuntimeError("Unexpected change in probe budget")
                    rows.append(
                        {
                            "claimed": claimed,
                            "other": other,
                            "seed": seed,
                            "rate": rate,
                            "probes": report.probe_stats["total_calls"],
                            "replaced": backend.replacements,
                            "verdict": report.verdict,
                            "similarity": report.composite_similarity,
                            "routing": short.get("routing"),
                        }
                    )
    return rows


def summarize(baseline, matched, wrong):
    """Count reversals only after checking that the three runs are paired."""
    totals = defaultdict(Counter)
    seen = set()
    for base, yes, no in zip(baseline, matched, wrong, strict=True):
        key = tuple(base[k] for k in ("claimed", "other", "rate", "seed"))
        if key in seen or base["probes"] != 406 or "contrast" in base["routing"]:
            raise ValueError("Unexpected baseline or duplicate observation")
        seen.add(key)
        row = totals[base["rate"]]
        before = base["verdict"] in ("FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
        row.update(
            trials=1,
            replaced=base["replaced"],
            baseline=int(before),
            inconclusive=int(base["verdict"] == "INCONCLUSIVE"),
        )
        for name, other in (("matched", yes), ("wrong", no)):
            fields = ("claimed", "other", "rate", "seed", "replaced", "probes", "similarity")
            if any(base[k] != other[k] for k in fields):
                raise ValueError("Unpaired live replay or changed similarity")
            info = other["routing"]["contrast"]
            after = other["verdict"] in ("FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
            row[name] += int(after)
            row[name + "_used"] += int(info["applied"])
            row[name + "_inconclusive"] += int(other["verdict"] == "INCONCLUSIVE")
            row[name + "_gained"] += int(after and not before)
            row[name + "_lost"] += int(before and not after)
    if not seen:
        raise ValueError("No live comparisons")
    return [dict(rate=k, **v) for k, v in sorted(totals.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "matched", "wrong"), default="baseline")
    parser.add_argument("--seed", type=int, default=146211)
    parser.add_argument("--seeds", type=int, default=25)
    parser.add_argument(
        "--rates", nargs="+", type=int, choices=(0, 5, 10, 25, 100), default=(0, 5, 10, 25)
    )
    parser.add_argument("--compare", nargs=3, type=Path, metavar=("BASE", "MATCHED", "WRONG"))
    args = parser.parse_args()
    if args.compare:
        data = summarize(*(json.loads(p.read_text(encoding="utf-8")) for p in args.compare))
    else:
        data = asyncio.run(simulate(args.mode, args.seed, args.seeds, args.rates))
    print(json.dumps(data, sort_keys=True))
