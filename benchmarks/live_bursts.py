"""Replay the complete standard live A/B code path with no network calls."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

if __package__:
    from .history_weighting import ALERTS, SIM_PAIRS
    from .live_history import SimulatedRelay
else:
    from history_weighting import ALERTS, SIM_PAIRS
    from live_history import SimulatedRelay


class ScheduledRelay(SimulatedRelay):
    """Replace one contiguous block of short requests, keeping all other tasks genuine."""

    def __init__(self, seed, rate, alternative, claimed):
        super().__init__(seed, 0, alternative)
        count = round(180 * rate / 100)
        start = random.Random(f"{seed}:{claimed}:{rate}").randrange(181 - count)
        self.slots = range(start, start + count)
        self.index = 0

    async def complete(self, endpoint, prompt, **kwargs):
        if endpoint.base_url == "mock://relay" and kwargs.get("probe_kind") == "single_token":
            slot = self.index
            self.index += 1
            if slot in self.slots:
                self.replacements += 1
                changed = endpoint.model_copy(update={"model": self.alternative})
                response = await super().complete(changed, prompt, **kwargs)
                response.echoed_model = endpoint.model
                return response
        return await super().complete(endpoint, prompt, **kwargs)


async def evaluate(cohort, start, seeds, rates, independent):
    results = []
    with tempfile.TemporaryDirectory() as temp:
        registry = FingerprintRegistry(Path(temp) / "o", Path(temp) / "u")
        for rate in sorted(set(rates)):
            counts = Counter()
            for claimed, other in SIM_PAIRS[cohort]:
                direct = EndpointConfig(base_url="mock://direct", model=claimed, provider="mock")
                relay = direct.model_copy(update={"base_url": "mock://relay"})
                for seed in range(start, start + seeds):
                    verdicts = []
                    for enabled in (False, True):
                        backend = (
                            SimulatedRelay(seed, rate, other)
                            if independent
                            else ScheduledRelay(seed, rate, other, claimed)
                        )
                        async with UnifiedLLMClient(mock_backend=backend) as client:
                            report = await VerityProbeEngine(registry, client).verify_live_ab(
                                relay, direct, check_bursts=enabled
                            )
                        if report.probe_stats["total_calls"] != 406:
                            raise ValueError("Probe budget changed")
                        if not independent and backend.replacements != len(backend.slots):
                            raise ValueError("Unexpected number of replacements")
                        verdicts.append(report.verdict)
                    before, after = verdicts
                    counts.update(
                        trials=1,
                        before=int(before in ALERTS),
                        after=int(after in ALERTS),
                        gained=int(before not in ALERTS and after in ALERTS),
                        lost=int(before in ALERTS and after not in ALERTS),
                        before_inconclusive=int(before == "INCONCLUSIVE"),
                        after_inconclusive=int(after == "INCONCLUSIVE"),
                    )
            results.append(dict(rate=rate, independent=independent, **counts))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=962500)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--cohort", choices=("original", "cross"), default="original")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument(
        "--rates", type=int, choices=(0, 5, 10, 25), nargs="+", default=[0, 5, 10, 25]
    )
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Need a positive seed count")
    rows = asyncio.run(evaluate(args.cohort, args.seed, args.seeds, args.rates, args.independent))
    print(json.dumps(rows, indent=2))
