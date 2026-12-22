"""Full offline A/B replay with identical per-slot routing and an empty registry."""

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
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

if __package__:
    from .history_weighting import ALERTS, SIM_PAIRS
else:
    from history_weighting import ALERTS, SIM_PAIRS


def record(before, after):
    return Counter(
        trials=1,
        standard=int(before in ALERTS),
        focused=int(after in ALERTS),
        gained=int(before not in ALERTS and after in ALERTS),
        lost=int(before in ALERTS and after not in ALERTS),
        standard_inconclusive=int(before == "INCONCLUSIVE"),
        focused_inconclusive=int(after == "INCONCLUSIVE"),
    )


class SlotRelay(MockLLMBackend):
    """Use request positions rather than prompt IDs for the routing coin flips."""

    def __init__(self, seed, claimed, substitute, rate):
        super().__init__(seed)
        self.substitute = substitute
        self.rate = rate
        self.rng = random.Random(f"focus:{claimed}:{substitute}:{seed}")
        self.routes = []

    async def complete(self, endpoint, prompt, **kwargs):
        original = endpoint
        if endpoint.base_url == "mock://relay":
            replace = self.rng.random() < self.rate / 100
            self.routes.append((kwargs["probe_kind"], replace))
            if replace:
                endpoint = endpoint.model_copy(update={"model": self.substitute})
        result = await super().complete(endpoint, prompt, **kwargs)
        result.echoed_model = original.model
        result.response_id = result.system_fingerprint = None
        result.prompt_tokens = result.completion_tokens = None
        return result


async def evaluate(cohort, seed, seeds, rates):
    if seeds < 1:
        raise ValueError("Need positive seeds")
    results = []
    with tempfile.TemporaryDirectory() as temp:
        registry = FingerprintRegistry(Path(temp) / "o", Path(temp) / "u")
        pairs = SIM_PAIRS[cohort]
        for index, (name, alt) in enumerate(pairs):
            direct = EndpointConfig(base_url="mock://direct", provider="mock", model=name)
            target = direct.model_copy(update={"base_url": "mock://relay"})
            for rate in sorted(set(rates)):
                totals = Counter()
                for i in range(seed, seed + seeds):
                    # A claim can recur with different alternatives, even in
                    # zero-routing controls. Give each reverse pair its own draws.
                    stream = i * len(pairs) + index if cohort == "reverse" else i
                    verdicts = []
                    schedules = []
                    for focused in (False, True):
                        backend = SlotRelay(stream, name, alt, rate)
                        async with UnifiedLLMClient(mock_backend=backend) as client:
                            result = await VerityProbeEngine(registry, client).verify_live_ab(
                                target, direct, focused=focused
                            )
                        if result.probe_stats["total_calls"] != 406 or len(backend.routes) != 203:
                            raise ValueError("Probe budget changed")
                        schedules.append(backend.routes)
                        verdicts.append(result.verdict)
                    if schedules[0] != schedules[1]:
                        raise ValueError("Different routes across panels")
                    totals.update(record(*verdicts))
                    totals["replacements"] += sum(flag for _, flag in schedules[0])
                results.append(dict(claimed=name, alternative=alt, rate=rate, **totals))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=sorted(SIM_PAIRS), default="original")
    parser.add_argument("--seed", type=int, default=804120)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument(
        "--rates", type=int, nargs="+", choices=(0, 5, 10, 25, 100), default=[0, 5, 10, 25, 100]
    )
    args = parser.parse_args()
    print(
        json.dumps(asyncio.run(evaluate(args.cohort, args.seed, args.seeds, args.rates)), indent=2)
    )
