"""Offline live A/B replay. Can also run with the b53e8a3 package on PYTHONPATH."""

from __future__ import annotations

import argparse
import asyncio
import inspect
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
    from .confirmation import CROSS_PAIRS, PAIRS
else:
    from confirmation import CROSS_PAIRS, PAIRS


class SimulatedRelay(MockLLMBackend):
    """Hide usage and model identifiers, and route every probe independently."""

    def __init__(self, seed, rate, alternative):
        super().__init__(seed)
        self.rate = rate
        self.alternative = alternative
        self.calls = Counter()
        self.replacements = 0

    async def complete(self, endpoint, prompt, **kwargs):
        original = endpoint
        if endpoint.base_url == "mock://relay":
            key = (kwargs.get("probe_kind"), kwargs.get("probe_id"))
            self.calls[key] += 1
            rng = random.Random(f"route:{self._seed}:{key}:{self.calls[key]}")
            if rng.random() < self.rate / 100:
                self.replacements += 1
                endpoint = endpoint.model_copy(update={"model": self.alternative})
        result = await super().complete(endpoint, prompt, **kwargs)
        result.echoed_model = original.model
        result.response_id = result.system_fingerprint = None
        result.prompt_tokens = result.completion_tokens = None
        return result


async def evaluate(
    pairs,
    seeds,
    rates,
    history,
    adaptive,
    *,
    seed_start=913500,
    history_seed=818117,
    pool_history=False,
    reverse=False,
    focused=False,
    trace=False,
):
    history = history or pool_history
    if seeds < 1:
        raise ValueError("Need a positive seed count")
    # Separate reverse streams even if one claimed model occurs in two pairs.
    stride = len(pairs) if reverse else 1
    if history and seed_start * stride <= history_seed < (seed_start + seeds) * stride:
        raise ValueError("History seed must be separate from live seeds")
    # The same file also drives the old package, which had no weighting option.
    options = {}
    if "use_enrollment" in inspect.signature(VerityProbeEngine.verify_live_ab).parameters:
        options["use_enrollment"] = history
    if pool_history:
        options["pool_history"] = True
    if focused:
        options["focused"] = True
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        for index, (claimed, other) in enumerate(pairs):
            if reverse:
                claimed, other = other, claimed
            root = Path(temp) / str(index)
            registry = FingerprintRegistry(root / "official", root / "user")
            direct = EndpointConfig(base_url="mock://direct", model=claimed, provider="mock")
            target = direct.model_copy(update={"base_url": "mock://relay"})
            if history:
                async with UnifiedLLMClient(
                    mock_backend=MockLLMBackend(seed=history_seed)
                ) as client:
                    await VerityProbeEngine(registry, client).enroll_official(direct, depth="deep")
            for rate in rates:
                verdicts = Counter()
                probes = replaced = 0
                observations = []
                for seed in range(seed_start, seed_start + seeds):
                    stream = seed * stride + index if reverse else seed
                    backend = SimulatedRelay(stream, rate, other)
                    async with UnifiedLLMClient(mock_backend=backend) as client:
                        result = await VerityProbeEngine(registry, client).verify_live_ab(
                            target, direct, depth="standard", adaptive=adaptive, **options
                        )
                    verdicts[result.verdict] += 1
                    probes += result.probe_stats["total_calls"]
                    replaced += backend.replacements
                    if trace:
                        observations.append(
                            dict(
                                seed=stream,
                                verdict=result.verdict,
                                probes=result.probe_stats["total_calls"],
                                replaced=backend.replacements,
                            )
                        )
                rows.append(
                    dict(
                        claimed=claimed,
                        alternative=other,
                        rate=rate,
                        trials=seeds,
                        verdicts=dict(verdicts),
                        probes=probes,
                        replaced=replaced,
                        **({"observations": observations} if trace else {}),
                    )
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=913500)
    parser.add_argument("--history-seed", type=int, default=818117)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument(
        "--rates", type=int, choices=(0, 5, 10, 25, 100), nargs="+", default=(0, 5, 10, 25)
    )
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--pool-history", action="store_true", help="Includes history weighting")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument(
        "--reverse", action="store_true", help="Reverse model pairs with distinct seed streams"
    )
    parser.add_argument("--focused", action="store_true", help="Use the 12-prompt standard panel")
    parser.add_argument(
        "--trace", action="store_true", help="Include per-seed outcomes for paired comparisons"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(
                evaluate(
                    PAIRS + CROSS_PAIRS,
                    args.seeds,
                    args.rates,
                    args.history,
                    args.adaptive,
                    seed_start=args.seed,
                    history_seed=args.history_seed,
                    pool_history=args.pool_history,
                    reverse=args.reverse,
                    focused=args.focused,
                    trace=args.trace,
                )
            ),
            indent=2,
        )
    )
