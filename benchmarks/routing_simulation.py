"""Exercise the live A/B code offline using only the built-in synthetic endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter
from pathlib import Path

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

ROUTES = {
    "genuine": "genuine-relay-gpt",
    "mixed": "partial-spoof-gpt-25pct-deepseek",
    "replaced": "spoof-gpt-as-deepseek",
}


class HiddenUsage(MockLLMBackend):
    async def complete(self, *args, **kwargs):
        result = await super().complete(*args, **kwargs)
        result.prompt_tokens = result.completion_tokens = None
        return result


def endpoint(route):
    return EndpointConfig(base_url=f"mock://{route}", model="sim-gpt-flagship", provider="mock")


async def evaluate(seeds=20, adaptive=False):
    if seeds < 1:
        raise ValueError("Need at least one seed")
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        registry = FingerprintRegistry(root / "official", root / "user")
        for depth in ("quick", "standard", "deep"):
            for scenario, route in ROUTES.items():
                for backend in (MockLLMBackend, HiddenUsage):
                    results = Counter()
                    extra = 0
                    for seed in range(seeds):
                        async with UnifiedLLMClient(mock_backend=backend(seed=seed)) as client:
                            engine = VerityProbeEngine(registry=registry, client=client)
                            report = await engine.verify_live_ab(
                                endpoint(route),
                                endpoint("official-gpt"),
                                depth=depth,
                                adaptive=adaptive,
                            )
                        results[report.verdict] += 1
                        extra += report.probe_stats["target"].get("followup_calls", 0)
                    rows.append(
                        dict(
                            depth=depth,
                            scenario=scenario,
                            usage=backend is MockLLMBackend,
                            seeds=seeds,
                            verdicts=dict(results),
                            adaptive=adaptive,
                            extra_calls_per_side=extra,
                        )
                    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.seeds, args.adaptive)), indent=2))
