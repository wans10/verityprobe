"""Paired offline replay of clipped tasks and scores on mock responses."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.probes.hard_probes import HARD_PROBES, evaluate_hard_probe
from verityprobe.providers import MOCK_PERSONAS, MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

# Same random streams for all short answers within a seed.
SCENARIOS = {
    "clean": ((), False),
    "clip_style": (("behavioral",), False),
    "clip_hard": (("hard",), False),
    "clip_both": (("behavioral", "hard"), False),
    "switch_hard": ((), True),
    "switch_clip_hard": (("hard",), True),
}


class Relay(MockLLMBackend):
    def __init__(self, seed, scenario):
        super().__init__(seed)
        self.clip, self.switch = SCENARIOS[scenario]

    async def complete(self, endpoint, prompt, **kwargs):
        kind = kwargs["probe_kind"]
        relay = endpoint.base_url == "mock://relay"
        actual = endpoint
        if relay and self.switch and kind == "hard":
            actual = endpoint.model_copy(update={"model": "sim-deepseek-v3"})
        response = await super().complete(actual, prompt, **kwargs)
        response.echoed_model = endpoint.model
        if relay and kind in self.clip:
            response.text = response.text[:5]
            response.truncated = True
            response.finish_reason = "length"
        return response


async def replay(start, seeds):
    if seeds < 1:
        raise ValueError("Need at least one seed")
    direct = EndpointConfig(base_url="mock://direct", provider="mock", model="sim-gpt-flagship")
    relay = direct.model_copy(update={"base_url": "mock://relay"})
    output = {}
    with tempfile.TemporaryDirectory() as temp:
        registry = FingerprintRegistry(Path(temp) / "official", Path(temp) / "user")
        for depth in ("quick", "standard", "deep"):
            output[depth] = {}
            for scenario in SCENARIOS:
                calls = Counter()
                verdicts = []
                for seed in range(start, start + seeds):
                    async with UnifiedLLMClient(mock_backend=Relay(seed, scenario)) as client:
                        result = await VerityProbeEngine(registry, client).verify_live_ab(
                            relay, direct, depth=depth
                        )
                    calls[result.probe_stats["total_calls"]] += 1
                    verdicts.append(result.verdict)
                output[depth][scenario] = dict(
                    verdicts=dict(Counter(verdicts)),
                    calls=dict(calls),
                    alert_seeds=[
                        start + i
                        for i, verdict in enumerate(verdicts)
                        if verdict in ("FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
                    ],
                )
    return output


def fixed_examples():
    # Imported here so the paired replay also runs against the previous version.
    from verityprobe.probes.behavior_checks import check_behavior

    observations = {}
    for name, persona in MOCK_PERSONAS.items():
        values = {
            p.probe_id: check_behavior(p.probe_id, persona["styles"][p.probe_id])
            for p in BEHAVIORAL_PROBES
        }
        observations[name] = values
    pairs = list(combinations(observations, 2))
    identical = [(a, b) for a, b in pairs if observations[a] == observations[b]]
    hard = {
        p.probe_id: dict(
            Counter(
                evaluate_hard_probe(p.probe_id, persona["hard_responses"][p.probe_id]).score
                for persona in MOCK_PERSONAS.values()
            )
        )
        for p in HARD_PROBES
    }
    return dict(observations=observations, pairs=len(pairs), identical=identical, hard_scores=hard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=21190)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    results = {"replay": asyncio.run(replay(args.start, args.seeds))}
    if not args.replay_only:
        results["fixtures"] = fixed_examples()
    print(json.dumps(results, indent=2))
