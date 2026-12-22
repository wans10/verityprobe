"""Offline full A/B replay with a virtual delay and no usage or provider identifiers."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from verityprobe import schedule
from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry

if __package__:
    from .history_weighting import SIM_PAIRS
else:
    from history_weighting import SIM_PAIRS


class Switch(MockLLMBackend):
    def __init__(self, seed, alternative, mode):
        super().__init__(seed)
        self.changed = False
        self.mode = mode
        self.alternative = alternative
        self.calls = Counter()

    async def pause(self, seconds):
        if self.changed or seconds != 30:
            raise ValueError("Unexpected schedule")
        self.changed = True
        await asyncio.sleep(0)

    async def complete(self, endpoint, prompt, **kwargs):
        original = endpoint
        side = endpoint.base_url.removeprefix("mock://")
        self.calls[side, kwargs["probe_kind"], self.changed] += 1
        if self.changed and self.mode in ("both", side):
            endpoint = endpoint.model_copy(update={"model": self.alternative})
        reply = await super().complete(endpoint, prompt, **kwargs)
        reply.prompt_tokens = reply.completion_tokens = None
        reply.response_id = reply.system_fingerprint = None
        reply.echoed_model = original.model
        return reply


async def evaluate(seed, seeds):
    if seeds < 1:
        raise ValueError("Expected a positive seed count")
    results = defaultdict(Counter)
    with tempfile.TemporaryDirectory() as temp:
        registry = FingerprintRegistry(Path(temp) / "official", Path(temp) / "user")
        for name, alt in SIM_PAIRS["original"] + SIM_PAIRS["cross"]:
            direct = EndpointConfig(base_url="mock://direct", model=name, provider="mock")
            relay = direct.model_copy(update={"base_url": "mock://relay"})
            for stream in range(seed, seed + seeds):
                for mode in ("neither", "relay", "direct", "both"):
                    backend = Switch(stream, alt, mode)
                    clock = SimpleNamespace(Barrier=asyncio.Barrier, sleep=backend.pause)
                    async with UnifiedLLMClient(mock_backend=backend) as client:
                        with patch.object(schedule, "asyncio", clock):
                            result = await VerityProbeEngine(registry, client).verify_live_ab(
                                relay,
                                direct,
                                split_delay=30,
                            )
                    if result.probe_stats["total_calls"] != 406 or any(
                        backend.calls[side, "single_token", second] != 90
                        for side in ("relay", "direct")
                        for second in (True, False)
                    ):
                        raise ValueError("Probe budget changed")
                    results[mode][result.verdict] += 1
                    results[mode]["unstable_reference"] += int(
                        result.similarity_status == "unstable_reference"
                    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=993805)
    parser.add_argument("--seeds", type=int, default=40)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(evaluate(args.seed, args.seeds)), sort_keys=True, indent=2))
