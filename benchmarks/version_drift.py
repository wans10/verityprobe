"""Offline, matched-depth revision checks. All answers are simulated."""

from __future__ import annotations

import json
from collections import Counter

from verityprobe.models import FingerprintProfile
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.profile_health import compare_revisions

if __package__:
    from .history_weighting import mix
    from .panel_simulation import draw
else:
    from history_weighting import mix
    from panel_simulation import draw


def sample(seed, rate=0, depth="standard"):
    prompts, n = get_probes_for_depth(depth)

    def answers(model):
        return {p.probe_id: draw(model, p.probe_id, seed, n) for p in prompts}

    return FingerprintProfile(
        profile_id=f"openai_sim_{depth}",
        model_id="sim-gpt-flagship",
        display_name="Offline demo",
        source="demo",
        provider="mock",
        family="openai",
        depth=depth,
        sampling_settings={
            "api_mode": "mock",
            "supports_temperature": True,
            "reasoning_effort": None,
        },
        single_token=mix(
            answers("sim-gpt-flagship"), answers("sim-deepseek-v3"), f"revision:{seed}", rate
        ),
    )


def simulate():
    for rate in [0, 5, 10, 25, 100]:
        counts = Counter(tested=0, shift=0, skipped=0)
        for seed in range(100):
            data = compare_revisions(sample(seed, rate), sample(300 + seed))
            counts["tested"] += 1
            counts["shift"] += int(data.get("suspect", False))
            counts["skipped"] += int(not data["available"])
        yield {"rate": rate, **counts}


if __name__ == "__main__":
    print(json.dumps(list(simulate()), indent=2))
