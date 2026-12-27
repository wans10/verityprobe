"""Offline controls for the optional reasoning check."""

import json

from verityprobe.probes.reasoning_tasks import NAMES, VARIANTS, Candidate, candidates, score

__all__ = ["NAMES", "VARIANTS", "Candidate", "candidates", "score", "screen"]


def screen(left, right):
    """Preselect only from the first three variants. Report validation separately."""
    expected = {(n, v) for n in NAMES for v in VARIANTS}
    for panel in (left, right):
        if set(panel) != expected or any(
            v is not None and type(v) is not bool for v in panel.values()
        ):
            raise ValueError("incomplete_panel")
    selected = reproduced = missing = reversed_count = 0
    for name in NAMES:
        pairs = [(left[name, v], right[name, v]) for v in VARIANTS]
        missing += any(None in pair for pair in pairs)
        if any(None in pair for pair in pairs[:-1]):
            continue
        if len(set(pairs[:-1])) == 1 and pairs[0][0] != pairs[0][1]:
            selected += 1
            reproduced += pairs[-1] == pairs[0]
            reversed_count += pairs[-1] == pairs[0][::-1]
    return {
        "selected": selected,
        "reproduced": reproduced,
        "missing": missing,
        "reversed": reversed_count,
    }


if __name__ == "__main__":
    panel = list(candidates())
    print(
        json.dumps(
            {
                "formats": len(NAMES),
                "verified_variants": len(panel),
                "screen_per_model": len(NAMES) * 3,
                "validation_per_model": len(NAMES),
            }
        )
    )
