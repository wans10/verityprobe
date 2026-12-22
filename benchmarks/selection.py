"""Choose a fixed-size prompt panel from independent historical enrollments."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations

from verityprobe.models import PROBE_PACK_VERSION, FingerprintProfile, ModelFamily, ScanDepth
from verityprobe.probes.single_token import (
    CONSTRAINED_PROBES,
    PROBE_BY_ID,
    get_probes_for_depth,
)
from verityprobe.stats import sampling_settings_differ, select_references


def _separation(left: Counter[str], right: Counter[str]) -> float:
    """Squared L2 separation with the finite-sample variance term removed."""
    n, m = left.total(), right.total()
    a = sum(v * (v - 1) for v in left.values()) / (n * (n - 1))
    b = sum(v * (v - 1) for v in right.values()) / (m * (m - 1))
    cross = sum(x * right[key] for key, x in left.items()) / (n * m)
    return a + b - 2 * cross


def panel_scores(
    profiles: list[FingerprintProfile],
    *,
    family: ModelFamily,
    claimed_id: str,
    pack: str,
    simulated: bool,
    settings: dict,
    excluded_ids: Sequence[str] = (),
) -> dict[str, float]:
    """Score common prompts before seeing any answers in the verification batch."""
    excluded = {name.strip().casefold() for name in (claimed_id, *excluded_ids)}
    candidates = select_references(profiles, probe_pack_version=pack, simulated=simulated)
    by_probe = defaultdict(lambda: defaultdict(Counter))
    for p in candidates:
        if (
            p.family == "unknown"
            or p.model_id.strip().casefold() in excluded
            or sampling_settings_differ(settings, p.sampling_settings)
        ):
            continue
        for key, d in p.single_token.items():
            n = sum(d.counts.values())
            if n >= 5 and n >= 0.8 * max(n + d.error_count, d.total_trials):
                by_probe[key][p.family].update(d.counts)
    scores = {}
    for key, entries in by_probe.items():
        if len(entries) < 2:
            continue
        pairs = combinations(sorted(entries), 2)
        distances = [
            _separation(entries[a], entries[b])
            for a, b in pairs
            if family not in entries or family in (a, b)
        ]
        scores[key] = sum(distances) / len(distances)
    return scores


def choose_panel(
    default: list[str],
    scores: Mapping[str, float],
    languages: Mapping[str, str],
    controls: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Preserve the language budget and at least one format control per language."""
    replacements = {}
    for lang, size in Counter(languages[k] for k in default).items():
        original = [key for key in default if languages[key] == lang]
        ranked = sorted(
            (key for key in scores if languages.get(key) == lang),
            key=lambda key: (-scores[key], key not in original, key),
        )
        if len(ranked) <= size or scores[ranked[0]] <= 0:
            continue
        selected = ranked[:size]
        if controls.intersection(original) and not controls.intersection(selected):
            control = next((k for k in ranked if k in controls), None)
            if control is None:
                continue
            selected[-1] = control
        outgoing = [k for k in original if k not in selected]
        incoming = [k for k in selected if k not in original]
        replacements.update(zip(outgoing, incoming, strict=True))
    # Unchanged questions keep their exact slots, including in paired replays.
    return [replacements.get(k, k) for k in default]


def verification_panel(
    profiles: list[FingerprintProfile],
    *,
    depth: ScanDepth,
    family: ModelFamily,
    claimed_id: str,
    relay_id: str,
    simulated: bool,
    settings: dict,
    reference: FingerprintProfile | None = None,
) -> list[str] | None:
    """Return a replacement only when the library can support the current budget."""
    default = [p.probe_id for p in get_probes_for_depth(depth)[0]]
    if not profiles or len(default) == len(PROBE_BY_ID):
        return None
    scores = panel_scores(
        profiles,
        family=family,
        claimed_id=claimed_id,
        pack=PROBE_PACK_VERSION,
        simulated=simulated,
        settings=settings,
        excluded_ids=[relay_id],
    )
    if reference is not None:
        # Consult only the availability of the tested reference, never its answer labels.
        scores = {
            k: score
            for k, score in scores.items()
            if k in reference.single_token and sum(reference.single_token[k].counts.values()) >= 3
        }
    panel = choose_panel(
        default, scores, {k: p.lang for k, p in PROBE_BY_ID.items()}, CONSTRAINED_PROBES
    )
    return panel if panel != default else None
