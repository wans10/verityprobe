"""Offline estimates of question usefulness from independent enrollments."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import fmean

from verityprobe.models import SingleTokenDistribution

# Eight good answers are already required by the supplemental checks.
# Keep one out to predict natural novelty, regardless of enrollment depth.
CONTEXT_SIZE = 7


@dataclass(frozen=True)
class ProbeQuality:
    probe_id: str
    models: int
    families: int
    same_unseen: float
    other_unseen: float

    @property
    def gap(self) -> float:
        return self.other_unseen - self.same_unseen


def _unseen(n: int, count: int) -> float:
    """Probability a uniform sample of seven excludes all copies of a token."""
    return math.comb(n - count, CONTEXT_SIZE) / math.comb(n, CONTEXT_SIZE)


def _score(key: str, by_family: Mapping[str, list[dict[str, int]]]) -> ProbeQuality:
    # Equal family weights, then equal model weights within each family.
    # Aggregate probabilities, never raw counts from different enrollments.
    means = {}
    total = Counter()
    for family, rows in by_family.items():
        rates = Counter()
        for row in rows:
            n = sum(row.values())
            for token, count in row.items():
                rates[token] += count / n / len(rows)
        means[family] = rates
        total.update(rates)

    same, other = [], []
    for family, rows in by_family.items():
        own, foreign = [], []
        for row in rows:
            n = sum(row.values())
            # Hold one out of this ID before drawing the seven examples.
            own.append(math.fsum(count / n * _unseen(n - 1, count - 1) for count in row.values()))
            # Other IDs are independent. Compute the shared mass over just
            # this ID's vocabulary, so all unseen vocabulary is retained.
            shared = math.fsum(
                (total[token] - means[family][token]) / (len(means) - 1) * (1 - _unseen(n, count))
                for token, count in row.items()
            )
            foreign.append(max(0.0, min(1.0, 1 - shared)))
        same.append(fmean(own))
        other.append(fmean(foreign))
    return ProbeQuality(
        key, sum(map(len, by_family.values())), len(by_family), fmean(same), fmean(other)
    )


def consistent_row(key: str, row: SingleTokenDistribution) -> bool:
    """Check count integrity separately from coverage and sampling depth."""
    if (
        not isinstance(row, SingleTokenDistribution)
        or row.probe_id != key
        or not isinstance(key, str)
        or not key.strip()
        or not isinstance(row.counts, dict)
        or type(row.total_trials) is not int
        or type(row.error_count) is not int
        or row.error_count < 0
        or any(
            not isinstance(k, str) or not k.strip() or type(v) is not int or v <= 0
            for k, v in row.counts.items()
        )
    ):
        return False
    return sum(row.counts.values()) + row.error_count <= row.total_trials


def usable_row(key: str, row: SingleTokenDistribution) -> bool:
    if not consistent_row(key, row):
        return False
    n = sum(row.counts.values())
    return n > CONTEXT_SIZE and 5 * n >= 4 * row.total_trials


def measure_probes(
    families: Mapping[str, list[Mapping[str, SingleTokenDistribution]]],
) -> list[ProbeQuality]:
    """Compare normalized, deduplicated ID distributions in one compatible cohort."""
    grouped = defaultdict(lambda: defaultdict(list))
    for family in sorted(families):
        for answers in families[family]:
            for key, row in answers.items():
                if usable_row(key, row):
                    grouped[key][family].append(row.counts)
    scores = [_score(k, rows) for k, rows in grouped.items() if len(rows) >= 2]
    return sorted(scores, key=lambda s: (-round(s.gap, 12), s.probe_id))
