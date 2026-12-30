"""Optional operator-supplied short-answer controls for a retest lead.

The panel stays separate from the signed registry. Its members never enter a
ranking or an identity decision. Only a fixed status leaves this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

from verityprobe.coded import CodedRow
from verityprobe.models import PROBE_PACK_VERSION
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.within_provider import _records, _tail, _tv_count

# A partial panel changes the nearest-control test. Never fill gaps from the
# personal registry or include an unpaired proxy as a reference.
MEMBERS = ("deepseek-flash", "kimi-k2.6", "qwen3.8-flash", "glm-4.5-air")
FORMAT = "verityprobe-review-v1"
METERED_FORMAT = "verityprobe-review-v2"
EXTENDED_FORMAT = "verityprobe-review-v3"
EXTENDED_MEMBERS = (*MEMBERS, "doubao-seed-2-1-turbo-260628")
MAX_BYTES = 96 * 1024


def _unique(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def valid_deltas(deltas: object) -> bool:
    return (
        isinstance(deltas, dict)
        and deltas.keys() == TOKENIZER_PAYLOADS.keys()
        and len(deltas) == 12
        and all(type(n) is int and 0 < n <= 10_000_000 for n in deltas.values())
        and len(set(deltas.values())) >= 3
    )


def _read_panel(raw: bytes, pin: str) -> tuple[list[Answers], list[dict[str, int]]]:
    if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("wrong local panel")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(doc, dict) or doc.get("format") not in (
        FORMAT,
        METERED_FORMAT,
        EXTENDED_FORMAT,
    ):
        raise ValueError("unexpected panel format")
    # A v3 file must include the exact dated direct control and paired meter.
    # Do not silently fall back to the smaller panel when one entry is missing.
    members = EXTENDED_MEMBERS if doc["format"] == EXTENDED_FORMAT else MEMBERS
    metered = doc["format"] != FORMAT
    fields = {"format", "pack", "controls"}
    if metered:
        fields.add("deltas")
    if (
        doc.keys() != fields
        or doc["pack"] != PROBE_PACK_VERSION
        or not isinstance(doc["controls"], dict)
        or doc["controls"].keys() != set(members)
    ):
        raise ValueError("unexpected panel")
    meters = []
    if metered:
        extra = doc["deltas"]
        if not isinstance(extra, dict) or extra.keys() != set(members):
            raise ValueError("missing metering controls")
        for name in members:
            values = extra[name]
            if not valid_deltas(values) or values in meters:
                raise ValueError("invalid or ambiguous metering control")
            meters.append(values)
    panel: list[Answers] = []
    for name in members:
        incoming = doc["controls"][name]
        if not isinstance(incoming, dict) or incoming.keys() != STANDARD:
            raise ValueError("missing questions")
        rows: Answers = {}
        for key, counts in incoming.items():
            if (
                not isinstance(counts, dict)
                or not 1 <= len(counts) <= 10
                or any(
                    not re.fullmatch(r"~[0-9a-f]{64}", word) or type(n) is not int or n <= 0
                    for word, n in counts.items()
                )
                or sum(counts.values()) != 10
            ):
                raise ValueError("invalid coded frequencies")
            rows[key] = CodedRow(probe_id=key, total_trials=10, counts=counts)
        if any(rows == previous for previous in panel):
            raise ValueError("duplicate reference")
        panel.append(rows)
    return panel, meters


def _decode(raw: bytes, pin: str) -> list[Answers]:
    return _read_panel(raw, pin)[0]


def _distance(
    query: Answers, ref: Answers, *, keys: frozenset[str] = STANDARD
) -> tuple[float, dict[str, float], dict[str, float]]:
    js, tv = {}, {}
    for key in keys:
        a, b = query[key].counts, ref[key].counts
        js[key] = jensen_shannon_divergence(a, b)
        tv[key] = _tv_count(a, b) / 10
    return math.fsum(js.values()) / len(keys), js, tv


def _supports(
    query: Answers, refs: list[Answers], panel: list[Answers], *, required: Answers | None = None
) -> bool:
    if (
        len(refs) != 12
        or len(panel) not in (len(MEMBERS), len(EXTENDED_MEMBERS))
        or len(STANDARD) != 18
    ):
        return False
    ranked = sorted(((_distance(query, p), p) for p in panel), key=lambda v: v[0][0])
    (mean, js, tv), chosen = ranked[0]
    if (
        (required is not None and chosen is not required)
        or not 0 <= mean <= 0.15
        or not ranked[1][0][0] - mean > 1e-12
        or sum(query[k].counts != chosen[k].counts for k in STANDARD) < 3
        or not 0.01 <= _tail(_records(query, chosen), STANDARD) <= 1
    ):
        return False
    for ref in refs:
        far, other_js, other_tv = _distance(query, ref)
        if not far - mean >= 0.06:
            return False
        # Removing the two largest advantages gives the worst of all 153
        # pairs. Test both metrics separately against each signed reference.
        for other, near in ((other_js, js), (other_tv, tv)):
            gaps = sorted(other[k] - near[k] for k in STANDARD)
            if not math.fsum(gaps[:-2]) / 16 > 1e-12:
                return False
    return True


def _load_local() -> tuple[list[Answers], list[dict[str, int]]] | str:
    """Load the complete pinned snapshot or a non-identifying failure reason."""
    name = os.environ.get("VERITYPROBE_REVIEW_PANEL")
    pin = os.environ.get("VERITYPROBE_REVIEW_SHA256")
    if name is None and pin is None:
        return "disabled"
    if not name or not pin or not re.fullmatch(r"[0-9a-f]{64}", pin):
        return "unavailable"
    try:
        path = Path(name)
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            return "unavailable"
        with path.open("rb") as f:
            return _read_panel(f.read(MAX_BYTES + 1), pin)
    except (OSError, ValueError, RecursionError):
        # Do not disclose local paths, parser errors, control names or counts.
        return "unavailable"


def corroborate(
    query: Answers, refs: list[Answers], *, deltas: dict[str, int] | None = None
) -> str:
    """Read the local operator's pinned file only for a pre-existing lead."""
    snapshot = _load_local()
    if isinstance(snapshot, str):
        return snapshot
    panel, meters = snapshot
    required = None
    if deltas is not None:
        if not meters:
            return "unmetered"
        if not valid_deltas(deltas) or deltas not in meters:
            return "no_support"
        # Keep every competitor. Picking a winner by metering alone
        # would let a contradictory answer distribution escape review.
        required = panel[meters.index(deltas)]
    return "supported" if _supports(query, refs, panel, required=required) else "no_support"
