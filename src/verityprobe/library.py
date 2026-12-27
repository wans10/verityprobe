"""Signed, data-only direct-provider reference releases. No code or archive extraction."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from verityprobe.coded import CodedRow, valid_output_controls
from verityprobe.models import (
    PROBE_PACK_VERSION,
    FingerprintProfile,
    HardProbeProfile,
    HardProbeResult,
    StylometryProfile,
    TokenizerProfile,
)
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.public_registry import _identity, _metrics, _quality, _require, _unique
from verityprobe.registry import _compute_profile_sha256, enrollment_id
from verityprobe.stats import compute_self_split_half_jsd
from verityprobe.task_coverage import task_coverage
from verityprobe.task_panel import GROUPS, usable_ids, validate_panel

PUBLIC_KEY = bytes.fromhex("eae83445f4485371406a828c58b90b234772d827e92fc4827433e3f5a62024bd")
BUNDLED = Path(__file__).parent / "data" / "library-v1.json"
LEGACY_BUNDLE = BUNDLED.with_name("release-1.json")
MAX_SIZE = 2 * 1024 * 1024
# Only the already published bytes may contain a screening-only reference.
LEGACY_DIGEST = "26d1bb8141d4f0d5d4c2c3206650a827b6c9bb0c2a346bd4e1919ee46def896c"
FIELDS = {
    "model",
    "family",
    "provider",
    "day",
    "settings",
    "rows",
    "baseline_tokens",
    "deltas",
    "features",
    "checks",
    "scores",
    "excluded",
    "scoring",
}


class LibraryError(ValueError):
    """Safe message for update failures."""


@dataclass(frozen=True)
class Release:
    version: int
    released: str
    profiles: tuple[FingerprintProfile, ...]


def canonical(data) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def _profile(data: dict, released: date, version: int) -> FingerprintProfile:
    _require(set(data) == FIELDS, "fields")
    day = date.fromisoformat(data["day"])
    _require(day <= released and data["day"] == day.isoformat(), "date")
    _require(
        set(data["settings"])
        == {
            "api_mode",
            "reasoning_effort",
            "supports_temperature",
            "token_param",
            "min_tokens_single",
        },
        "settings",
    )
    _require(valid_output_controls(data["settings"]), "settings")
    rows = {}
    for k, freq in data["rows"].items():
        _require(
            isinstance(freq, dict)
            and 1 <= len(freq) <= 10
            and all(
                re.fullmatch("[0-9a-f]{64}", w) and type(n) is int and 1 <= n <= 10
                for w, n in freq.items()
            )
            and sum(freq.values()) == 10,
            "counts",
        )
        rows[k] = CodedRow(
            probe_id=k, counts={"~" + w: n for w, n in freq.items()}, total_trials=10
        )
        rows[k]._release_version = version
    _require(len(rows) == 18, "standard")
    tasks = {t.probe_id: t for t in get_hard_probes_for_depth("standard")}
    scores = {}
    for k, (score, passed, tokens) in data["scores"].items():
        q = tasks[k]
        scores[k] = HardProbeResult.model_validate(
            {
                "probe_id": k,
                "label_zh": q.label_zh,
                "label_en": q.label_en,
                "score": score,
                "passed": passed,
                "prompt_tokens": tokens,
            },
            strict=True,
        )
    _require(set(scores) | set(data["excluded"]) == set(tasks), "tasks")
    hard = HardProbeProfile.model_validate(
        {
            "scoring_version": data["scoring"],
            "results": scores,
            "available": bool(scores),
            "excluded": data["excluded"],
        },
        strict=True,
    )
    p = FingerprintProfile(
        family=data["family"],
        provider=data["provider"],
        model_id=data["model"],
        display_name=data["model"],
        profile_id=enrollment_id(data["family"], data["model"], "standard"),
        created_at=day.isoformat() + "T00:00:00+00:00",
        source="official",
        depth="standard",
        sampling_settings=data["settings"],
        single_token=rows,
        self_jsd_baseline=compute_self_split_half_jsd(rows),
        tokenizer=TokenizerProfile.model_validate(
            {
                "available": True,
                "deltas": data["deltas"],
                "baseline_prompt_tokens": data["baseline_tokens"],
            },
            strict=True,
        ),
        stylometry=StylometryProfile.model_validate(
            {"features": data["features"], "checks": data["checks"]}, strict=True
        ),
        hard_probes=hard,
    )
    _identity(p)
    _quality(p)
    p.stylometry, p.hard_probes = _metrics(p)
    _require(
        len(p.tokenizer.deltas) >= 10 and all(v > 0 for v in p.tokenizer.deltas.values()),
        "tokenizer_coverage",
    )
    # Keep the release read-only and distinct from a user's enrollment of the same ID.
    p.profile_id = "dist_" + p.profile_id
    p.content_sha256 = _compute_profile_sha256(p)
    return p


@lru_cache(maxsize=4)
def _decode(raw: bytes, public_key: bytes) -> Release:
    envelope = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    _require(set(envelope) == {"payload", "signature"}, "envelope")
    data = envelope["payload"]
    sig = envelope["signature"]
    _require(re.fullmatch("[0-9a-f]{128}", sig), "signature")
    Ed25519PublicKey.from_public_bytes(public_key).verify(bytes.fromhex(sig), canonical(data))
    return _parse_payload(data, legacy=hashlib.sha256(raw).hexdigest() == LEGACY_DIGEST)


def validate_for_signing(payload: dict) -> None:
    """Validate the entire new release before accessing a signing key. Return no profiles."""
    _require(len(canonical(payload)) + 256 <= MAX_SIZE, "size")
    _parse_payload(payload, legacy=False)


def _parse_payload(data: dict, *, legacy: bool) -> Release:
    fields = {"format", "version", "pack", "released", "profiles"}
    _require(set(data) in (fields, fields | {"task_panels"}), "metadata")
    _require(
        type(data["format"]) is int and data["format"] == 1 and data["pack"] == PROBE_PACK_VERSION,
        "format",
    )
    _require(type(data["version"]) is int and 1 <= data["version"] < 2**53, "version")
    released = date.fromisoformat(data["released"])
    _require(
        released <= datetime.now(UTC).date() and data["released"] == released.isoformat(), "date"
    )
    _require(isinstance(data["profiles"], list) and 1 <= len(data["profiles"]) <= 100, "size")
    profiles = tuple(_profile(row, released, data["version"]) for row in data["profiles"])
    if not legacy and not all(task_coverage(p)["sufficient"] for p in profiles):
        raise LibraryError("insufficient_tasks")
    _require(len({p.model_id.casefold() for p in profiles}) == len(profiles), "duplicate model")
    _require(len({p.profile_id.casefold() for p in profiles}) == len(profiles), "duplicate ID")
    _require(
        len({canonical(v["rows"]) for v in data["profiles"]}) == len(profiles), "duplicate answers"
    )
    if "task_panels" in data:
        panels = data["task_panels"]
        _require(data["version"] >= 3 and isinstance(panels, dict) and panels, "task_panels")
        _require(panels.keys() <= {p.model_id for p in profiles}, "task_models")
        for p, row in zip(profiles, data["profiles"], strict=True):
            if p.model_id not in panels:
                continue
            panel = panels[p.model_id]
            validate_panel(row, panel)
            peers = [q for q in profiles if q.family == p.family and q is not p]
            _require(
                len(peers) == 1
                and peers[0].model_id in panels
                and peers[0].sampling_settings == p.sampling_settings,
                "task_pair",
            )
            p._task_panel = panel
        for p in profiles:
            if p._task_panel:
                peer = next(q for q in profiles if q is not p and q.family == p.family)
                _require(
                    all(
                        len(usable_ids(p._task_panel, peer._task_panel, k)) >= n
                        for k, (_, n) in GROUPS.items()
                    ),
                    "task_overlap",
                )
    return Release(data["version"], data["released"], profiles)


def decode_release(raw: bytes) -> Release:
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_SIZE:
        raise LibraryError("invalid_size")
    try:
        result = _decode(raw, PUBLIC_KEY)
    except LibraryError:
        raise
    except InvalidSignature:
        raise LibraryError("invalid_signature") from None
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise LibraryError("invalid_format") from None
    return Release(
        result.version, result.released, tuple(p.model_copy(deep=True) for p in result.profiles)
    )
