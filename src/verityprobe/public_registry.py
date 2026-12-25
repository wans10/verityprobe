"""Public submission format and offline audit. Passing checks cannot prove provenance."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from verityprobe.config import (
    PROVIDER_PRESETS,
    find_secret_value,
    infer_family_from_model_name,
    redact_secret_values,
)
from verityprobe.models import (
    FingerprintProfile,
    HardProbeProfile,
    HardProbeResult,
    ProtocolDNA,
    StylometryProfile,
)
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES, extract_stylometry_features
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.profile_health import profile_health
from verityprobe.registry import _compute_profile_sha256, enrollment_id
from verityprobe.routing import recorded_decoding
from verityprobe.stats import compute_self_split_half_jsd
from verityprobe.task_coverage import MIN_BEHAVIOR, MIN_HARD, task_coverage

MAX_BYTES = 512 * 1024
FAMILIES = {p["family"]: p["provider"] for p in PROVIDER_PRESETS.values()}
FEATURES = frozenset(extract_stylometry_features({"example": "x"}))
BEHAVIOR = {p.probe_id for p in BEHAVIORAL_PROBES}


class SubmissionError(ValueError):
    """Fixed diagnostics only. File names, values and exception text may be private."""


def _require(condition, code: str) -> None:
    if not condition:
        raise SubmissionError(code)


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        _require(key not in obj, "duplicate_json_key")
        obj[key] = value
    return obj


def _identity(p: FingerprintProfile) -> None:
    _require(p.source != "demo" and p.provider != "mock", "simulation")
    _require(p.family in FAMILIES and p.provider == FAMILIES[p.family], "provider_family")
    _require(p.depth in ("standard", "deep"), "depth")
    _require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,159}", p.model_id)
        and not p.model_id.lower().startswith(("sim-", "mock-", "example-", "ep-", "sk-"))
        and "://" not in p.model_id
        and redact_secret_values(p.model_id) == p.model_id,
        "model_id",
    )
    _require(infer_family_from_model_name(p.model_id) in ("unknown", p.family), "model_family")
    _require(p.profile_id == enrollment_id(p.family, p.model_id, p.depth), "profile_id")
    settings = p.sampling_settings
    modes = {"anthropic": ("messages",), "gemini": ("generateContent",)}
    _require(
        recorded_decoding(settings)
        and settings["api_mode"] in modes.get(p.provider, ("chat_completions", "responses")),
        "sampling_settings",
    )
    _require(
        settings.get("token_param")
        in (None, "max_tokens", "max_completion_tokens", "max_output_tokens", "maxOutputTokens"),
        "sampling_settings",
    )
    limit = settings.get("min_tokens_single", 16)
    _require(type(limit) is int and 1 <= limit <= 1_000_000, "sampling_settings")
    if p.provider == "gemini":
        _require(settings.get("token_param") in (None, "maxOutputTokens"), "sampling_settings")
    elif p.provider == "anthropic":
        _require(settings.get("token_param") in (None, "max_tokens"), "sampling_settings")
    else:
        _require(settings.get("token_param") != "maxOutputTokens", "sampling_settings")
    _require(not p.protocol_dna.same_prompt_token_oscillations, "unstable_counts")


def _quality(p: FingerprintProfile) -> None:
    prompts, n = get_probes_for_depth(p.depth)
    _require(p.single_token.keys() == {q.probe_id for q in prompts}, "prompt_set")
    for key, d in p.single_token.items():
        _require(
            d.probe_id == key
            and d.total_trials == n
            and 0 <= d.error_count <= n
            and sum(d.counts.values()) + d.error_count == n
            and all(0 < c <= n for c in d.counts.values()),
            "trial_counts",
        )
        _require(len(d.prompt_token_variants) <= 1, "unstable_counts")
    info = profile_health(p)
    _require(info["usable"], "quality_" + info["reason"])
    _require(info["age_days"] is not None, "timestamp")
    _require(
        set(p.self_jsd_baseline) == {"mean", "std", "p95"}
        and all(math.isfinite(v) and 0 <= v <= 1 for v in p.self_jsd_baseline.values()),
        "baseline",
    )


def _metrics(p: FingerprintProfile) -> tuple[StylometryProfile, HardProbeProfile]:
    tok = p.tokenizer
    _require(
        tok.deltas.keys() <= TOKENIZER_PAYLOADS.keys()
        and all(abs(n) <= 1_000_000 for n in tok.deltas.values())
        and (tok.baseline_prompt_tokens is None or 0 < tok.baseline_prompt_tokens <= 1_000_000)
        and tok.available
        == (
            tok.baseline_prompt_tokens is not None
            and len(tok.deltas) >= 6
            and len(set(tok.deltas.values())) > 1
        ),
        "tokenizer",
    )
    style = p.stylometry
    _require(
        style.checks.keys() <= BEHAVIOR
        and style.features.keys() <= FEATURES
        and all(math.isfinite(v) and 0 <= v <= 1.5 for v in style.features.values()),
        "style",
    )
    clean_style = StylometryProfile(checks=style.checks, features=style.features)
    tasks = {q.probe_id: q for q in get_hard_probes_for_depth(p.depth)}
    hard = p.hard_probes
    _require(
        hard.results.keys() <= tasks.keys()
        and hard.excluded.keys() <= tasks.keys()
        and not hard.results.keys() & hard.excluded.keys()
        and hard.scoring_version in (1, 2)
        and hard.available == bool(hard.results),
        "hard_tasks",
    )
    clean = HardProbeProfile(
        available=hard.available, scoring_version=hard.scoring_version, excluded=hard.excluded
    )
    for key, r in hard.results.items():
        _require(
            key == r.probe_id
            and 0 <= r.score <= 1
            and r.passed == (r.score >= 0.999)
            and (r.prompt_tokens is None or 0 <= r.prompt_tokens <= 10_000_000),
            "hard_score",
        )
        q = tasks[key]
        clean.results[key] = HardProbeResult(
            probe_id=key,
            label_zh=q.label_zh,
            label_en=q.label_en,
            score=r.score,
            passed=r.passed,
            prompt_tokens=r.prompt_tokens,
        )
        if q.is_long_context:
            clean.long_context_prompt_tokens = r.prompt_tokens
    clean.avg_score = round(
        sum(r.score for r in clean.results.values()) / max(1, len(clean.results)), 4
    )
    return clean_style, clean


def prepare_public(p: FingerprintProfile) -> FingerprintProfile:
    """Project verified local data onto allowed fields. Leave the original untouched."""
    _require(p.content_sha256 and p.content_sha256 == _compute_profile_sha256(p), "checksum")
    _identity(p)
    _quality(p)
    style, hard = _metrics(p)
    # Sort before recomputing the split baseline. JSON key order is insignificant.
    rows = {
        k: d.model_copy(
            update={"counts": dict(sorted(d.counts.items())), "prompt_token_variants": []}
        )
        for k, d in sorted(p.single_token.items())
    }
    safe = FingerprintProfile(
        profile_id=p.profile_id,
        model_id=p.model_id,
        display_name=p.model_id,
        family=p.family,
        provider=p.provider,
        depth=p.depth,
        source="user",
        created_at=datetime.fromisoformat(p.created_at).astimezone(UTC).isoformat(),
        single_token=rows,
        self_jsd_baseline=compute_self_split_half_jsd(rows),
        tokenizer=p.tokenizer,
        stylometry=style,
        hard_probes=hard,
        protocol_dna=ProtocolDNA(
            model_echo_mismatch=p.protocol_dna.model_echo_mismatch,
            official_model_exists=p.protocol_dna.official_model_exists,
        ),
        sampling_settings={
            k: v
            for k, v in p.sampling_settings.items()
            if k
            in {
                "api_mode",
                "supports_temperature",
                "reasoning_effort",
                "token_param",
                "min_tokens_single",
            }
        },
    )
    _require(not find_secret_value(safe.model_dump_json()), "sensitive_value")
    safe.content_sha256 = _compute_profile_sha256(safe)
    return safe


def public_bytes(profile: FingerprintProfile) -> bytes:
    return (
        json.dumps(profile.model_dump(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


@lru_cache(maxsize=64)
def _decode(raw: bytes) -> FingerprintProfile:
    # Bounded cache, keyed by exact content. Never hand the cached object to a caller.
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    _require(isinstance(obj, dict), "schema")
    canonical = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    _require(not find_secret_value(canonical), "sensitive_value")
    p = FingerprintProfile.model_validate(obj, strict=True)
    _require(obj == p.model_dump(), "schema")
    safe = prepare_public(p)
    _require(safe.model_dump() == obj, "not_public_format")
    return safe


def _read(path: Path) -> FingerprintProfile:
    _require(path.is_file() and not path.is_symlink(), "file_type")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    _require(len(raw) <= MAX_BYTES, "size")
    try:
        return _decode(raw).model_copy(deep=True)
    except SubmissionError:
        raise
    except (ValueError, ArithmeticError, TypeError, RecursionError):
        raise SubmissionError("invalid_json_or_schema") from None


def audit_public(root: Path) -> tuple[dict, list[FingerprintProfile]]:
    """Check every submitted file, then remove all members of conflicting groups."""
    _require(not root.is_symlink() and root.is_dir(), "missing_registry")
    paths = []
    for child in sorted(root.iterdir()):
        if child.is_symlink():
            paths.append(child)
        elif (
            child.name == ".gitkeep"
            and child.is_file()
            and child.stat().st_size <= 2
            and not child.read_bytes().strip()
        ):
            continue
        elif child.is_dir() and child.name in FAMILIES:
            paths.extend(sorted(child.iterdir()))
        else:
            paths.append(child)
    errors = defaultdict(set)
    groups = defaultdict(list)
    valid = {}
    for i, path in enumerate(paths, 1):
        try:
            _require(path.suffix == ".json" and path.parent.parent == root, "unexpected_file")
            p = _read(path)
            tasks = task_coverage(p)
            _require(
                tasks["behavior_completed"] >= MIN_BEHAVIOR
                and tasks["hard_completed"] >= MIN_HARD and p.stylometry.features,
                "insufficient_tasks",
            )
            _require(
                path.parent.name == p.family and path.name == p.profile_id + ".json",
                "path_mismatch",
            )
            groups["profile_collision", p.profile_id.casefold()].append(i)
            groups["family_conflict", p.model_id.casefold()].append(i)
            answers = json.dumps({k: d.counts for k, d in p.single_token.items()}, sort_keys=True)
            groups["reused_answers", answers].append(i)
            valid[i] = p
        except SubmissionError as exc:
            errors[i].add(str(exc))
        except OSError:
            errors[i].add("read_error")
    for (code, _), indices in groups.items():
        if len(indices) < 2:
            continue
        if code == "family_conflict" and len({valid[i].family for i in indices}) == 1:
            continue
        for i in indices:
            errors[i].add(code)
    accepted = []
    warnings = []
    for i, p in valid.items():
        if i in errors:
            continue
        if profile_health(p)["review_due"]:
            warnings.append({"file": i, "code": "review_age"})
        if p.protocol_dna.model_echo_mismatch or p.protocol_dna.official_model_exists is False:
            warnings.append({"file": i, "code": "review_alias"})
        p.source = "official"
        p.content_sha256 = _compute_profile_sha256(p)
        accepted.append(p)
    return {
        "files": len(paths),
        "accepted": len(accepted),
        "rejected": len(errors),
        "errors": [{"file": i, "codes": sorted(errors[i])} for i in sorted(errors)],
        "warnings": warnings,
        "provenance_verified": False,
    }, accepted
