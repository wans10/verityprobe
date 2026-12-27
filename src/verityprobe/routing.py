"""Directional short-answer drift. No usage, logits or extra network calls required."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from verityprobe.coded import align_rows, vocabulary
from verityprobe.config import infer_family_from_model_name
from verityprobe.models import (
    PROBE_PACK_VERSION,
    EndpointConfig,
    FingerprintProfile,
    SingleTokenDistribution,
)
from verityprobe.probe_quality import consistent_row, usable_row
from verityprobe.probes.single_token import CONSTRAINED_PROBES, PROBE_BY_ID
from verityprobe.stats import (
    compare_single_token_profiles,
    sampling_settings_differ,
    select_references,
)

Answers = dict[str, SingleTokenDistribution]
FamilyCounts = dict[str, dict[str, Counter[str]]]
ROUTING_ALPHA = 0.005
SUPPLEMENT_ALPHA = 0.001
JOINT_ALPHA = ROUTING_ALPHA + SUPPLEMENT_ALPHA
_TIE_TOLERANCE = 1e-10
RETEST_LIMIT = 0.10
FOLLOWUP_REPEATS = 10
FOLLOWUP_LIMIT = 10


class ContrastError(ValueError):
    """Invalid preselected enrollment. Stop before sending any requests."""


def recorded_decoding(settings: dict[str, Any]) -> bool:
    return (
        settings.get("api_mode") in ("mock", "chat_completions", "responses", "messages", "generateContent")
        and type(settings.get("supports_temperature")) is bool
        and "reasoning_effort" in settings
        and settings["reasoning_effort"] in (None, "none", "minimal", "low", "medium", "high", "xhigh")
    )


def select_contrast(
    profile_id: str,
    snapshot: list[FingerprintProfile],
    target: EndpointConfig,
    official: EndpointConfig,
    prompts: set[str],
) -> FingerprintProfile:
    """Validate the single user nomination independently of all live replies."""
    matches = [p for p in snapshot if p.profile_id == profile_id]
    if not isinstance(profile_id, str) or not profile_id.strip() or len(matches) != 1:
        raise ContrastError("请从本地指纹库选择一份有效的替代指纹。")
    p = matches[0]
    simulated = p.provider == "mock" or p.source == "demo"
    if any(
        simulated != (ep.provider == "mock" or ep.base_url.startswith("mock://"))
        for ep in (target, official)
    ):
        raise ContrastError("替代指纹和两端必须同为实测或同为模拟。")
    model = p.model_id.strip().casefold()
    family = infer_family_from_model_name(official.model)
    if (
        not model or family == "unknown" or p.family in ("unknown", family)
        or model in {ep.model.strip().casefold() for ep in (target, official)}
    ):
        raise ContrastError("替代指纹须来自与官方对照不同的已知家族，且不能与两端模型同名。")
    if (
        p.probe_pack_version != PROBE_PACK_VERSION or p.schema_version != "1.0"
        or p.protocol_dna.constant_template_suspect or p.protocol_dna.mixed_backend_suspect
        or not recorded_decoding(p.sampling_settings)
        or simulated != (p.sampling_settings["api_mode"] == "mock")
    ):
        raise ContrastError("替代指纹版本、采样记录或稳定性不符合要求，请重新采集。")
    if any(
        item.model_id.strip().casefold() == model and item.family != p.family
        and item.probe_pack_version == p.probe_pack_version and item.schema_version == p.schema_version
        and simulated == (item.provider == "mock" or item.source == "demo")
        for item in snapshot
    ):
        raise ContrastError("同一替代模型被标记为不同家族，请先核对指纹库。")
    # The same enrollment may also enter the ordinary family and ranking
    # paths. Reject corrupt counts there even if other rows cover enough prompts.
    if not all(consistent_row(k, row) for k, row in p.single_token.items()):
        raise ContrastError("替代指纹包含无效计数，请重新采集。")
    usable = sum(usable_row(k, p.single_token[k]) for k in prompts & p.single_token.keys())
    if usable < max(10, 0.8 * len(prompts)):
        raise ContrastError("替代指纹有效题目不足，请使用覆盖本次题组的标准或深度指纹。")
    return p


def family_counts(
    reference: FingerprintProfile, candidates: list[FingerprintProfile]
) -> FamilyCounts:
    """Only use independent enrollments. Never choose directions by target rank."""
    selected = select_references(
        candidates,
        probe_pack_version=reference.probe_pack_version,
        simulated=reference.source == "demo" or reference.provider == "mock",
    )
    # select_references deduplicates within families. A label claimed by
    # different families cannot provide independent evidence for either one.
    assignments = defaultdict(set)
    for p in selected:
        if p.family != "unknown":
            assignments[p.model_id.strip().casefold()].add(p.family)
    groups: FamilyCounts = {}
    for p in selected:
        if (
            p.family in ("unknown", reference.family)
            or len(assignments[p.model_id.strip().casefold()]) > 1
            or p.model_id.strip().casefold() == reference.model_id.strip().casefold()
            or p.profile_id == reference.profile_id
            or sampling_settings_differ(p.sampling_settings, reference.sampling_settings)
        ):
            continue
        for pid, d in p.single_token.items():
            size = sum(d.counts.values())
            if size >= 3 and size >= 0.6 * max(d.total_trials, size + d.error_count):
                groups.setdefault(p.family, defaultdict(Counter))[pid].update(d.counts)
    return groups


def _usable_history_row(key: str, row: SingleTokenDistribution) -> bool:
    n = sum(row.counts.values())
    return (
        row.probe_id == key
        and n >= 8
        and row.error_count >= 0
        and n + row.error_count <= row.total_trials
        and 5 * n >= 4 * row.total_trials
        and all(k.strip() and c > 0 for k, c in row.counts.items())
    )


def historical_answers(
    reference: FingerprintProfile, snapshot: list[FingerprintProfile]
) -> Answers:
    """Select a prior enrollment without consulting the current relay answers.

    The caller freezes the registry before live sampling. Never use this
    helper for a registry comparison where the enrollment is the reference.
    """
    model_id = reference.model_id.strip()
    settings = reference.sampling_settings
    if (
        not model_id
        or reference.family == "unknown"
        or not {"supports_temperature", "reasoning_effort", "api_mode"} <= settings.keys()
    ):
        return {}
    simulated = reference.provider == "mock" or reference.source == "demo"
    matches = [
        item
        for item in snapshot
        if item is not reference
        and item.model_id.strip().casefold() == model_id.casefold()
        and item.probe_pack_version == reference.probe_pack_version
        and item.schema_version == reference.schema_version
        and simulated == (item.provider == "mock" or item.source == "demo")
    ]
    if any(item.family != reference.family for item in matches):
        return {}
    eligible = []
    for item in matches:
        if (
            item.provider != reference.provider
            or item.model_id.strip() != model_id
            or item.sampling_settings != settings
            or item.protocol_dna.constant_template_suspect
            or item.protocol_dna.mixed_backend_suspect
        ):
            continue
        valid = {}
        for key in reference.single_token.keys() & item.single_token.keys():
            row = item.single_token[key]
            if _usable_history_row(key, row):
                valid[key] = row
        if len(valid) >= max(6, 0.8 * len(reference.single_token)):
            priority = (
                len(valid),
                sum(sum(d.counts.values()) for d in valid.values()),
                item.created_at,
                item.profile_id,
            )
            eligible.append((priority, valid))
    return max(eligible, key=lambda pair: pair[0])[1] if eligible else {}


def _history_weights(prior: SingleTokenDistribution, keys: list[str]) -> np.ndarray:
    """Favor novelty on prompts with repeatable answers in a separate enrollment.

    All coefficients are frozen before permuting either live sample. The
    smoothed fraction of non-singletons and the concentration of the prior
    reduce the influence of intrinsically diverse prompts. These heuristics
    are weights, not estimates of the probability of a model substitution.
    """
    counts = prior.counts
    n = sum(counts.values())
    singletons = sum(c == 1 for c in counts.values())
    repeatability = (n - singletons + 1) / (n + 2)
    concentration = sum((c / n) ** 2 for c in counts.values())
    scale = repeatability * concentration**0.25
    seen = np.array([counts.get(k, 0) for k in keys], dtype=float)
    return scale / (1.0 + 20 * seen)


def _history_novelty(
    target: Answers, reference: Answers, history: Answers, dense: set[str]
) -> dict[str, int]:
    """Count occurrences on the same prompts, including constant live answers.

    Compare each side to the same frozen history. This is descriptive only
    and must not affect the test, its weights or the decision to retest.
    """
    prompts = dense & history.keys()
    result = {"num_probes": len(prompts)}
    for name, side in (("target", target), ("ref", reference)):
        total = unseen = 0
        for pid in prompts:
            seen = history[pid].counts
            for token, count in side[pid].counts.items():
                total += count
                if token not in seen:
                    unseen += count
        result[f"{name}_unseen"] = unseen
        result[f"{name}_total"] = total
    return result


def _direction_maxima(scores: np.ndarray) -> np.ndarray | None:
    """Use every labeling, including the observed one, for standardization."""
    std = scores.std(axis=0)
    if not np.any(std > 1e-10):
        return None
    z = np.divide(scores - scores.mean(axis=0), std, out=np.zeros_like(scores), where=std > 1e-10)
    return z.max(axis=1)


def _upper_tail(peaks: np.ndarray) -> float:
    return float(np.mean(peaks >= peaks[0] - _TIE_TOLERANCE))


def _joint_screen(primary: np.ndarray, extra: np.ndarray) -> dict[str, Any]:
    """Rank the two contrasts on the SAME labeled permutations.

    Give priority to every labeling that already crosses either cutoff.
    Among the rest favor large supplemental scores. The product is only
    an ordering statistic. Its tail is measured on all labelings including
    the observation, without assuming independence of the two contrasts.
    """
    if (
        primary.ndim != 1 or extra.shape != primary.shape or not len(primary)
        or not np.isfinite(primary).all() or not np.isfinite(extra).all()
    ):
        raise ValueError("Expected finite paired direction scores")

    def ranks(values: np.ndarray) -> np.ndarray:
        # Inclusive descending ranks, with the same tie rule as _upper_tail.
        return np.searchsorted(np.sort(-values), -(values - _TIE_TOLERANCE), side="right")

    a, b = ranks(primary), ranks(extra)
    n = len(a)
    priority = (a / n <= ROUTING_ALPHA) | (b / n <= SUPPLEMENT_ALPHA)
    # Floating point avoids int64 overflow on very large permutation sets.
    order = a * np.square(b.astype(float))
    extreme = (priority == priority[0]) & (order <= order[0])
    if not priority[0]:
        extreme |= priority
    p = float(np.mean(extreme))
    return {
        "method": "paired_ranks",
        "permutation_p": p,
        "threshold": JOINT_ALPHA,
        "priority_count": int(priority.sum()),
        "suspect": p <= JOINT_ALPHA,
    }


def routing_test(
    target: Answers,
    reference: Answers,
    groups: FamilyCounts | None = None,
    *,
    n_permutations: int = 999,
    seed: int = 216,
    exploratory: bool = False,
    registry: bool = False,
    pilot_reference: Answers | None = None,
    supplemental: bool = False,
    history: Answers | None = None,
    contrast: Answers | None = None,
) -> dict[str, Any]:
    """One-sided conditional randomization test, after the common quality gate.

    Under exchangeability the pooled counts and independent family profiles are
    fixed. The base direction measures excess surprisal on the relay side. Each
    library direction adds a regularized likelihood contrast for that family.
    For a fresh confirmation only, the previous reference batch downweights
    answers that were already common on the direct endpoint. Its counts must
    be independent of this batch and stay fixed under the new permutations.
    On the first pass only, optionally run one additional contrast using
    the same shuffles. Its weights depend on an independent enrollment
    or the pooled frequencies, never on which side supplied a pooled answer.
    Studentize *including* the observed labeling and compare the maximum across
    directions on every shuffle. Ties are conservative even for point masses.
    When both comparisons exist, use their paired ranks to calibrate a
    joint warning within their combined first-pass cutoff.
    A preselected alternative adds ordinary and rarity-weighted directions
    to that same maximum on every draw, with no extra rejection threshold.
    """
    if contrast is not None:
        if not supplemental or exploratory or n_permutations < 999 or pilot_reference is not None:
            raise ValueError("Contrast requires a first-pass joint screen")
        live = {id(d.counts) for data in (target, reference) for d in data.values()}
        if any(id(getattr(d, "counts", None)) in live for d in contrast.values()):
            raise ValueError("Contrast and live answers must come from separate batches")
    if history and not supplemental:
        raise ValueError("History requires the supplemental comparison")
    if pilot_reference is not None and supplemental:
        raise ValueError("The supplemental contrast is for the first batch only")
    if history:
        # Direct callers can bypass historical_answers. Reject shared data
        # before filtering malformed rows or counting informative prompts.
        live_counts = {id(d.counts) for side in (target, reference) for d in side.values()}
        if any(id(d.counts) in live_counts for d in history.values()):
            raise ValueError("Historical and current counts must come from separate batches")
        history = {k: d for k, d in history.items() if k in reference and _usable_history_row(k, d)}
        if len(history) < max(6, 0.8 * len(reference)):
            history = None
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    reference = align_rows(reference, target)
    target = align_rows(target, reference)
    shared = [
        pid
        for pid in sorted(target.keys() & reference.keys())
        if min(sum(side[pid].counts.values()) for side in (target, reference)) >= 3
    ]
    groups = groups or {}
    families = sorted(
        fam
        for fam, probes in groups.items()
        if sum(bool(probes.get(k)) for k in shared) >= max(6, len(shared) * 0.6)
    )
    scores = np.zeros((n_permutations + 1, 1 + len(families)))
    rng = np.random.default_rng(seed)
    weighted = 0
    # Choose a single additional test before inspecting the observed direction.
    # It reuses the main permutations and leaves the pilot p-value unchanged.
    extra = None
    dense: set[str] = set()
    if supplemental and n_permutations >= 999:
        dense = {
            k
            for k in shared
            if min(sum(side[k].counts.values()) for side in (target, reference)) >= 8
        }
        if len(dense) >= 10:
            extra = np.zeros_like(scores) if history else np.zeros((n_permutations + 1, 1))
    contrast_scores = None
    informative = 0
    if contrast is not None:
        contrast = {
            k: contrast[k] for k in sorted(dense & contrast.keys())
            if usable_row(k, contrast[k])
        }
        if len(contrast) >= max(10, 0.8 * len(reference)):
            contrast_scores = np.zeros((n_permutations + 1, 2))
    used = 0
    for pid in shared:
        t, r = target[pid].counts, reference[pid].counts
        tokens = (k for k in t.keys() | r.keys() if t.get(k, 0) + r.get(k, 0) > 0)
        # Live pilot/retest ordering predates distributed data. Preserve its budget decisions.
        keys = vocabulary(pid, tokens) if registry else sorted(tokens)
        if len(keys) < 2:
            continue
        observed = np.array([t.get(k, 0) for k in keys])
        pool = observed + np.array([r.get(k, 0) for k in keys])
        n_target = sum(t.values())
        freq = pool / pool.sum()
        weights = np.repeat(-np.log(freq)[:, None], scores.shape[1], axis=1)
        for j, family in enumerate(families, start=1):
            counts = groups[family].get(pid)
            if counts and sum(counts.values()) > 0:
                alt = np.array([counts.get(k, 0) for k in keys]) / sum(counts.values())
                weights[:, j] += 2 * np.log1p(alt / freq)
        if pilot_reference is not None and pid in pilot_reference:
            prior = pilot_reference[pid]
            if prior is reference[pid] or prior is target[pid]:
                raise ValueError("The pilot and confirmation must be separate batches")
            n_prior = sum(prior.counts.values())
            if n_prior >= 3 and n_prior >= 0.6 * max(
                prior.total_trials, n_prior + prior.error_count
            ):
                old_counts = np.array([prior.counts.get(k, 0) for k in keys])
                if np.any(old_counts > 0):
                    weights /= 1.0 + old_counts[:, None]
                    weighted += 1
        draws = rng.multivariate_hypergeometric(pool, n_target, size=n_permutations)
        centered = np.vstack((observed, draws)) - n_target * freq
        scores += centered @ weights
        if contrast_scores is not None and pid in contrast:
            counts = contrast[pid].counts
            q = np.array([counts.get(k, 0) for k in keys], dtype=float) / sum(counts.values())
            # Freeze the weights using only independent data and pooled counts.
            # In particular never select tokens by their observed side.
            lift = np.log1p(q / freq)
            marker = lift / freq
            if np.ptp(marker) > 1e-10:
                contrast_scores[:, 0] += centered @ marker
                contrast_scores[:, 1] += centered @ (-np.log(freq) + 2 * lift)
                informative += 1
        if extra is not None and pid in dense:
            if history:
                prior = history.get(pid)
                if prior is None:
                    continue
                factors = _history_weights(prior, keys)
                extra += centered @ (weights * factors[:, None])
            else:
                # Emphasize singletons, downweight high-diversity questions.
                rare = np.linalg.norm(freq) / np.square(freq)
                extra[:, 0] += centered @ rare
            used += 1

    primary = _direction_maxima(scores)
    # A nomination cannot activate an otherwise unavailable routing test
    # (which would also change the JSD cutoffs). Keep the original fallback.
    metadata = {}
    if contrast is not None:
        info = {
            "available": False,
            "shared_probes": len(contrast),
            "informative_probes": informative,
        }
        metadata["contrast"] = info
        if primary is None:
            info["reason"] = "insufficient_variation"
        elif contrast_scores is None:
            info["reason"] = "insufficient_coverage"
        elif informative < 3 or (direction := _direction_maxima(contrast_scores)) is None:
            info["reason"] = "insufficient_markers"
        else:
            primary = np.maximum(primary, direction)
            info["available"] = True
    if len(shared) < 6 or primary is None:
        return {"available": False, "reason": "insufficient_variation", **metadata}
    p = _upper_tail(primary)
    result = {
        "available": True,
        "permutation_p": p,
        "n_permutations": n_permutations,
        "seed": seed,
        "families_compared": len(families),
        "num_probes": len(shared),
        "threshold": ROUTING_ALPHA,
        "suspect": p <= ROUTING_ALPHA,
    }
    result.update(metadata)
    if pilot_reference is not None:
        result["pilot_weighted_probes"] = weighted
    if extra is not None and used >= 6:
        secondary = _direction_maxima(extra)
        if secondary is not None:
            extra_p = _upper_tail(secondary)
            result["supplement"] = {
                "joint": _joint_screen(primary, secondary),
                "method": "history" if history else "rare",
                "num_probes": used,
                "permutation_p": extra_p,
                "threshold": SUPPLEMENT_ALPHA,
                "suspect": extra_p <= SUPPLEMENT_ALPHA,
            }
            if history:
                result["supplement"].update(
                    weighting="repeatability",
                    novelty=_history_novelty(target, reference, history, dense),
                )
    if exploratory:
        proposal = _explore_direction(scores, families, p)
        result["family_direction"] = None
        if proposal:
            check = _check_family_markers(target, reference, groups, shared, families, proposal)
            result["family_evidence"] = check
            if check["accepted"]:
                result["family_direction"] = proposal
    return result


def registry_precision(
    target: FingerprintProfile,
    reference: FingerprintProfile,
    candidates: list[FingerprintProfile],
    short: dict[str, Any],
) -> dict[str, Any] | None:
    """Recheck a first-pass registry routing alert on the same observed answers.

    This is a sensitivity diagnostic after selection, never another chance to
    reject or accept a claim. Bound work to complete standard-size panels.
    """
    route = short.get("routing", {})
    extra = route.get("supplement", {})
    joint = extra.get("joint", {})
    if (
        not short.get("sufficient_data")
        or short.get("within_scan", {}).get("suspect")
        or not route.get("available")
        or route.get("n_permutations") != 999
        or route.get("seed") != 216
        or extra.get("method") != "rare"
        or not any(item.get("suspect") is True for item in (route, extra, joint))
        or not all(
            type(item.get("suspect")) is bool
            and type(item.get("permutation_p")) in (float, int)
            and 0 < item["permutation_p"] <= 1
            for item in (route, extra, joint)
        )
        or joint.get("threshold") != JOINT_ALPHA
        or "contrast" in route
        or sampling_settings_differ(target.sampling_settings, reference.sampling_settings)
        or target.single_token.keys() != reference.single_token.keys()
        or len(target.single_token) != 18
        or any(
            p.depth != "standard"
            or p.protocol_dna.constant_template_suspect
            or p.protocol_dna.mixed_backend_suspect
            or any(
                d.total_trials != 10 or d.error_count or sum(d.counts.values()) != 10
                or not usable_row(k, d)
                for k, d in p.single_token.items()
            )
            for p in (target, reference)
        )
    ):
        return None
    rerun = routing_test(
        target.single_token, reference.single_token, family_counts(reference, candidates),
        n_permutations=49_999, seed=216, registry=True, supplemental=True,
    )
    second = rerun.get("supplement", {})
    combined = second.get("joint")
    if not rerun.get("available") or not combined:
        return None
    return {
        "same_samples": True,
        "initial_permutations": route["n_permutations"],
        "initial_direction_p": route["permutation_p"],
        "initial_supplement_p": extra["permutation_p"],
        "initial_joint_p": joint["permutation_p"],
        "n_permutations": rerun["n_permutations"],
        "seed": rerun["seed"],
        "direction_p": rerun["permutation_p"],
        "supplement_p": second["permutation_p"],
        "joint_p": combined["permutation_p"],
        "threshold": combined["threshold"],
        "alert_repeated": bool(rerun["suspect"] or second["suspect"] or combined["suspect"]),
    }


def precision_note(check: dict[str, Any]) -> tuple[str, str]:
    """Explain numerical uncertainty without implying an independent sample."""
    repeated = check["alert_repeated"]
    before, after = check["initial_joint_p"], check["joint_p"]
    start, end = check["initial_permutations"], check["n_permutations"]
    return (
        f" 同一批短答从 {start:,} 次置换增至 {end:,} 次后，"
        + ("仍触发告警" if repeated else "未再次触发告警，结果对置换次数敏感")
        + f"（联合 p 从 {before:.4g} 变为 {after:.4g}）。保留原提示，建议另采一批复测。",
        f" On the same answers, increasing permutations from {start:,} to {end:,} "
        + ("reproduced the alert" if repeated else "did not reproduce the alert")
        + f" (joint p changed from {before:.4g} to {after:.4g}). "
        "The original warning remains. Retest with independent samples.",
    )


def pooled_history_check(
    target: Answers,
    reference: Answers,
    history: Answers,
    live: dict[str, Any],
) -> dict[str, Any]:
    """Optional extra warning for a borderline history-weighted live contrast.

    Pool only in this separate check, never in the primary comparison,
    identification, or a fresh retest. Calibration of the pooled statistic
    requires an independent, stationary prior. The drift veto cannot prove it.
    """
    if not history:
        return {"available": False, "reason": "no_history"}
    supplement = live.get("supplement", {})
    p = supplement.get("permutation_p")
    if (
        not live.get("available")
        or supplement.get("method") != "history"
        or p is None
        or not 0 < p <= 1
    ):
        return {"available": False, "reason": "insufficient_data"}
    result = {"available": False, "live_p": p, "live_limit": 0.025}
    if live.get("suspect") or not SUPPLEMENT_ALPHA < p <= result["live_limit"]:
        return {**result, "reason": "outside_band"}

    # Exclude partial rows before comparing the two control batches. Use
    # exactly the same prompts for the drift veto and the pooled test.
    keys = sorted(
        key
        for key in target.keys() & reference.keys() & history.keys()
        if all(_usable_history_row(key, side[key]) for side in (target, reference, history))
        and history[key].total_trials <= 2 * reference[key].total_trials
    )
    if len(keys) < max(10, 0.8 * len(reference), 0.8 * len(target)):
        return {**result, "reason": "insufficient_data"}
    batches = (target, reference, history)
    if len({id(side[key].counts) for side in batches for key in keys}) != 3 * len(keys):
        raise ValueError("Pooled screening requires three separate batches")
    direct = {key: reference[key] for key in keys}
    prior = {key: history[key] for key in keys}
    drift = compare_single_token_profiles(direct, prior)
    drift_p = drift["permutation_p"]
    if not drift["sufficient_data"] or drift_p is None or not 0 < drift_p <= 1:
        return {**result, "reason": "insufficient_data"}
    result.update(drift_p=drift_p, drift_limit=0.05, shared_prompts=len(keys))
    if drift_p < result["drift_limit"]:
        return {**result, "reason": "history_drift"}

    # A cached or overconcentrated prior can make both live endpoints
    # appear unusually diverse. Check this direction on the controls alone.
    control = routing_test(direct, prior, supplemental=True, registry=True)
    control_p = control.get("supplement", {}).get("permutation_p")
    result["control_rare_p"] = control_p
    if control_p is not None and not result["drift_limit"] <= control_p <= 1:
        return {**result, "reason": "control_rarity"}

    pooled = {}
    for key in keys:
        a, b = direct[key], prior[key]
        pooled[key] = SingleTokenDistribution(
            probe_id=key,
            counts=dict(Counter(a.counts) + Counter(b.counts)),
            total_trials=a.total_trials + b.total_trials,
            error_count=a.error_count + b.error_count,
        )

    # Only the preselected rare-answer statistic is eligible. No search
    # across alternate families or across p-values in the pooled sample.
    seed = 217
    trial = routing_test(
        {key: target[key] for key in keys},
        pooled,
        supplemental=True,
        seed=seed,
        n_permutations=4999,
        registry=True,
    )
    if "supplement" not in trial:
        return {**result, "reason": "insufficient_variation"}
    rare = trial["supplement"]
    limit = 0.0002
    return {
        **result,
        "available": True,
        "method": "rare",
        "num_probes": rare["num_probes"],
        "permutation_p": rare["permutation_p"],
        "threshold": limit,
        "suspect": rare["permutation_p"] <= limit,
        "seed": seed,
        "n_permutations": trial["n_permutations"],
        "target_answers": sum(sum(target[k].counts.values()) for k in keys),
        "direct_answers": sum(sum(d.counts.values()) for d in direct.values()),
        "history_answers": sum(sum(d.counts.values()) for d in prior.values()),
    }


def _explore_direction(scores: np.ndarray, families: list[str], p: float) -> str | None:
    """Offline benchmark only. Missing families can produce false attributions."""
    direction = None
    if p <= ROUTING_ALPHA and len(families) >= 2:
        # Remove the common rarity term. A rising tail alone says nothing
        # about which (if any) of the enrolled families is a plausible match.
        contrasts = scores[:, 1:] - scores[:, :1]
        scales = contrasts.std(axis=0)
        if np.count_nonzero(scales > 1e-10) >= 2:
            normalized = np.divide(
                contrasts - contrasts.mean(axis=0),
                scales,
                out=np.zeros_like(contrasts),
                where=scales > 1e-10,
            )
            peaks = normalized.max(axis=1)
            winner = int(np.argmax(normalized[0]))
            margin = peaks[0] - np.partition(normalized[0], -2)[-2]
            if margin >= 1 and np.mean(peaks >= peaks[0] - 1e-10) <= ROUTING_ALPHA:
                direction = families[winner]
    return direction


def _check_family_markers(
    target: Answers,
    reference: Answers,
    groups: FamilyCounts,
    shared: list[str],
    families: list[str],
    proposal: str,
) -> dict[str, Any]:
    """Require broad support against the strongest rival for each answer.

    An offline rejection heuristic, not a calibrated identity probability.
    Negative evidence and questions with no markers still count toward the
    contrast. A single outlying answer must never decide the family.
    """
    shifts = []
    supporting = 0
    for pid in shared:
        rows = {fam: groups[fam].get(pid, Counter()) for fam in families}
        sizes = {fam: sum(row.values()) for fam, row in rows.items()}
        if min(sizes.values()) < 10:
            continue
        left, right = target[pid].counts, reference[pid].counts
        nl, nr = sum(left.values()), sum(right.values())
        shift = marker_gain = 0.0
        for token in sorted(left.keys() | right.keys()):
            count = rows[proposal].get(token, 0)
            q = count / sizes[proposal]
            other = max(rows[f].get(token, 0) / sizes[f] for f in families if f != proposal)
            diff = left.get(token, 0) / nl - right.get(token, 0) / nr
            shift += diff * math.log((q + 0.01) / (other + 0.01))
            if count >= 3 and q >= 0.05 and q > 1.5 * other:
                marker_gain += diff
        shifts.append(shift)
        supporting += int(shift > 1e-10 and marker_gain > 1e-10)

    # Cauchy-Schwarz bounds this ratio by sqrt(number of positive shifts).
    # A ratio of two requires support beyond three dominant prompts.
    magnitude = math.hypot(*shifts)
    spread = math.fsum(shifts) / magnitude if magnitude > 1e-10 else 0.0
    return {
        "supporting_probes": supporting,
        "comparable_probes": len(shifts),
        "spread": round(spread, 4),
        "accepted": supporting >= 3 and len(shifts) >= 6 and spread >= 2.0,
    }


def confirmation_threshold(pilot_p: float | None) -> float | None:
    """Fixed two-stage rule. The first sample sets the fresh batch cutoff.

    Under a super-uniform pilot p and conditionally valid fresh p, the
    directional false alert probability (including first-stage rejections)
    is at most .005 + .015 * .04 + .08 * .01 = .0064. This is not a bound
    on the whole report. With the supplement the joint first-pass cutoff
    is .006, so the corresponding two-stage bound is .0074. This still
    excludes JSD, the history pool, time checks and all other layers.
    """
    if pilot_p is None or not ROUTING_ALPHA < pilot_p <= RETEST_LIMIT:
        return None
    return 0.04 if pilot_p <= 0.02 else 0.01


def confirm_routing(
    target: Answers,
    reference: Answers,
    groups: FamilyCounts | None,
    *,
    pilot_reference: Answers,
    pilot_p: float,
) -> dict[str, Any]:
    """Confirm one borderline pilot using fresh answers only."""
    cutoff = confirmation_threshold(pilot_p)
    if cutoff is None:
        raise ValueError("Only a borderline pilot is eligible for confirmation")
    result = routing_test(target, reference, groups, pilot_reference=pilot_reference)
    if result["available"]:
        result.update(threshold=cutoff, suspect=result["permutation_p"] <= cutoff)
    return result


def followup_probes(short: dict[str, Any]) -> list[str]:
    """Choose up to ten prompts for a separate, bounded live replication."""
    if not short.get("sufficient_data"):
        return []
    p = short.get("routing", {}).get("permutation_p")
    if confirmation_threshold(p) is None:
        return []
    # The first sample is for selection only. Include a shared format control.
    ranked = [
        row["probe_id"]
        for row in short["per_probe"]
        if row["probe_id"] in PROBE_BY_ID and min(row["target_trials"], row["ref_trials"]) >= 3
    ]
    control = next((k for k in ranked if k in CONSTRAINED_PROBES), None)
    if not control or len(ranked) < 6:
        return []
    return [control, *(k for k in ranked if k != control)][:FOLLOWUP_LIMIT]


def within_scan_drift(rounds: dict[str, list[str]], *, spaced: bool = False) -> dict[str, Any]:
    """Compare early and late short answers, without persisting raw responses."""
    if not rounds or min(map(len, rounds.values())) < 10:
        return {"available": False}

    def window(first: bool) -> Answers:
        side = {}
        for k, answers in rounds.items():
            n = len(answers) // 2
            # Keep all 7 + 8 rounds of a spaced focused scan. Unspaced
            # scans retain their legacy equal-length comparison.
            tail = n if spaced else len(answers) - n
            values = answers[:n] if first else answers[tail:]
            counts = Counter(filter(None, values))
            side[k] = SingleTokenDistribution(
                probe_id=k,
                counts=dict(counts),
                total_trials=len(values),
                error_count=len(values) - sum(counts.values()),
            )
        return side

    result = compare_single_token_profiles(window(True), window(False))
    if not result["sufficient_data"]:
        return {"available": False}
    p = result["permutation_p"]
    return {
        "available": True,
        "permutation_p": p,
        "paired_answers": result["paired_answers"],
        "excess_jsd": result["excess_jsd"],
        "suspect": p <= 0.001 and result["excess_jsd"] >= 0.06,
    }
