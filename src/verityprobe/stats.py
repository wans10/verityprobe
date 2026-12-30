"""Statistical divergence, calibration, verdict fusion, and model identification."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from verityprobe.coded import CodedRow, align, align_rows, coded, valid_output_controls, vocabulary
from verityprobe.config import FAMILY_LABELS
from verityprobe.models import (
    PROBE_PACK_VERSION,
    FingerprintProfile,
    HardProbeProfile,
    IdentificationDecision,
    IdentificationMatch,
    LayerScore,
    ProtocolDNA,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
    Verdict,
    followup_failure,
)
from verityprobe.probe_quality import CONTEXT_SIZE, ProbeQuality, measure_probes, usable_row
from verityprobe.probes.behavior_checks import behavior_rows
from verityprobe.probes.single_token import (
    CONSTRAINED_PROBES,
    PROBE_BY_ID,
    normalize_single_token_answer,
)
from verityprobe.probes.tokenizer import TOKENIZER_LABELS
from verityprobe.task_coverage import MIN_BEHAVIOR, MIN_HARD, completed_behavior, task_coverage


def _to_probs(counts: dict[str, int], vocab: list[str], alpha: float) -> np.ndarray:
    arr = np.array([float(counts.get(tok, 0)) + alpha for tok in vocab], dtype=np.float64)
    total = arr.sum()
    if total <= 0.0:
        return np.full(len(vocab), 1.0 / max(len(vocab), 1), dtype=np.float64)
    return arr / total


def jensen_shannon_divergence(
    counts_p: dict[str, int],
    counts_q: dict[str, int],
    alpha: float = 0.01,
) -> float:
    """Compute smoothed Base-2 Jensen-Shannon Divergence in [0.0, 1.0]."""
    vocab = sorted(set(counts_p) | set(counts_q))
    if not vocab:
        return 0.0
    p = _to_probs(counts_p, vocab, alpha)
    q = _to_probs(counts_q, vocab, alpha)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    jsd = 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
    return float(max(0.0, min(1.0, jsd)))


def compute_null_jsd_distribution(
    ref_counts: dict[str, dict[str, int]],
    target_trials_per_probe: dict[str, int],
    n_simulations: int = 200,
    seed: int = 42,
    alpha: float = 0.01,
    ref_trials_per_probe: dict[str, int] | None = None,
) -> tuple[float, float, float]:
    """Two-sample Monte Carlo null distribution of mean JSD under the same model.

    When ``ref_trials_per_probe`` is provided, both reference and target counts are
    independently re-sampled from the smoothed empirical distribution so finite-sample
    variance on BOTH sides is accurately accounted for (eliminating false positives
    when enrolled reference samples are modest, e.g., 10 trials per probe).
    """
    rng = np.random.default_rng(seed)
    shared = [pid for pid, k in target_trials_per_probe.items() if k > 0 and pid in ref_counts and ref_counts[pid]]
    if not shared:
        return 0.0, 0.05, 0.1

    prep: list[tuple[dict[str, int], list[str], np.ndarray, int, int | None]] = []
    for pid in shared:
        rc = ref_counts[pid]
        vocab = vocabulary(pid, rc)
        probs = _to_probs(rc, vocab, alpha=0.05)
        k_tgt = int(target_trials_per_probe[pid])
        k_ref = int(ref_trials_per_probe[pid]) if ref_trials_per_probe and pid in ref_trials_per_probe else None
        prep.append((rc, vocab, probs, k_tgt, k_ref))

    sim_means = np.zeros(n_simulations, dtype=np.float64)
    for s in range(n_simulations):
        total = 0.0
        for rc, vocab, probs, k_tgt, k_ref in prep:
            drawn_t = rng.multinomial(k_tgt, probs)
            sim_t = {tok: int(c) for tok, c in zip(vocab, drawn_t, strict=False) if c > 0}
            if k_ref is not None and k_ref > 0:
                drawn_r = rng.multinomial(k_ref, probs)
                sim_r = {tok: int(c) for tok, c in zip(vocab, drawn_r, strict=False) if c > 0}
            else:
                sim_r = rc
            total += jensen_shannon_divergence(sim_t, sim_r, alpha=alpha)
        sim_means[s] = total / len(prep)

    mean_v = float(np.mean(sim_means))
    std_v = float(max(np.std(sim_means), 0.015))
    p95_v = float(np.percentile(sim_means, 95))
    return mean_v, std_v, p95_v


def _permuted_mean_jsd(
    target_counts: dict[str, dict[str, int]],
    ref_counts: dict[str, dict[str, int]],
    n_permutations: int,
    seed: int,
    alpha: float,
    *,
    is_live_ab: bool = False,
) -> np.ndarray:
    """Draw label permutations within each prompt, keeping both sample sizes fixed.

    A multivariate hypergeometric draw is equivalent to shuffling the pooled
    answers and taking the first n_target. Work with counts, never expanded text.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_permutations, dtype=np.float64)
    n_probes = 0
    for pid in sorted(target_counts.keys() & ref_counts.keys()):
        left, right = target_counts[pid], ref_counts[pid]
        n_left, n_right = sum(left.values()), sum(right.values())
        if min(n_left, n_right) <= 0:
            continue
        n_probes += 1
        tokens = left.keys() | right.keys()
        vocab = sorted(tokens) if is_live_ab else vocabulary(pid, tokens)
        if len(vocab) == 1:
            continue
        pooled = np.array([left.get(t, 0) + right.get(t, 0) for t in vocab], dtype=np.int64)
        sample = rng.multivariate_hypergeometric(pooled, n_left, size=n_permutations)
        a = (sample + alpha) / (n_left + len(vocab) * alpha)
        b = (pooled - sample + alpha) / (n_right + len(vocab) * alpha)
        m = (a + b) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            kl_a = np.where(a > 0, a * np.log2(a / m), 0.0)
            kl_b = np.where(b > 0, b * np.log2(b / m), 0.0)
        totals += (kl_a + kl_b).sum(axis=1) / 2
    return totals / n_probes if n_probes else np.array([], dtype=np.float64)


def _null_summary(values: np.ndarray) -> tuple[float, float, float]:
    if not values.size:
        return 0.0, 0.05, 0.1
    return float(values.mean()), max(float(values.std()), 0.015), float(np.percentile(values, 95))


def compute_permutation_null_jsd(
    target_counts: dict[str, dict[str, int]],
    ref_counts: dict[str, dict[str, int]],
    n_permutations: int = 200,
    seed: int = 42,
    alpha: float = 0.01,
) -> tuple[float, float, float]:
    """Return mean, regularized standard deviation and 95th percentile under H0."""
    return _null_summary(
        _permuted_mean_jsd(target_counts, ref_counts, n_permutations, seed, alpha)
    )


def compute_self_split_half_jsd(
    single_token_dists: dict[str, SingleTokenDistribution],
    n_splits: int = 80,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate a model's own split-half JSD baseline for calibration."""
    rng = np.random.default_rng(seed)
    usable = [d for d in single_token_dists.values() if sum(d.counts.values()) >= 4]
    if not usable:
        return {"mean": 0.0, "std": 0.05, "p95": 0.1}

    split_means: list[float] = []
    for _ in range(n_splits):
        vals: list[float] = []
        for dist in usable:
            expanded: list[str] = []
            for tok, cnt in dist.counts.items():
                expanded.extend([tok] * cnt)
            if len(expanded) < 4:
                continue
            perm = rng.permutation(len(expanded))
            half = len(expanded) // 2
            c1: dict[str, int] = {}
            c2: dict[str, int] = {}
            for idx in perm[:half]:
                t = expanded[int(idx)]
                c1[t] = c1.get(t, 0) + 1
            for idx in perm[half:]:
                t = expanded[int(idx)]
                c2[t] = c2.get(t, 0) + 1
            vals.append(jensen_shannon_divergence(c1, c2))
        if vals:
            split_means.append(float(np.mean(vals)))

    if not split_means:
        return {"mean": 0.0, "std": 0.05, "p95": 0.1}
    arr = np.array(split_means, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(max(np.std(arr), 0.015)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def compare_single_token_profiles(
    target: dict[str, SingleTokenDistribution],
    reference: dict[str, SingleTokenDistribution],
    *,
    is_live_ab: bool = False,
    n_permutations: int = 999,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare single-token output distributions between target and reference."""
    reference = align_rows(reference, target)
    target = align_rows(target, reference)
    overlap_all = sorted(
        pid
        for pid in set(target) & set(reference)
        if sum(target[pid].counts.values()) > 0 and sum(reference[pid].counts.values()) > 0
    )
    # A tiny overlap can otherwise score 100% when all remaining answers are identical.
    shared_ids = [
        pid
        for pid in overlap_all
        if sum(target[pid].counts.values()) >= 3 and sum(reference[pid].counts.values()) >= 3
    ]
    target_planned_all = sum(
        max(d.total_trials, sum(d.counts.values()) + d.error_count)
        for d in target.values()
    )
    ref_planned_all = sum(
        max(d.total_trials, sum(d.counts.values()) + d.error_count)
        for d in reference.values()
    )
    target_usable_all = sum(sum(d.counts.values()) for d in target.values())
    ref_usable_all = sum(sum(d.counts.values()) for d in reference.values())
    target_valid_rate = target_usable_all / max(target_planned_all, 1)
    ref_valid_rate = ref_usable_all / max(ref_planned_all, 1)

    if not shared_ids:
        return {
            "available": False,
            "num_probes": 0,
            "paired_answers": 0,
            "coverage": 0.0,
            "paired_coverage": 0.0,
            "target_valid_rate": round(target_valid_rate, 4),
            "ref_valid_rate": round(ref_valid_rate, 4),
            "sufficient_data": False,
            "permutation_p": None,
            "mean_jsd": 0.0,
            "null_mean": 0.0,
            "null_std": 0.05,
            "null_p95": 0.1,
            "excess_jsd": 0.0,
            "z_score": 0.0,
            "similarity": 0.5,
            "per_probe": [],
        }

    per_probe: list[dict[str, Any]] = []
    target_trials: dict[str, int] = {}
    ref_counts: dict[str, dict[str, int]] = {}
    jsds: list[float] = []

    for pid in shared_ids:
        tc = target[pid].counts
        rc = reference[pid].counts
        jsd = jensen_shannon_divergence(tc, rc)
        jsds.append(jsd)
        target_trials[pid] = sum(tc.values())
        ref_counts[pid] = rc
        top_t = max(tc.items(), key=lambda x: x[1])[0] if tc else "-"
        top_r = max(rc.items(), key=lambda x: x[1])[0] if rc else "-"
        meta = PROBE_BY_ID.get(pid)
        per_probe.append(
            {
                "probe_id": pid,
                "label_zh": meta.label_zh if meta else pid,
                "label_en": meta.label_en if meta else pid,
                "jsd": round(jsd, 4),
                "target_top": "—" if isinstance(target[pid], CodedRow) else top_t,
                "ref_top": "—" if isinstance(reference[pid], CodedRow) else top_r,
                "target_trials": target_trials[pid],
                "ref_trials": sum(rc.values()),
            }
        )

    per_probe.sort(key=lambda x: x["jsd"], reverse=True)
    mean_jsd = float(np.mean(jsds))

    target_counts_map = {pid: target[pid].counts for pid in shared_ids}
    null = _permuted_mean_jsd(
        target_counts_map, ref_counts, n_permutations, seed, 0.01, is_live_ab=is_live_ab
    )
    null_mean, null_std, null_p95 = _null_summary(null)
    # Include the observed ordering and count ties, also for point-mass nulls.
    p_value = (1 + int(np.count_nonzero(null >= mean_jsd - 1e-12))) / (n_permutations + 1)
    paired = sum(min(row["target_trials"], row["ref_trials"]) for row in per_probe)
    planned = sum(
        min(
            max(target[pid].total_trials, sum(target[pid].counts.values())),
            max(reference[pid].total_trials, sum(reference[pid].counts.values())),
        )
        for pid in target.keys() & reference.keys()
    )
    paired_coverage = paired / max(planned, 1)
    coverage = min(paired_coverage, target_valid_rate, ref_valid_rate)
    # Uniform placeholders and empty/replayed completions carry no identity evidence.
    diverse = all(
        len({tok for pid in shared_ids for tok in side[pid].counts}) >= 3
        for side in (target, reference)
    )
    # When every sampled token is unique, even disjoint samples tie all
    # permutations. Such probes alone cannot support a positive match.
    repeated_probes = sum(
        len(target[pid].counts.keys() | reference[pid].counts.keys())
        < target_trials[pid] + sum(ref_counts[pid].values())
        for pid in shared_ids
    )
    # Older profiles can pass aggregate coverage on open-ended answers alone.
    # For packs with checkable prompts, require at least one shared, usable
    # integer or fixed-choice question. Other/custom packs keep their own IDs.
    constrained = CONSTRAINED_PROBES & target.keys() & reference.keys()
    controls_ok = not constrained or any(
        all(
            sum(
                count for answer, count in side[pid].counts.items()
                if isinstance(side[pid], CodedRow) or normalize_single_token_answer(pid, answer)
            ) >= 3
            for side in (target, reference)
        )
        for pid in constrained
    )
    sufficient = (
        len(shared_ids) >= 6 and paired >= 30 and coverage >= 0.6
        and diverse and repeated_probes >= 3 and controls_ok
    )
    # Both live and registry comparisons account for sampling uncertainty on both sides.

    excess_jsd = mean_jsd - null_mean
    z_score = excess_jsd / max(null_std, 0.015)

    # Convert excess divergence smoothly into a [0, 1] similarity score
    clipped_excess = max(0.0, excess_jsd)
    similarity = float(max(0.0, min(1.0, math.exp(-clipped_excess / 0.24))))

    return {
        "available": True,
        "num_probes": len(shared_ids),
        "paired_answers": paired,
        "coverage": round(coverage, 4),
        "paired_coverage": round(paired_coverage, 4),
        "target_valid_rate": round(target_valid_rate, 4),
        "ref_valid_rate": round(ref_valid_rate, 4),
        "diverse_answers": diverse,
        "repeated_probes": repeated_probes,
        "constrained_answers_ok": controls_ok,
        "sufficient_data": sufficient,
        "permutation_p": p_value,
        "n_permutations": n_permutations,
        "seed": seed,
        "mean_jsd": round(mean_jsd, 4),
        "null_mean": round(null_mean, 4),
        "null_std": round(null_std, 4),
        "null_p95": round(null_p95, 4),
        "excess_jsd": round(excess_jsd, 4),
        "z_score": round(float(z_score), 2),
        "similarity": round(similarity, 4),
        "per_probe": per_probe,
    }


def compare_tokenizer_profiles(
    target: TokenizerProfile,
    reference: TokenizerProfile,
) -> dict[str, Any]:
    """Compare token deltas after subtracting constant framing overhead."""
    if not target.available or not reference.available:
        return {
            "available": False,
            "num_probes": 0,
            "rel_l1_error": 0.0,
            "exact_match_ratio": 0.0,
            "cosine_similarity": 0.0,
            "distance": 0.0,
            "similarity": 0.5,
            "comparisons": [],
        }

    shared = sorted(set(target.deltas) & set(reference.deltas))
    if not shared:
        return {
            "available": False,
            "num_probes": 0,
            "rel_l1_error": 0.0,
            "exact_match_ratio": 0.0,
            "cosine_similarity": 0.0,
            "distance": 0.0,
            "similarity": 0.5,
            "comparisons": [],
        }

    t_vec = np.array([float(target.deltas[k]) for k in shared], dtype=np.float64)
    r_vec = np.array([float(reference.deltas[k]) for k in shared], dtype=np.float64)

    abs_diff = np.abs(t_vec - r_vec)
    denom = np.maximum(np.maximum(np.abs(t_vec), np.abs(r_vec)), 1.0)
    rel_l1 = float(np.mean(abs_diff / denom))
    exact_matches = int(np.sum(abs_diff <= 0.5))
    exact_ratio = exact_matches / len(shared)

    norm_t = float(np.linalg.norm(t_vec))
    norm_r = float(np.linalg.norm(r_vec))
    cos_sim = float(np.dot(t_vec, r_vec) / (norm_t * norm_r)) if norm_t > 0 and norm_r > 0 else 0.0

    # Distance in [0, 1]; rel_l1 == 0.25 already indicates a clearly different tokenizer
    distance = float(max(0.0, min(1.0, rel_l1 / 0.25)))
    similarity = float(max(0.0, min(1.0, 1.0 - distance)))

    comparisons: list[dict[str, Any]] = []
    for k in shared:
        tv = target.deltas[k]
        rv = reference.deltas[k]
        meta = TOKENIZER_LABELS.get(k, {"zh": k, "en": k})
        comparisons.append(
            {
                "payload_id": k,
                "label_zh": meta["zh"],
                "label_en": meta["en"],
                "target_delta": tv,
                "ref_delta": rv,
                "diff": tv - rv,
                "match": tv == rv,
            }
        )

    return {
        "available": True,
        "num_probes": len(shared),
        "rel_l1_error": round(rel_l1, 4),
        "exact_match_ratio": round(exact_ratio, 4),
        "cosine_similarity": round(cos_sim, 4),
        "distance": round(distance, 4),
        "similarity": round(similarity, 4),
        "comparisons": comparisons,
    }


def compare_stylometry_profiles(
    target: StylometryProfile,
    reference: StylometryProfile,
) -> dict[str, Any]:
    """Compare normalized stylometry feature vectors."""
    shared = sorted(set(target.features) & set(reference.features))
    # Aggregates computed over different tasks cannot be aligned from saved
    # snippets. Keep support for two legacy, vector-only profiles.
    target_ids = completed_behavior(target)
    ref_ids = completed_behavior(reference)
    has_tasks = bool(target.sample_outputs or reference.sample_outputs or target.checks or reference.checks)
    shared_tasks = len(target_ids & ref_ids)
    # A previous fingerprint may have only a vector. Missing metadata alone
    # does not imply a failed collection.
    missing = (target.checks.keys() - target_ids) | (reference.checks.keys() - ref_ids)
    observations = {
        "checks": behavior_rows(target, reference),
        "insufficient_tasks": bool(missing) and shared_tasks < MIN_BEHAVIOR,
        "shared_tasks": shared_tasks,
        "same_tasks": target_ids == ref_ids,
    }
    if not shared or (has_tasks and (target_ids != ref_ids or len(target_ids) < MIN_BEHAVIOR)):
        return {
            **observations,
            "available": False,
            "num_features": 0,
            "l1_distance": 0.0,
            "cosine_similarity": 0.0,
            "distance": 0.0,
            "similarity": 0.5,
        }

    t_vec = np.array([float(target.features[k]) for k in shared], dtype=np.float64)
    r_vec = np.array([float(reference.features[k]) for k in shared], dtype=np.float64)

    mean_l1 = float(np.mean(np.abs(t_vec - r_vec)))
    norm_t = float(np.linalg.norm(t_vec))
    norm_r = float(np.linalg.norm(r_vec))
    cos_sim = float(np.dot(t_vec, r_vec) / (norm_t * norm_r)) if norm_t > 0 and norm_r > 0 else 0.0
    cos_sim = max(0.0, min(1.0, cos_sim))

    # Blend cosine distance and normalized L1 distance
    l1_dist = min(1.0, mean_l1 / 0.45)
    cos_dist = 1.0 - cos_sim
    distance = float(max(0.0, min(1.0, 0.55 * l1_dist + 0.45 * cos_dist)))
    similarity = float(max(0.0, min(1.0, 1.0 - distance)))

    return {
        **observations,
        "available": True,
        "num_features": len(shared),
        "l1_distance": round(mean_l1, 4),
        "cosine_similarity": round(cos_sim, 4),
        "distance": round(distance, 4),
        "similarity": round(similarity, 4),
    }


def compare_hard_probe_profiles(
    target: HardProbeProfile,
    reference: HardProbeProfile,
) -> dict[str, Any]:
    """Compare Layer 4 hard anti-routing probes & long-context token consistency."""
    shared = [pid for pid in target.results if pid in reference.results]
    context = {
        "target_excluded": target.excluded,
        "ref_excluded": reference.excluded,
        "scoring_mismatch": target.scoring_version != reference.scoring_version,
        "insufficient_tasks": bool(target.excluded or reference.excluded) and len(shared) < MIN_HARD,
    }
    if (
        not target.available or not reference.available
        or len(shared) < MIN_HARD or context["scoring_mismatch"]
    ):
        return {
            **context,
            "available": False,
            "num_tasks": len(shared),
            "target_avg_score": None,
            "ref_avg_score": None,
            "capability_drop": 0.0,
            "mean_score_diff": 0.0,
            "long_context_token_rel_diff": None,
            "long_context_routing_suspect": False,
            "distance": 0.0,
            "similarity": 0.5,
            "per_task": [],
        }

    t_scores: list[float] = []
    r_scores: list[float] = []
    diffs: list[float] = []
    per_task: list[dict[str, Any]] = []
    for pid in shared:
        tr = target.results[pid]
        rr = reference.results[pid]
        t_scores.append(tr.score)
        r_scores.append(rr.score)
        diffs.append(abs(tr.score - rr.score))
        per_task.append(
            {
                "probe_id": pid,
                "label_zh": tr.label_zh,
                "label_en": tr.label_en,
                "target_score": tr.score,
                "ref_score": rr.score,
                "diff": round(tr.score - rr.score, 4),
                "target_passed": tr.passed,
                "ref_passed": rr.passed,
                "target_checks_failed": tr.checks_failed,
                "ref_checks_failed": rr.checks_failed,
                "target_prompt_tokens": tr.prompt_tokens,
                "ref_prompt_tokens": rr.prompt_tokens,
            }
        )

    t_avg = float(np.mean(t_scores))
    r_avg = float(np.mean(r_scores))
    cap_drop = max(0.0, r_avg - t_avg)
    mean_diff = float(np.mean(diffs))

    lc_rel_diff: float | None = None
    lc_suspect = False
    if (
        "long_context_multi_needle" in shared
        and target.long_context_prompt_tokens and reference.long_context_prompt_tokens
    ):
        tp = float(target.long_context_prompt_tokens)
        rp = float(reference.long_context_prompt_tokens)
        lc_rel_diff = abs(tp - rp) / max(tp, rp, 1.0)
        if lc_rel_diff > 0.12:
            lc_suspect = True

    task_sim = max(0.0, min(1.0, 1.0 - mean_diff))
    if lc_rel_diff is not None:
        tok_sim = max(0.0, min(1.0, 1.0 - lc_rel_diff / 0.25))
        similarity = 0.65 * task_sim + 0.35 * tok_sim
    else:
        similarity = task_sim

    if lc_suspect:
        similarity = min(similarity, 0.45)

    similarity = round(float(max(0.0, min(1.0, similarity))), 4)
    return {
        **context,
        "available": True,
        "num_tasks": len(shared),
        "target_avg_score": round(t_avg, 4),
        "ref_avg_score": round(r_avg, 4),
        "capability_drop": round(cap_drop, 4),
        "mean_score_diff": round(mean_diff, 4),
        "long_context_token_rel_diff": round(lc_rel_diff, 4) if lc_rel_diff is not None else None,
        "long_context_routing_suspect": lc_suspect,
        "distance": round(1.0 - similarity, 4),
        "similarity": similarity,
        "per_task": per_task,
    }


def compute_api_tail_audit(
    target: dict[str, SingleTokenDistribution],
    reference: dict[str, SingleTokenDistribution],
    *,
    is_live_ab: bool = False,
    z_threshold: float = 3.0,
    n_permutations: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Exploratory tail diagnostic on empirical short answers.

    Unlike the API-TAIL paper we have no white-box reference logits. The fitted
    temperature is held fixed in permutations, and the excess is not an
    estimate of the fraction of requests routed to a different model.
    """
    reference = align_rows(reference, target)
    target = align_rows(target, reference)
    shared_ids = sorted(
        pid
        for pid in set(target) & set(reference)
        if sum(target[pid].counts.values()) > 0 and sum(reference[pid].counts.values()) > 0
    )
    if not shared_ids:
        return {
            "available": False,
            "total_responses": 0,
            "aligned_temperature": 1.0,
            "z_threshold": z_threshold,
            "tail_count": 0,
            "null_tail_mean": 0.0,
            "null_tail_std": 0.0,
            "tail_threshold_95": 0.0,
            "tail_threshold_99": 0.0,
            "tail_z_score": 0.0,
            "tail_excess": 0.0,
            "estimated_substitution_rate": 0.0,
            "partial_substitution_suspect": False,
            "similarity": 0.5,
        }

    # Build per-probe reference probabilities with reserved OOV bucket
    ref_models: dict[str, tuple[dict[str, float], float]] = {}
    for pid in shared_ids:
        rc = reference[pid].counts
        n_ref = float(sum(rc.values()))
        p_oov = min(0.025, 0.25 / (n_ref + 2.0))
        base_probs = {
            tok: (1.0 - p_oov) * (float(rc[tok]) / n_ref)
            for tok in (rc if is_live_ab else vocabulary(pid, rc)) if rc[tok] > 0
        }
        ref_models[pid] = (base_probs, p_oov)

    beta_grid = np.geomspace(0.5, 2.0, 25)

    def _probe_moments(
        base_probs: dict[str, float], p_oov: float, beta: float
    ) -> tuple[dict[str, float], float, float, float, float]:
        vals = np.array(list(base_probs.values()) + [p_oov], dtype=np.float64)
        scaled = np.power(np.maximum(vals, 1e-12), beta)
        z_norm = float(np.sum(scaled))
        q = scaled / z_norm
        surprisals = -np.log2(np.maximum(q, 1e-12))
        mu = float(np.sum(q * surprisals))
        var = float(np.sum(q * np.square(surprisals - mu)))
        sigma = float(max(math.sqrt(max(var, 0.0)), 0.35))
        clipped_z = np.clip((surprisals - mu) / sigma, -3.0, 3.0)
        theo_clipped_mean = float(np.sum(q * clipped_z))
        keys = list(base_probs.keys())
        s_map = {k: float(surprisals[i]) for i, k in enumerate(keys)}
        s_oov = float(surprisals[-1])
        return s_map, s_oov, mu, sigma, theo_clipped_mean

    def _score_batch_with_theo(
        batch_counts: dict[str, dict[str, int]],
        models_map: dict[str, tuple[dict[str, float], float]],
        beta: float,
    ) -> tuple[list[float], float]:
        z_scores: list[float] = []
        theo_sum = 0.0
        for pid in shared_ids:
            bc = batch_counts.get(pid)
            if not bc:
                continue
            base_probs, p_oov = models_map[pid]
            s_map, s_oov, mu, sigma, theo_mean_p = _probe_moments(base_probs, p_oov, beta)
            for tok, cnt in bc.items():
                s_val = s_map.get(tok, s_oov)
                z_val = (s_val - mu) / sigma
                n_c = int(cnt)
                z_scores.extend([z_val] * n_c)
                theo_sum += theo_mean_p * n_c
        theo_avg = theo_sum / max(len(z_scores), 1)
        return z_scores, theo_avg

    target_counts_map = {
        pid: target[pid].counts if is_live_ab else {
            w: target[pid].counts[w] for w in vocabulary(pid, target[pid].counts)
        }
        for pid in shared_ids
    }
    # Step 1: Winsorized-mean matching aligns effective temperature T_hat accurately
    # on genuine peaked distributions (avoiding boundary collapse at T=0.333) while
    # staying robust to foreign tail outliers (z > 3.0).
    best_beta = 1.0
    best_gap = float("inf")
    best_z_scores: list[float] = []
    for beta in beta_grid:
        zs, theo_avg = _score_batch_with_theo(target_counts_map, ref_models, float(beta))
        if not zs:
            continue
        obs_clipped_avg = float(np.mean(np.clip(np.array(zs, dtype=np.float64), -3.0, 3.0)))
        gap = abs(obs_clipped_avg - theo_avg)
        if gap < best_gap:
            best_gap = gap
            best_beta = float(beta)
            best_z_scores = zs

    total_n = len(best_z_scores)
    if total_n == 0:
        return {"available": False, "total_responses": 0, "similarity": 0.5, "partial_substitution_suspect": False}

    tail_count = sum(1 for z in best_z_scores if z > z_threshold)

    # Step 2: Two-sample permutation calibration of tail count under H0 (no substitution)
    rng = np.random.default_rng(seed)
    prep: list[tuple[str, list[str], int]] = []
    for pid in shared_ids:
        t, r = target[pid].counts, reference[pid].counts
        if is_live_ab:
            pool = [tok for row in (t, r) for tok, n in row.items() for _ in range(n)]
        else:
            pool = [
                tok for tok in vocabulary(pid, t.keys() | r.keys())
                for _ in range(t.get(tok, 0) + r.get(tok, 0))
            ]
        prep.append((pid, pool, sum(t.values())))

    # Pre-score using exact beta_hat for fast permutation null calibration
    null_tails = np.zeros(n_permutations, dtype=np.float64)
    for s in range(n_permutations):
        k_perm = 0
        for _pid, pool, n_t in prep:
            perm = rng.permutation(len(pool))
            sim_t: dict[str, int] = {}
            sim_r: dict[str, int] = {}
            for idx in perm[:n_t]:
                tok = pool[int(idx)]
                sim_t[tok] = sim_t.get(tok, 0) + 1
            for idx in perm[n_t:]:
                tok = pool[int(idx)]
                sim_r[tok] = sim_r.get(tok, 0) + 1
            n_r = float(sum(sim_r.values()))
            p_oov = min(0.025, 0.25 / (n_r + 2.0))
            bp = {tok: (1.0 - p_oov) * (float(c) / n_r) for tok, c in sim_r.items() if c > 0}
            s_map, s_oov, mu, sigma, _theo = _probe_moments(bp, p_oov, best_beta)
            for tok, cnt in sim_t.items():
                if (s_map.get(tok, s_oov) - mu) / sigma > z_threshold:
                    k_perm += int(cnt)
        null_tails[s] = float(k_perm)

    null_mean = float(np.mean(null_tails))
    null_std = float(max(np.std(null_tails), 1.0))
    tau_95 = float(np.percentile(null_tails, 95))
    tau_99 = float(np.percentile(null_tails, 99))

    tail_z = (float(tail_count) - null_mean) / null_std
    est_rate = max(0.0, (float(tail_count) - null_mean) / max(float(total_n) - null_mean, 1.0))
    suspect = bool(float(tail_count) > tau_99 and tail_z > 2.8 and est_rate >= 0.08)
    similarity = max(0.0, min(1.0, 1.0 - est_rate / 0.35))

    return {
        "available": True,
        "total_responses": total_n,
        "aligned_temperature": round(1.0 / best_beta, 3),
        "z_threshold": z_threshold,
        "tail_count": int(tail_count),
        "null_tail_mean": round(null_mean, 2),
        "null_tail_std": round(null_std, 2),
        "tail_threshold_95": round(tau_95, 2),
        "tail_threshold_99": round(tau_99, 2),
        "tail_z_score": round(float(tail_z), 2),
        "tail_excess": round(float(est_rate), 4),
        "estimated_substitution_rate": round(float(est_rate), 4),  # legacy alias
        "partial_substitution_suspect": suspect,
        "similarity": round(float(similarity), 4),
    }


def _sufficient_answers(st: dict[str, Any]) -> bool:
    return bool(st.get("available") and st.get("sufficient_data", st.get("num_probes", 0) >= 6))


def _distribution_status(st: dict[str, Any]) -> str:
    if not _sufficient_answers(st):
        return "skipped"
    excess = st["excess_jsd"]
    p = st.get("permutation_p")
    # Accept older caller-provided summaries without a permutation p-value.
    if p is None:
        return "fail" if st["z_score"] > 4 and excess > 0.10 else (
            "warn" if st["z_score"] > 2.5 and excess > 0.05 else "pass"
        )
    # Leave room for direction, within-scan drift and optional confirmation.
    # The ranking path only uses JSD and retains its original cutoffs.
    combined = st.get("routing", {}).get("available")
    fail_p = 0.002 if combined else 0.005
    warn_p = 0.002 if combined else 0.015
    if p <= fail_p and excess >= 0.06:
        return "fail"
    if p <= warn_p and excess >= 0.04:
        return "warn"
    return "pass"


def _tokenizer_status(tok: dict[str, Any]) -> str:
    if not tok.get("available") or tok.get("num_probes", 0) < 6:
        return "skipped"
    err = tok["rel_l1_error"]
    if err > 0.15 or (err > 0.08 and tok["exact_match_ratio"] < 0.60):
        return "fail"
    return "warn" if err > 0.05 else "pass"


def _history_pool_summary(pool: dict[str, Any]) -> tuple[str, str]:
    """Report why the optional contrast ran or was skipped."""
    if pool.get("available"):
        h, r = pool["history_answers"], pool["direct_answers"]
        p, limit = pool["permutation_p"], pool["threshold"]
        drift = pool["drift_p"]
        return (
            f" 历史合并检查仅在此项使用 {h} 条历史和 {r} 条直连回答"
            f"（历史偏移检验 p={drift:.3g}，合并检验 p={p:.3g}，报警线 {limit:.3g}）。",
            f" Only the pooled check combines {h} prior and {r} direct answers "
            f"(drift p={drift:.3g}, pooled p={p:.3g}, cutoff {limit:.3g}).",
        )
    if pool.get("reason") == "history_drift":
        return (
            f" 历史与当前直连回答有偏移（p={pool['drift_p']:.3g}），已跳过合并。请核对基准版本。",
            f" Prior and direct samples differ (p={pool['drift_p']:.3g}). "
            "Skipped pooling. Check the enrolled revision.",
        )
    if pool.get("reason") == "control_rarity":
        return (
            " 直连端相对历史样本也有较多少见回答，已跳过合并。请检查缓存和基准版本。",
            " Direct answers also look unusual against the prior. Skipped pooling. "
            "Check caching and the enrolled revision.",
        )
    if pool.get("reason") == "outside_band":
        return (
            " 未满足边界复核条件，未合并历史样本。",
            " Outside the borderline range. No prior answers were pooled.",
        )
    return (
        " 缺少可比样本，未合并历史回答。",
        " Insufficient comparable data for pooling.",
    )


def _contrast_summary(info: dict[str, Any]) -> tuple[str, str]:
    if info["applied"]:
        n, active = info["shared_probes"], info["informative_probes"]
        return (
            f" 首轮已使用预选替代指纹，{n} 道可比题中有 {active} 道提供了区分信息。"
            "报警也不能确认替代型号或分流比例。",
            f" The preselected alternative contributed to {active} of {n} comparable prompts "
            "in the initial screen. An alert cannot identify the substitute or routing share.",
        )
    reason = info.get("reason")
    zh, en = {
        "sampling_mismatch": ("采样设置缺失或不一致", "Missing or incompatible decoding settings"),
        "unstable_reference": ("官方对照不稳定", "Unstable reference"),
        "insufficient_variation": ("回答变化不足", "Insufficient answer variation"),
        "insufficient_coverage": ("可比题目不足", "Too few comparable prompts"),
        "insufficient_markers": ("可区分的回答不足", "Too few distinctive answers"),
    }.get(reason, ("可用短答不足", "Insufficient usable answers"))
    return f" {zh}，未使用预选替代指纹。", f" {en}. The preselected alternative was skipped."


def fuse_verification_verdict(
    st_cmp: dict[str, Any],
    tok_cmp: dict[str, Any],
    style_cmp: dict[str, Any],
    protocol_dna: ProtocolDNA,
    hard_cmp: dict[str, Any] | None = None,
    api_tail_cmp: dict[str, Any] | None = None,
    *,
    sampling_mismatch: bool = False,
) -> tuple[Verdict, float, float, list[LayerScore], list[str], str, str]:
    """Fuse all available probe layers + protocol red flags into a final forensic verdict."""
    has_hard = bool(hard_cmp and hard_cmp.get("available"))
    st_status = _distribution_status(st_cmp)
    routing = st_cmp.get("routing", {})
    burst = st_cmp.get("burst", {})
    burst_used = burst.get("available") and not sampling_mismatch and st_status != "skipped"
    burst_alert = bool(burst_used and burst["target"]["suspect"])
    reference_burst = bool(burst_used and burst["reference"]["suspect"])
    unstable_ref = reference_burst or st_cmp.get("reference_window", {}).get("suspect", False)
    routing_used = (
        st_status != "skipped" and not sampling_mismatch and routing.get("available")
        and not unstable_ref
    )
    followup = routing.get("followup", {}) if routing_used else {}
    followup_failed = bool(followup and not followup.get("available"))
    supplement = routing.get("supplement", {}) if routing_used else {}
    joint = supplement.get("joint", {})
    joint_only = (
        joint.get("suspect") and not routing.get("suspect") and not supplement.get("suspect")
    )
    pool = routing.get("history_pool", {}) if routing_used else {}
    pool_alert = pool.get("available") and pool.get("suspect")
    routing_alert = bool(routing_used and (
        routing.get("suspect") or supplement.get("suspect") or joint_only or pool_alert
        or (followup.get("available") and followup.get("suspect"))
    ))
    time_alert = not sampling_mismatch and st_cmp.get("within_scan", {}).get("suspect", False)
    tok_status = _tokenizer_status(tok_cmp)
    has_tail = bool(api_tail_cmp and api_tail_cmp.get("available") and st_status != "skipped")
    raw_weights = {
        "single_token": (0.42 if has_hard else 0.55) if st_status != "skipped" else 0.0,
        "tokenizer": (0.25 if has_hard else 0.30) if tok_status != "skipped" else 0.0,
        "hard_probes": 0.20 if has_hard else 0.0,
        "stylometry": (0.13 if has_hard else 0.15) if style_cmp.get("available") else 0.0,
        "api_tail": 0.0,  # Reuses layer 1 answers, so it gets no independent vote.
    }
    w_sum = sum(raw_weights.values())
    if w_sum > 0:
        weights = {k: v / w_sum for k, v in raw_weights.items()}
    else:
        weights = {k: 0.0 for k in raw_weights}

    layers: list[LayerScore] = []
    red_flags = list(protocol_dna.red_flags)
    if sampling_mismatch:
        red_flags.append("两端对温度参数的支持或推理强度不同，短答分布可能受影响。")

    # Layer 1: Single-Token Distribution
    if st_status != "skipped":
        status = st_status
        sim = float(st_cmp["similarity"])
        p = st_cmp.get("permutation_p")
        metrics = f"JSD={st_cmp['mean_jsd']:.3f}, Δ={st_cmp['excess_jsd']:+.3f}"
        if p is not None:
            metrics += f", p={p:.3g}"
        description = {
            "fail": ("短答分布明显偏离基准", "Strong short-answer divergence"),
            "warn": ("短答分布有偏移，需复测", "Short answers differ, repeat the test"),
            "pass": ("未检出明显的短答分布差异", "No substantial short-answer drift detected"),
        }[status]
        if (routing_alert or time_alert or burst_alert or unstable_ref or followup_failed) and status == "pass":
            status = "warn"
            description = ("短答分布需复测", "Repeat the short-answer check")
        summary_zh = f"{description[0]}（{st_cmp['num_probes']} 题，{metrics}）。"
        summary_en = f"{description[1]} ({st_cmp['num_probes']} prompts, {metrics})."
        if routing_used:
            rp, nf = routing["permutation_p"], routing["families_compared"]
            sources = f"另参考 {nf} 个家族" if nf else "仅对照指定基准"
            summary_zh += f" 混合路由筛查 p={rp:.3g}（{sources}）。"
            summary_en += f" Routing screen p={rp:.3g} ({nf} other reference families)."
            if supplement:
                history = supplement["method"] == "history"
                zh = "同型号历史指纹加权" if history else "罕见回答"
                en = "History-weighted" if history else "Rare-answer"
                n = supplement["num_probes"]
                sp, limit = supplement["permutation_p"], supplement["threshold"]
                summary_zh += f" {zh}补充检查 {n} 题，p={sp:.3g}，报警线为 {limit:.3g}。"
                summary_en += f" {en} check on {n} prompts, p={sp:.3g}, cutoff {limit:.3g}."
                if history and (novelty := supplement.get("novelty")):
                    prompts = novelty["num_probes"]
                    relay = f"{novelty['target_unseen']}/{novelty['target_total']}"
                    direct = f"{novelty['ref_unseen']}/{novelty['ref_total']}"
                    summary_zh += (
                        f" 在 {prompts} 道可比题中，历史指纹未记录的回答在中转端占 {relay}，"
                        f"在官方对照占 {direct}。正常波动也会产生新回答。"
                    )
                    summary_en += (
                        f" Across {prompts} prompts, {relay} valid relay answers and {direct} "
                        "reference answers were absent from the same prior enrollment for that "
                        "prompt. Normal variation can also produce new answers."
                    )
                if supplement["suspect"]:
                    summary_zh += " 补充检查提示异常，与首轮共用样本。"
                    summary_en += " This flag reuses the initial responses."
                if joint_only:
                    jp, cutoff = joint["permutation_p"], joint["threshold"]
                    summary_zh += (
                        f" 两项单独均未报警，使用同一批置换的联合检查提示复测"
                        f"（p={jp:.3g}，报警线 {cutoff:.3g}）。"
                    )
                    summary_en += (
                        f" Neither check flagged alone. A joint check using the same shuffles "
                        f"suggests a retest (p={jp:.3g}, cutoff {cutoff:.3g})."
                    )
            if pool and pool.get("reason") != "no_history":
                pool_zh, pool_en = _history_pool_summary(pool)
                summary_zh += pool_zh
                summary_en += pool_en
            if followup:
                count = followup["calls"]
                if followup.get("available"):
                    fp = followup["permutation_p"]
                    cutoff = followup.get("threshold", 0.005)
                    summary_zh += f" 独立复测 {count} 次调用，p={fp:.3g}，复测报警线为 {cutoff:.3g}。"
                    summary_en += f" Fresh batch of {count} calls, p={fp:.3g}, cutoff {cutoff:.3g}."
                    if weighted := followup.get("pilot_weighted_probes"):
                        summary_zh += f" 其中 {weighted} 道题降低了首轮官方常见答案的权重。"
                        summary_en += f" Downweighted frequent pilot reference answers on {weighted} prompts."
                else:
                    _, why_zh, why_en = followup_failure(followup)
                    summary_zh += f" 复测 {count} 次调用，{why_zh}。"
                    summary_en += f" Follow-up ({count} calls). {why_en}."
            if routing_alert:
                # Same answers, no second vote or independent corroboration.
                shift = "少见回答增多或偏向其他家族" if nf else "少见回答增多"
                summary_zh += f" 中转端{shift}，请复测。无法由此确定替换比例。"
                summary_en += " Unusual short answers warrant a retest. No substitution rate inferred."
        history_status = st_cmp.get("enrollment_weighting")
        if history_status == "no_compatible_profile":
            summary_zh += " 没有可比的同型号历史指纹，本次使用罕见回答检查。"
            summary_en += " No compatible prior enrollment. Used the rare-answer check."
        elif history_status == "insufficient_data":
            summary_zh += " 本轮没有足够的可比数据，未使用历史加权。"
            summary_en += " Not enough comparable data for history weighting."
        if time_alert:
            summary_zh += " 本轮前后半段的中转端短答分布变化明显，建议分时复测。"
            summary_en += " Relay answers shifted between the first and second halves. Repeat at another time."
        if burst_used:
            tp = burst["target"]["permutation_p"]
            rp = burst["reference"]["permutation_p"]
            cutoff = burst["threshold"]
            summary_zh += f" 短时集中检查（中转端 p={tp:.3g}，官方对照 p={rp:.3g}，报警线 {cutoff:.3g}）。"
            summary_en += f" Burst screen (relay p={tp:.3g}, reference p={rp:.3g}, cutoff {cutoff:.3g})."
            if burst_alert or reference_burst:
                peak = burst["reference" if reference_burst else "target"]
                zh, en = ("官方对照", "Reference") if reference_burst else ("中转端", "Relay")
                lo, hi = peak["first_slot"], peak["last_slot"]
                summary_zh += (
                    f" {zh}的少见回答集中在计划中的第 {lo}–{hi} 次短答请求。"
                    "并发请求的实际处理顺序可能不同，无法据此推算换模次数或时间。"
                )
                summary_en += (
                    f" {en} rare answers clustered in scheduled short-answer slots {lo}–{hi}. "
                    "Concurrent requests may run out of order. The window cannot establish "
                    "the number or timing of substitutions."
                )
        elif burst:
            summary_zh += " 短时集中检查缺少可比数据，已跳过。"
            summary_en += " Insufficient comparable data for burst screening."
        if st_cmp.get("reference_window", {}).get("suspect"):
            summary_zh += " 官方对照在本轮前后半段出现偏移。"
            summary_en += " The reference drifted during this scan."
        if status != "pass":
            red_flags.append(summary_zh)
        layers.append(
            LayerScore(
                name="single_token",
                available=True,
                score=sim,
                distance=round(1.0 - sim, 4),
                weight=round(weights["single_token"], 3),
                status=status,
                summary_zh=summary_zh,
                summary_en=summary_en,
                details={k: v for k, v in st_cmp.items() if k != "per_probe"},
            )
        )
    else:
        layers.append(
            LayerScore(
                name="single_token",
                available=False,
                weight=0.0,
                status="skipped",
                summary_zh="短答样本不足或缺乏多样性，已跳过分布检验。",
                summary_en="Insufficient usable or distinct answers for distribution testing.",
                details={k: v for k, v in st_cmp.items() if k != "per_probe"},
            )
        )

    if contrast := routing.get("contrast"):
        # Distinguish a computed direction from one admitted to the verdict.
        info = {**contrast, "applied": bool(routing_used and contrast.get("available"))}
        if unstable_ref:
            info["reason"] = "unstable_reference"
        elif sampling_mismatch:
            info["reason"] = "sampling_mismatch"
        layers[0].details["routing"] = {**routing, "contrast": info}
        zh, en = _contrast_summary(info)
        layers[0].summary_zh += zh
        layers[0].summary_en += en

    if panel := st_cmp.get("panel"):
        size = len(panel["probe_ids"])
        repeats = panel["repeats"]
        layers[0].summary_zh += (
            f" 首轮使用实验性集中采样，每端 {size} 题 × {repeats} 次。"
            "题目覆盖面较小，可能漏掉其他类型的差异。"
        )
        layers[0].summary_en += (
            f" Experimental focused panel, {size} prompts × {repeats} attempts per endpoint. "
            "Narrower coverage can miss other differences."
        )

    split = st_cmp.get("split")
    if split:
        delay = split["delay_seconds"]
        layers[0].summary_zh += f" 分时采样，两批短答间隔 {delay} 秒。"
        layers[0].summary_en += f" Spaced sampling with a {delay}s pause between short-answer batches."
        for i, window in enumerate(split["windows"], 1):
            pairs, total = window["paired_answers"], window["attempts_per_side"]
            layers[0].summary_zh += f" 第 {i} 批有效配对 {pairs}/{total}。"
            layers[0].summary_en += f" Batch {i} had {pairs}/{total} usable pairs."
            if not window["sufficient_data"]:
                left, right = window["target_valid_rate"], window["ref_valid_rate"]
                layers[0].summary_zh += f" 该批目标有效率 {left:.0%}，基准有效率 {right:.0%}。"
                layers[0].summary_en += f" Valid answers in this batch were {left:.0%} on target and {right:.0%} on reference."
        if not split["sufficient_data"]:
            layers[0].summary_zh += " 分批证据不足。"
            layers[0].summary_en += " Insufficient evidence in at least one batch."
            if layers[0].status == "pass":
                layers[0].status = "warn"

    # Layer 2: Differential Tokenizer
    if tok_status != "skipped":
        rel_err = float(tok_cmp["rel_l1_error"])
        exact_ratio = float(tok_cmp["exact_match_ratio"])
        sim = float(tok_cmp["similarity"])
        exact_pct = int(round(exact_ratio * 100))
        if tok_status == "fail":
            status = "fail"
            summary_zh = f"差分分词器指纹不匹配 (相对误差 {rel_err:.1%}, 完全吻合率仅 {exact_pct}%)，可能存在词表或计量方式差异。"
            summary_en = f"Differential tokenizer mismatch (rel L1 error {rel_err:.1%}, exact match {exact_pct}%)."
            red_flags.append(summary_zh)
        elif rel_err > 0.05:
            status = "warn"
            summary_zh = f"差分分词器存在轻微差异 (相对误差 {rel_err:.1%}, 吻合率 {exact_pct}%)。"
            summary_en = f"Minor tokenizer delta variance (rel L1 error {rel_err:.1%}, exact match {exact_pct}%)."
        else:
            status = "pass"
            summary_zh = f"差分分词器指纹完全/高度吻合 (相对误差 {rel_err:.1%}, 吻合率 {exact_pct}%)。"
            summary_en = f"Differential tokenizer matches reference (rel L1 error {rel_err:.1%}, exact match {exact_pct}%)."
        layers.append(
            LayerScore(
                name="tokenizer",
                available=True,
                score=sim,
                distance=round(1.0 - sim, 4),
                weight=round(weights["tokenizer"], 3),
                status=status,
                summary_zh=summary_zh,
                summary_en=summary_en,
                details={k: v for k, v in tok_cmp.items() if k != "comparisons"},
            )
        )
    else:
        layers.append(
            LayerScore(
                name="tokenizer",
                available=False,
                weight=0.0,
                status="skipped",
                summary_zh="目标或对照接口未返回完整 usage.prompt_tokens，已自动调整其余层权重。",
                summary_en="Incomplete usage.prompt_tokens on target or reference; weights re-normalized.",
            )
        )

    # Layer 3: Stylometry
    if style_cmp.get("available"):
        sim = float(style_cmp["similarity"])
        if sim < 0.45:
            status = "fail"
            summary_zh = f"写作风格与排版特征差异明显 (相似度 {sim:.0%})。"
            summary_en = f"Writing style & formatting differ sharply (similarity {sim:.0%})."
        elif sim < 0.70:
            status = "warn"
            summary_zh = f"写作风格存在一定差异 (相似度 {sim:.0%})，可能受系统提示词影响。"
            summary_en = f"Moderate stylometry variance (similarity {sim:.0%})."
        else:
            status = "pass"
            summary_zh = f"写作与排版特征相似度为 {sim:.0%}。不同模型也可能有相近的文风，单凭这一项无法确认身份。"
            summary_en = f"Writing and formatting similarity is {sim:.0%}. Different models can share a style. This alone cannot confirm identity."
        layers.append(
            LayerScore(
                name="stylometry",
                available=True,
                score=sim,
                distance=round(1.0 - sim, 4),
                weight=round(weights["stylometry"], 3),
                status=status,
                summary_zh=summary_zh,
                summary_en=summary_en,
                details=style_cmp,
            )
        )
    else:
        layers.append(
            LayerScore(
                name="stylometry",
                available=False,
                weight=0.0,
                status="skipped",
                summary_zh="风格比较需要两端完成相同的至少 3 道行为题。",
                summary_en="Style comparison requires the same set of at least three completed tasks.",
                details={k: v for k, v in style_cmp.items() if k not in {"distance", "similarity"}},
            )
        )

    # Layer 4: Hard Anti-Routing & Capability Probes
    hard_lc_suspect = False
    hard_lc_severe = False
    hard_cap_drop = False
    if has_hard and hard_cmp is not None:
        h_sim = float(hard_cmp["similarity"])
        t_avg = float(hard_cmp["target_avg_score"])
        r_avg = float(hard_cmp["ref_avg_score"])
        cap_drop = float(hard_cmp["capability_drop"])
        lc_rel = hard_cmp.get("long_context_token_rel_diff")
        hard_lc_suspect = bool(hard_cmp.get("long_context_routing_suspect"))
        hard_lc_severe = bool(hard_lc_suspect and (cap_drop >= 0.30 or (lc_rel is not None and lc_rel > 0.20)))
        hard_cap_drop = bool(cap_drop >= 0.35 and int(hard_cmp.get("num_tasks", 0)) >= 2)

        if hard_lc_suspect:
            pct = f"{lc_rel:.1%}" if lc_rel is not None else "显著"
            msg_zh = f"长上下文的计数与基准偏差 {pct}，请排查模板、计费规则及长文本动态分流。"
            red_flags.append(msg_zh)
        if hard_cap_drop:
            red_flags.append(
                f"难题得分下降 {cap_drop:.0%}（目标 {t_avg:.0%}，基准 {r_avg:.0%}），建议分时复测。"
            )

        if hard_lc_severe or (hard_cap_drop and cap_drop >= 0.50):
            h_status = "fail"
            h_zh = f"高难度防分流检验不通过（目标 {t_avg:.0%}，基准 {r_avg:.0%}，存在明显降级/分流嫌疑）。"
            h_en = f"Hard anti-routing check failed (target {t_avg:.0%} vs reference {r_avg:.0%})."
        elif hard_lc_suspect or hard_cap_drop or h_sim < 0.70:
            h_status = "warn"
            h_zh = f"高难度题存在差异（目标 {t_avg:.0%}，基准 {r_avg:.0%}，相似度 {h_sim:.0%}）。"
            h_en = f"Hard probe variance detected (target {t_avg:.0%} vs reference {r_avg:.0%})."
        else:
            h_status = "pass"
            h_zh = f"可比难题得分接近（目标 {t_avg:.0%}，基准 {r_avg:.0%}）。"
            h_en = f"Similar scores on comparable tasks (target {t_avg:.0%} vs reference {r_avg:.0%})."

        layers.append(
            LayerScore(
                name="hard_probes",
                available=True,
                score=h_sim,
                distance=round(1.0 - h_sim, 4),
                weight=round(weights["hard_probes"], 3),
                status=h_status,
                summary_zh=h_zh,
                summary_en=h_en,
                details={k: v for k, v in hard_cmp.items() if k != "per_task"},
            )
        )
    elif hard_cmp is not None:
        mismatch = hard_cmp.get("scoring_mismatch")
        layers.append(
            LayerScore(
                name="hard_probes",
                available=False,
                weight=0.0,
                status="skipped",
                summary_zh="难题评分规则版本不同，已跳过。" if mismatch else "难题比较至少需要 2 道共同完成的题。",
                summary_en="Different scoring versions. Skipped." if mismatch else "Need two or more shared, completed hard tasks.",
                details={k: v for k, v in hard_cmp.items() if k not in {"distance", "similarity", "per_task"}},
            )
        )

    if hard_cmp:
        t_skips = hard_cmp.get("target_excluded", {})
        r_skips = hard_cmp.get("ref_excluded", {})
        if t_skips or r_skips:
            clipped = sum(reason == "truncated" for reason in (*t_skips.values(), *r_skips.values()))
            layers[-1].summary_zh += f" 已排除目标 {len(t_skips)} 条、基准 {len(r_skips)} 条，其中截断 {clipped} 条。"
            layers[-1].summary_en += f" Excluded {len(t_skips)} target and {len(r_skips)} reference replies, including {clipped} truncated."

    # Layer 5 reuses short answers. Its evidence is descriptive, not independent.
    tail_suspect = False
    if has_tail and api_tail_cmp is not None:
        t_sim = float(api_tail_cmp["similarity"])
        k_tail = int(api_tail_cmp["tail_count"])
        n_tot = int(api_tail_cmp["total_responses"])
        tau99 = float(api_tail_cmp["tail_threshold_99"])
        tail_suspect = bool(api_tail_cmp.get("partial_substitution_suspect"))
        t_status = "warn" if tail_suspect else "pass"
        t_zh = f"低频回答 {k_tail}/{n_tot}，置换参考值 τ₉₉={tau99:.1f}。与短答分布共用样本，无法推算换模比例。"
        t_en = f"Tail count {k_tail}/{n_tot}, permutation τ₉₉={tau99:.1f}. This reuses short answers and cannot measure a substitution rate."
        if tail_suspect:
            red_flags.append(f"低频回答偏多，建议复测。{t_zh}")
        layers.append(
            LayerScore(
                name="api_tail",
                available=True,
                score=t_sim,
                distance=round(1.0 - t_sim, 4),
                weight=round(weights["api_tail"], 3),
                status=t_status,
                summary_zh=t_zh,
                summary_en=t_en,
                details=dict(api_tail_cmp),
            )
        )

    composite_sim = sum(layer.score * layer.weight for layer in layers if layer.available)
    composite_sim = round(float(max(0.0, min(1.0, composite_sim))), 4)

    # Deduplicate red flags while keeping order
    dedup_flags: list[str] = []
    for f in red_flags:
        if f not in dedup_flags:
            dedup_flags.append(f)

    # Missing IDs, aliases, protocol fields and self-reports are not identity tests.
    # Preserve historical verdict codes for clients, with narrower interpretations.
    strong_short = st_status in ("warn", "fail") and tok_status == "fail"
    strong_long = hard_lc_severe and hard_cap_drop
    strong_extreme_st = bool(
        st_status == "fail"
        and int(st_cmp.get("num_probes", 0)) >= 12
        and float(st_cmp.get("excess_jsd", 0.0)) >= 0.45
        and float(st_cmp.get("z_score", 0.0)) >= 8.0
        and (st_cmp.get("permutation_p") is None or float(st_cmp["permutation_p"]) <= 0.002)
    )
    strong_corroborated = bool(
        st_status == "fail"
        and (
            (style_cmp.get("available") and float(style_cmp["similarity"]) < 0.45)
            or hard_cap_drop
            or hard_lc_severe
        )
    )
    if st_status == "skipped":
        verdict: Verdict = "INCONCLUSIVE"
        confidence = 0.0
        summary_zh = "有效短答不足，无法核验。至少需要 6 道共同题、30 对有效回答、60% 覆盖率及足够的回答多样性。"
        summary_en = "Inconclusive. Need 6 shared prompts, 30 paired usable answers, 60% coverage and diverse answers."
        if st_cmp.get("template_suspect"):
            summary_zh = "多题重复出现服务状态或模板回复，无法核验。请确认两端都能正常作答后复测。"
            summary_en = "Repeated service messages or templates prevented verification. Check both endpoints and retry."
        elif st_cmp.get("constrained_answers_ok") is False:
            summary_zh = "两端没有可比较的整数题或限定选项题，仅凭开放式回答无法核验。"
            summary_en = "No usable shared integer or fixed-choice prompts. Open-ended replies alone are insufficient."
    elif sampling_mismatch:
        verdict = "INCONCLUSIVE"
        confidence = 0.0
        summary_zh = "两端采用的采样或推理设置不同。请先对齐设置再复测，暂不能区分配置差异和换模。"
        summary_en = "Sampling or reasoning settings differ. Align settings and repeat before attributing any drift."
    elif unstable_ref:
        verdict = "INCONCLUSIVE"
        confidence = 0.0
        summary_zh = "官方对照短答在本轮前后半段出现明显偏移，请更换时段复测。"
        summary_en = "Reference answers drifted within this scan. Repeat later."
        if reference_burst:
            summary_zh = "官方对照在部分连续短答中集中出现少见回答，无法可靠核验，请分时复测。"
            summary_en = "Rare reference answers clustered within the scan. Inconclusive. Repeat later."
    elif followup_failed:
        verdict = "INCONCLUSIVE"
        confidence = 0.0
        _, why_zh, why_en = followup_failure(followup)
        summary_zh = f"首轮结果接近报警线。追加复测时，{why_zh}，本次无法判定。"
        summary_en = f"The initial result was borderline. {why_en} during confirmation. Inconclusive."
    elif strong_short or strong_long or strong_extreme_st or strong_corroborated:
        verdict = "FAKE_SPOOFED"
        confidence = min(99.0, 84.0 + (1.0 - composite_sim) * 20.0)
        if strong_short:
            summary_zh = "短答分布和分词计数均偏离基准，疑似换模。请核对版本、模板与采样设置后复测。"
            summary_en = "Both short answers and token counts differ. Possible substitution. Check versions, templates and decoding before repeating."
        elif strong_long:
            summary_zh = "长文本计数偏差且难题得分下降，疑似分流。请用不同长度的请求复测。"
            summary_en = "Long-context counts and task scores differ. Repeat with varied lengths to check for routing changes."
        else:
            summary_zh = "即使分词计数一致或缺失，短答分布出现极端偏离或已有多层交叉印证异常，疑似同词表换模。请核对版本与采样设置后复测。"
            summary_en = "Extreme short-answer divergence or corroborated multi-layer failure suggests substitution even with matching/missing token counts."
    elif (
        time_alert or burst_alert or routing_alert or st_status != "pass" or tok_status in ("warn", "fail") or hard_lc_suspect
        or hard_cap_drop or tail_suspect or protocol_dna.mixed_backend_suspect
        or (style_cmp.get("available") and float(style_cmp["similarity"]) < 0.45)
    ):
        verdict = "SUSPICIOUS_MODIFIED"
        confidence = min(85.0, 58.0 + (1.0 - composite_sim) * 28.0)
        summary_zh = "部分测量与基准有差异。模型版本、采样设置、系统提示词或混合路由都可能导致偏移。"
        summary_en = "Some measurements differ. Check model revision, decoding, system prompts and routing."
        if burst_alert:
            summary_zh = "中转端少见回答集中出现。缓存、临时配置变化或短时分流都可能导致这种现象，建议分时复测。"
            summary_en = "Rare relay answers clustered within the scan. Check caching, settings and temporary routing changes. Repeat later."
        elif pool_alert:
            summary_zh = "合并历史与当前直连回答后，中转端少见回答偏多。历史版本变化也可能引起偏差，建议使用新基准分时复测。"
            summary_en = "The relay produced excess rare answers against pooled controls. Historical drift could explain this. Repeat with a fresh reference."
        elif joint_only:
            summary_zh = "短答方向和少见回答的联合检查提示偏移。请核对模型版本、提示词和采样设置后复测。无法据此确认换模或估算分流比例。"
            summary_en = "The joint check of directional drift and rare answers suggests a shift. Check revision, prompts and sampling settings before retesting. This cannot confirm substitution or estimate a routing fraction."
        elif supplement.get("suspect") and not routing.get("suspect"):
            summary_zh = "补充检查发现中转端的少见回答偏多。可能存在分流，也可能与模型版本、提示词或采样设置有关，建议分时复测。"
            summary_en = "The supplemental check found excess rare answers. Check versions, prompts and sampling settings, then repeat at a different time."
        elif routing_alert:
            summary_zh = "短答出现与混合路由相符的偏移。模型版本、系统提示词和采样设置也会影响结果，建议分时复测。"
            summary_en = "The drift is compatible with mixed routing. Check revisions, prompts and decoding, then repeat later."
    elif split and not split["sufficient_data"]:
        verdict, confidence = "INCONCLUSIVE", 0.0
        summary_zh = "至少一个时段的有效短答不足，无法比较两个时段。请检查接口状态后复测。"
        summary_en = "At least one window lacks usable short answers. Check both endpoints before repeating."
    # Insufficient task coverage blocks a clean result. Independent alerts above still apply.
    elif any(layer.details.get("insufficient_tasks") for layer in layers):
        verdict, confidence = "INCONCLUSIVE", 0.0
        summary_zh = "行为题或难题缺少足够的完整回答，无法排查这类请求是否被分流。请检查输出上限和接口状态后复测。"
        summary_en = "Too few complete behavioral or hard replies to check task-specific routing. Check output limits and service availability, then repeat."
    else:
        verdict = "VERIFIED_GENUINE"
        confidence = min(97.0, 72.0 + composite_sim * 25.0)
        summary_zh = "本批探针未检出明显差异。结果仅适用于本次配置和样本，无法证明底层模型身份或其他请求的路由。"
        summary_en = "No substantial difference detected in this sample. Model identity and routing of other requests remain unverified."
        if tok_status == "skipped" or int(st_cmp.get("paired_answers", 0)) < 150:
            summary_zh += " 提示：当前缺少分词计数或样本量偏小，无法排除低比例掺假（如 25% 混合路由），建议启用 deep 深度并确认接口返回 usage。"
            summary_en += " Note: without token-usage counts or larger sample size (deep), low-rate mixed routing (e.g., 25%) may go undetected."

        if (
            not style_cmp.get("available") or not has_hard
            or (hard_cmp and (hard_cmp.get("target_excluded") or hard_cmp.get("ref_excluded")))
            or style_cmp.get("shared_tasks", 0) < len(style_cmp.get("checks", []))
        ):
            summary_zh += " 部分行为题或难题无法比较，结论仅覆盖可比样本。"
            summary_en += " Some behavioral or hard tasks could not be compared. This result covers comparable samples only."

    return verdict, round(float(confidence), 1), composite_sim, layers, dedup_flags, summary_zh, summary_en


def select_references(
    candidates: list[FingerprintProfile], *, probe_pack_version: str, simulated: bool
) -> list[FingerprintProfile]:
    """Choose one reference per family and ID without looking at the target answers."""
    selected: dict[tuple[str, str], FingerprintProfile] = {}

    def priority(p: FingerprintProfile) -> tuple[bool, int, int, str, str]:
        sizes = [sum(d.counts.values()) for d in p.single_token.values()]
        # A known task shortfall must not displace a usable baseline just by being newer.
        return not task_coverage(p)["limited"], sum(n >= 3 for n in sizes), sum(sizes), p.created_at, p.profile_id

    for cand in candidates:
        if cand.probe_pack_version != probe_pack_version or cand.schema_version != "1.0":
            continue
        if simulated != (cand.provider == "mock" or cand.source == "demo"):
            continue
        if cand.protocol_dna.mixed_backend_suspect or cand.protocol_dna.constant_template_suspect or not cand.model_id.strip():
            continue
        key = (cand.family, cand.model_id.strip().casefold())
        if key not in selected or priority(cand) > priority(selected[key]):
            selected[key] = cand
    return list(selected.values())


def _relative_weights(similarities: list[float], temperature: float) -> list[float | None]:
    """For legacy JSON readers only. Never interpret these as correctness probabilities."""
    if len(similarities) < 2:
        return [None] * len(similarities)
    logits = np.array(similarities) / max(temperature, 0.05)
    weights = np.exp(logits - logits.max())
    return [round(float(x), 4) for x in weights / weights.sum()]


def sampling_settings_differ(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return True if two profiles recorded conflicting decoding/reasoning settings."""
    return any(
        left[key] != right[key]
        for key in ("supports_temperature", "reasoning_effort")
        if key in left and key in right
    )


# Empirical abstention threshold, not an identity probability.
MIN_ID_PAIRS = 100
ID_MARGIN = 0.30
ID_RECHECK_MARGIN = 0.20
FAMILY_OVERLAP = 0.50


def _answer_overlap(
    target: dict[str, SingleTokenDistribution],
    reference: dict[str, SingleTokenDistribution],
    paired_by_probe: dict[str, int],
) -> float | None:
    """Mean empirical overlap on the prompts used for the short-answer test."""
    if not paired_by_probe:
        return None
    overlaps = []
    for key in paired_by_probe:
        a, b = target[key].counts, reference[key].counts
        n, m = sum(a.values()), sum(b.values())
        # Compute the shared mass before division. Each prompt gets one vote.
        overlap = sum(min(a[v] * m, b[v] * n) for v in a.keys() & b.keys())
        overlaps.append(overlap / (n * m))
    return math.fsum(overlaps) / len(overlaps)


def _family_evidence(
    target: dict[str, SingleTokenDistribution],
    reference: dict[str, SingleTokenDistribution],
    paired_by_probe: dict[str, int],
) -> dict[str, float | None]:
    """Measure unequal response availability and persistent distribution differences."""
    differences, variances, weights = [], [], []
    effects = []
    for key in target.keys() & reference.keys():
        left, right = target[key], reference[key]
        a, b = left.counts, right.counts
        x, y = sum(a.values()), sum(b.values())
        n = max(left.total_trials, x + left.error_count)
        m = max(right.total_trials, y + right.error_count)
        if min(n, m) <= 0:
            continue

        # Include even unanswered questions. Under a within-question shuffle
        # of valid/invalid attempts, the valid count is hypergeometric.
        total = n + m
        valid = x + y
        differences.append((x * m - y * n) / total)
        weights.append(n * m / total)
        variances.append(n * m * valid * (total - valid) / (total**2 * (total - 1)))
        if key not in paired_by_probe:
            continue

        # Estimate squared L2 distance without counting a draw paired with
        # itself. Negative estimates can occur and must not be clipped.
        within_a = sum(v * (v - 1) for v in a.values()) / (x * (x - 1))
        within_b = sum(v * (v - 1) for v in b.values()) / (y * (y - 1))
        across = sum(a[k] * b[k] for k in a.keys() & b.keys()) / (x * y)
        effects.append(within_a + within_b - 2 * across)

    difference = abs(math.fsum(differences))
    variance = math.fsum(variances)
    # Removing the largest estimated shift gives the smallest leave-one-out mean.
    trimmed = None
    if len(effects) > 1:
        effects.remove(max(effects))
        trimmed = math.fsum(effects) / len(effects)
    return {
        "valid_rate_gap": difference / math.fsum(weights) if weights else None,
        "valid_rate_z": difference / math.sqrt(variance) if variance else 0.0,
        "trimmed_l2_squared": trimmed,
    }


def _family_concern(match: IdentificationMatch, margin: float) -> str | None:
    """Screen the leading reference. These are empirical gates, not probabilities."""
    if (
        match.valid_rate_gap is not None and match.valid_rate_gap >= 0.10
        and match.valid_rate_z is not None and match.valid_rate_z >= 4.0
    ):
        return "valid_rate_mismatch"
    persistent = match.trimmed_l2_squared is not None and match.trimmed_l2_squared >= 0.025
    if (
        margin < 0.25 and match.permutation_p is not None and match.permutation_p < 0.05
        and match.answer_overlap is not None and (match.answer_overlap < 0.65 or persistent)
    ):
        return "weak_family_evidence"
    return None


def _comparable_prompts(top: IdentificationMatch, rival: IdentificationMatch) -> bool:
    """Require evidence from common questions, not just two separate totals."""
    a, b = top.paired_by_probe, rival.paired_by_probe
    if a is None or b is None:
        # Older external callers supplied aggregate scores only. Never mix
        # a legacy summary with a fresh match that has per-prompt counts.
        return a is None and b is None
    for match, counts in ((top, a), (rival, b)):
        if (
            match.answer_overlap is None
            or len(counts) != match.shared_probes or sum(counts.values()) != match.paired_answers
            or any(n < 3 for n in counts.values())
        ):
            return False
    shared = a.keys() & b.keys()
    return (
        len(shared) >= max(6, 0.6 * max(len(a), len(b)))
        and sum(min(a[key], b[key]) for key in shared) >= 30
    )


def _stable_sibling_contrast(top: IdentificationMatch, rival: IdentificationMatch) -> bool:
    """Compare raw short-answer distances after removing any one prompt.

    Only a supplement to the normal compatibility, label and sampling checks.
    The permutation tests use the full panel. We do not run another test or
    treat the overlapping subsets as independent observations.
    """
    a, b = top.paired_by_probe, rival.paired_by_probe
    if (
        not a or not b or a.keys() != b.keys() or len(a) < 18
        or top.answer_overlap is None or top.answer_overlap < 0.75
        or top.permutation_p is None or top.permutation_p < 0.75
        or rival.permutation_p is None or not 0 < rival.permutation_p <= 0.005
    ):
        return False
    pairs = [min(a[k], b[k]) for k in a]
    if min(pairs) < 6 or sum(pairs) < 150:
        return False

    def distances(match: IdentificationMatch) -> list[int] | None:
        values = match.jsd_by_probe
        if not values or values.keys() != a.keys() or any(
            not 0 <= v <= 1 for v in values.values()
        ):
            return None
        # Use integer units for ties. Per-prompt and overall means are each
        # rounded once, so their reported means may differ by one unit.
        units = [round(values[k] * 10000) for k in a]
        if abs(sum(units) - len(a) * round(match.jsd_distance * 10000)) > len(a):
            return None
        return units

    left, right = distances(top), distances(rival)
    if left is None or right is None:
        return False
    top_sum, rival_sum = sum(left), sum(right)
    # Require both a twofold difference and an absolute gap of 0.04.
    # The second condition excludes tiny distances and zero/zero ties.
    min_gap = 400 * (len(a) - 1)
    for top_value, rival_value in zip(left, right, strict=True):
        remaining = top_sum - top_value
        if rival_sum - rival_value < max(2 * remaining, remaining + min_gap):
            return False
    return True


def _match_order(match: IdentificationMatch) -> tuple[float, float, str, str]:
    return -match.composite_similarity, match.jsd_distance, match.family, match.model_id


def registry_permutations(query: FingerprintProfile, reference: FingerprintProfile) -> int:
    """Choose precision before inspecting answers. Keep external benchmarks reproducible."""
    if (
        query.provider != "mock" and query.source != "demo"
        and reference.provider != "mock" and reference.source != "demo"
        and len(PROBE_BY_ID.keys() & query.single_token.keys() & reference.single_token.keys()) >= 18
    ):
        return 9999
    return 999


def _reference_gap(query: FingerprintProfile, ref: FingerprintProfile, tok: dict, sty: dict, hard: dict):
    if not coded(ref):
        return None
    # Use the same complete record as the signed snapshot. Explicit None is
    # valid for a provider without a reasoning knob, absence is not.
    settings = query.sampling_settings
    if (
        not valid_output_controls(settings)
        or type(settings.get("supports_temperature")) is not bool
        or "reasoning_effort" not in settings
        or settings["reasoning_effort"] not in (None, "none", "minimal", "low", "medium", "high", "xhigh")
    ):
        return "settings"
    if any(
        settings[k] != ref.sampling_settings.get(k)
        for k in ("api_mode", "token_param", "min_tokens_single")
    ):
        return "controls"
    baseline = query.tokenizer.baseline_prompt_tokens
    if (
        type(baseline) is not int or baseline <= 0
        or tok.get("num_probes", 0) < 10 or _tokenizer_status(tok) != "pass"
        or not all(c["match"] and type(c["target_delta"]) is int for c in tok["comparisons"])
    ):
        return "tokenizer"
    if (
        sty["shared_tasks"] < MIN_BEHAVIOR or not hard["available"]
        or not task_coverage(query)["sufficient"] or not task_coverage(ref)["sufficient"]
    ):
        return "tasks"
    return None


def rank_candidate_models(
    target_profile: FingerprintProfile,
    candidates: list[FingerprintProfile],
    temperature: float = 0.14,
) -> tuple[list[dict[str, Any]], list[IdentificationMatch]]:
    """Rank by best similarity per ID and per family, independently of enrollment count."""
    if target_profile.protocol_dna.constant_template_suspect:
        return [], []
    references = select_references(
        candidates,
        probe_pack_version=target_profile.probe_pack_version,
        simulated=target_profile.provider == "mock" or target_profile.source == "demo",
    )
    # A sparse or disjoint conflicting enrollment can disappear when
    # matches are filtered for quality. Preserve conflicts across that step.
    assignments: dict[str, set[str]] = {}
    for cand in references:
        if cand.family != "unknown":
            assignments.setdefault(cand.model_id.strip().casefold(), set()).add(cand.family)

    matches: list[IdentificationMatch] = []
    for cand in references:
        if cand.family == "unknown":
            continue
        cand = align(cand, target_profile)
        st = compare_single_token_profiles(
            target_profile.single_token, cand.single_token,
            n_permutations=registry_permutations(target_profile, cand),
        )
        if not st["available"]:
            continue
        tok = compare_tokenizer_profiles(target_profile.tokenizer, cand.tokenizer)
        sty = compare_stylometry_profiles(target_profile.stylometry, cand.stylometry)
        hard = compare_hard_probe_profiles(target_profile.hard_probes, cand.hard_probes)
        sm_mismatch = sampling_settings_differ(target_profile.sampling_settings, cand.sampling_settings)
        layers = [(0.42, st)]
        if _tokenizer_status(tok) != "skipped":
            layers.append((0.25, tok))
        if hard["available"]:
            layers.append((0.20, hard))
        if sty["available"]:
            layers.append((0.13, sty))
        sim = sum(w * layer["similarity"] for w, layer in layers) / sum(w for w, _ in layers)
        paired_by_probe = {
            row["probe_id"]: min(row["target_trials"], row["ref_trials"])
            for row in st["per_probe"]
        }
        matches.append(IdentificationMatch(
            profile_id=cand.profile_id,
            family=cand.family,
            model_id=cand.model_id,
            display_name=cand.display_name,
            composite_similarity=round(sim, 4),
            jsd_distance=st["mean_jsd"],
            tokenizer_distance=tok["distance"] if _tokenizer_status(tok) != "skipped" else None,
            stylometry_distance=sty["distance"] if sty["available"] else None,
            shared_probes=st["num_probes"],
            paired_answers=st["paired_answers"],
            permutation_p=st["permutation_p"],
            paired_by_probe=paired_by_probe,
            jsd_by_probe={row["probe_id"]: row["jsd"] for row in st["per_probe"]},
            **_family_evidence(target_profile.single_token, cand.single_token, paired_by_probe),
            answer_overlap=_answer_overlap(
                target_profile.single_token, cand.single_token, paired_by_probe
            ),
            conflicting_model_id=len(assignments[cand.model_id.strip().casefold()]) > 1,
            sufficient_data=_sufficient_answers(st),
            sampling_mismatch=sm_mismatch,
            reference_gap=_reference_gap(target_profile, cand, tok, sty, hard),
            compatible=(
                not sm_mismatch
                and _distribution_status(st) == "pass"
                and _tokenizer_status(tok) != "fail"
                and not hard["long_context_routing_suspect"]
            ),
        ))

    # A nearly empty reference must never outrank a well sampled alternative.
    usable = [m for m in matches if m.sufficient_data]
    matches = usable or matches
    matches.sort(key=_match_order)
    best: dict[str, float] = {}
    weights = _relative_weights([m.composite_similarity for m in matches], temperature)
    for match, weight in zip(matches, weights, strict=True):
        match.posterior_prob = weight
        best.setdefault(match.family, match.composite_similarity)

    families = []
    for fam, weight in zip(best, _relative_weights(list(best.values()), temperature), strict=True):
        labels = FAMILY_LABELS.get(fam, {"zh": fam, "en": fam})
        families.append({
            "family": fam,
            "label_zh": labels["zh"],
            "label_en": labels["en"],
            "probability": weight,  # legacy relative weight
            "best_similarity": best[fam],
        })
    return families, matches


def assess_identification(
    matches: list[IdentificationMatch],
    *,
    mixed_backend: bool = False,
    distribution_shift: bool = False,
    sampling_mismatch: bool = False,
    recheck_siblings: bool = False,
) -> IdentificationDecision:
    """Abstain on incomplete, weak, ambiguous, conflicting or mixed observations.

    Floors and margins are conservative operating heuristics, not calibrated
    probabilities. A model candidate requires a distinct same-family alternative.
    """
    valid = [m for m in matches if m.sufficient_data]
    result = IdentificationDecision(recheck_siblings=recheck_siblings is True)

    def explain(reason: str, zh: str, en: str) -> IdentificationDecision:
        result.reason, result.summary_zh, result.summary_en = reason, zh, en
        return result

    if not valid:
        return explain(
            "insufficient_data", "没有足够的共同短答样本，暂无法识别家族。",
            "Insufficient shared short answers to identify a family.",
        )
    if any(
        not m.model_id.strip() or m.family not in FAMILY_LABELS or m.family == "unknown"
        or not 0 <= m.composite_similarity <= 1 or not 0 <= m.jsd_distance <= 1
        or type(m.shared_probes) is not int or type(m.paired_answers) is not int
        or m.shared_probes < 6 or m.paired_answers < max(30, 3 * m.shared_probes)
        or (m.answer_overlap is not None and not 0 <= m.answer_overlap <= 1)
        or (m.valid_rate_gap is None) != (m.valid_rate_z is None)
        or (m.valid_rate_gap is not None and not 0 <= m.valid_rate_gap <= 1)
        or (m.valid_rate_z is not None and (not math.isfinite(m.valid_rate_z) or m.valid_rate_z < 0))
        or (m.trimmed_l2_squared is not None and not -2 <= m.trimmed_l2_squared <= 2)
        for m in valid
    ):
        return explain(
            "invalid_evidence", "候选标签、分数或样本数无效，暂不归因。",
            "Invalid labels, scores or sample counts. No attribution.",
        )
    valid.sort(key=_match_order)
    unique: dict[tuple[str, str], IdentificationMatch] = {}
    for m in valid:
        unique.setdefault((m.family, m.model_id.strip().casefold()), m)
    valid = list(unique.values())
    result.compared_families = len({m.family for m in valid})
    result.compared_models = len(valid)

    if mixed_backend:
        return explain(
            "unstable_counts", "相同输入的计数不稳定，暂不归因到单一家族。",
            "Variable token counts for identical inputs. No single-family attribution.",
        )
    top = valid[0]
    if top.reference_gap == "settings":
        return explain(
            "missing_settings", "采样设置缺失或无效，无法与签名基准可靠比较，暂不归因。",
            "Invalid or incomplete decoding settings for a signed comparison. Attribution withheld.",
        )
    if sampling_mismatch or top.sampling_mismatch:
        return explain(
            "sampling_mismatch", "采样或推理设置不一致，暂不归因模型身份。",
            "Sampling or reasoning settings differ. No identity attribution.",
        )
    if distribution_shift:
        return explain(
            "distribution_shift", "本轮短答出现异常偏移，先复测再归因到单一家族。",
            "Short answers shifted. Retest before attributing a single family.",
        )
    id_families: dict[str, set[str]] = {}
    for m in matches:
        key = m.model_id.strip().casefold()
        if key:
            id_families.setdefault(key, set()).add(m.family)

    def conflict(m: IdentificationMatch) -> bool:
        return m.conflicting_model_id or len(id_families[m.model_id.strip().casefold()]) > 1

    if conflict(top):
        return explain(
            "conflicting_model_id", "同一模型 ID 在库内归属多个家族，请先核对标签。暂不指定家族或型号。",
            "Conflicting families share the same model ID in the registry. Abstaining.",
        )

    # A mismatch or conflicting ID can never serve as negative evidence
    # that would turn the absence of a valid contrast into a positive call.
    def comparable(rival: IdentificationMatch) -> bool:
        return (
            not rival.sampling_mismatch and not conflict(rival)
            and _comparable_prompts(top, rival)
        )

    other = next((m for m in valid[1:] if m.family != top.family), None)
    if other is None:
        return explain(
            "single_family", "仅有一个可比较家族，缺少其他家族对照。请补充参考指纹。",
            "Only one comparable family. Enroll references from other families.",
        )
    if not comparable(other):
        return explain(
            "incomparable_family", "最接近的其他家族缺少可比证据，请核对题组、采样设置和标签。",
            "The nearest other family is not comparable. Check prompts, sampling and labels.",
        )
    result.family_margin = round(top.composite_similarity - other.composite_similarity, 4)
    if not top.compatible or top.composite_similarity < 0.75:
        return explain(
            "weak_match", "最接近的参考仍有明显差异，目标可能不在库中。",
            "Even the nearest reference differs. The target may be outside the registry.",
        )
    if top.answer_overlap is not None and top.answer_overlap < FAMILY_OVERLAP:
        return explain(
            "low_answer_overlap",
            f"目标与首位候选逐题回答分布的平均重合度不足 {FAMILY_OVERLAP:.0%}，暂不指定家族。",
            f"Mean answer overlap with the nearest candidate is below {FAMILY_OVERLAP:.0%}. "
            "No family assigned.",
        )
    if result.family_margin < 0.08 or any(m.compatible and m.family != top.family for m in valid):
        return explain(
            "ambiguous_family", "多个家族难以区分，暂不指定家族。",
            "Competing families cannot be distinguished with this sample.",
        )

    concern = _family_concern(top, result.family_margin)
    if concern:
        # First look for a distinct, compatible version that independently
        # meets the family checks. Never replace the leader or promote an ID.
        for support in valid[1:]:
            gap = round(support.composite_similarity - other.composite_similarity, 4)
            if (
                support.family == top.family and support.compatible
                and support.composite_similarity >= 0.75 and gap >= 0.08
                and support.answer_overlap is not None and support.answer_overlap >= FAMILY_OVERLAP
                and support.valid_rate_gap is not None and support.trimmed_l2_squared is not None
                and support.permutation_p is not None and 0 < support.permutation_p <= 1
                and comparable(support) and _comparable_prompts(support, other)
                and not _family_concern(support, gap)
            ):
                result.family, result.level = top.family, "family"
                label = FAMILY_LABELS[top.family]
                return explain(
                    "family_only_support",
                    f"首位参考的证据不足，另一个同族版本提供了佐证。仅给出家族候选 {label['zh']}。",
                    f"Another version supports {label['en']} despite weak evidence for the leader. Family only.",
                )
        if concern == "valid_rate_mismatch":
            gap = 100 * top.valid_rate_gap
            zh = f"共同题的有效回答率相差 {gap:.1f} 个百分点。"
            en = f"Valid answer rates on shared prompts differ by {gap:.1f} percentage points. "
            # Missing attempts can be random. Preserve a strong family lead
            # when the valid answers show no shift, but never assign an ID.
            if (
                result.family_margin >= 0.25 and top.permutation_p is not None
                and 0.05 <= top.permutation_p <= 1.0
            ):
                result.family, result.level = top.family, "family"
                label = FAMILY_LABELS[top.family]
                return explain(
                    "family_only_rate_gap",
                    zh + f"缺答可能影响排名，仅保留家族候选 {label['zh']}。请排查失败原因后复测。",
                    en + f"Missing answers may bias the ranking. Only the {label['en']} family is suggested. "
                    "Check failures and retest.",
                )
            return explain(
                concern,
                zh + "缺答可能影响排名，暂不指定家族或型号。请检查采样失败和拒答后复测。",
                en + "Missing answers may bias the ranking. Check failures and refusals before retrying. No family or ID assigned.",
            )
        return explain(
            concern,
            "短答分布出现偏移，首位参考对其他家族的优势有限。目标可能未入库，暂不指定家族或型号。",
            "Short answers shifted and the lead over other families is limited. "
            "The target may be absent. No family or ID assigned.",
        )

    result.family, result.level = top.family, "family"
    label = FAMILY_LABELS[top.family]
    prefix_zh = f"候选家族为 {label['zh']}。"
    prefix_en = f"Candidate family is {label['en']}. "
    sibling = next((m for m in valid[1:] if m.family == top.family), None)
    if sibling is None:
        return explain(
            "no_sibling", prefix_zh + "缺少同家族其他版本的对照，无法区分具体 ID。",
            prefix_en + "No other version in this family is available for comparison.",
        )
    if not comparable(sibling):
        return explain(
            "incomparable_sibling", prefix_zh + "最近的同族版本缺少可比证据，无法区分具体 ID。",
            prefix_en + "The nearest sibling lacks comparable evidence for a version decision.",
        )
    result.model_margin = round(top.composite_similarity - sibling.composite_similarity, 4)
    if top.reference_gap:
        if top.reference_gap == "controls":
            return explain(
                "incomparable_controls", prefix_zh + "协议或短答输出上限与签名基准不同，暂不指定型号。",
                prefix_en + "Protocol or short-answer limit differs from the signed reference. No model ID assigned.",
            )
        if top.reference_gap == "tokenizer":
            return explain(
                "insufficient_tokenizer", prefix_zh + "需要有效分词基线、至少 10 项共同计数且全部一致，暂不指定型号。",
                prefix_en + "Need a valid baseline and at least ten shared token counts, all matching. No model ID assigned.",
            )
        return explain(
            "insufficient_tasks", prefix_zh + "行为题或难题的记录不完整或有效题数不足，暂不指定型号。",
            prefix_en + "Insufficient complete tasks for a signed model ID comparison.",
        )
    if (
        top.composite_similarity < 0.88
        or any(m.compatible for m in valid[1:]) or top.paired_answers < MIN_ID_PAIRS
        or top.permutation_p is None
        or not math.isfinite(top.permutation_p)
        or not (0.05 <= top.permutation_p <= 1.0)
    ):
        return explain(
            "ambiguous_model", prefix_zh + "现有证据不足以区分同家族版本。",
            prefix_en + "Insufficient evidence to distinguish versions in this family.",
        )
    if result.recheck_siblings and ID_RECHECK_MARGIN <= result.model_margin < ID_MARGIN:
        close = [
            m for m in valid[1:] if m.family == top.family
            and round(top.composite_similarity - m.composite_similarity, 4) < ID_MARGIN
        ]
        if all(comparable(m) and _stable_sibling_contrast(top, m) for m in close):
            result.level, result.model_id = "model_candidate", top.model_id
            return explain(
                "leave_one_out_candidate",
                prefix_zh + f"实验性逐题复核给出型号候选。与最近同族版本的分差为 {result.model_margin:.4f}。"
                f"逐一去掉任意一道题后，短答分布仍更接近 `{top.model_id}`。"
                "真实版本未入库时容易误认相近版本。",
                prefix_en + f"Experimental prompt recheck. The closest sibling trails by {result.model_margin:.4f}. "
                f"Short answers remain closer to `{top.model_id}` after dropping any one prompt. "
                "A missing revision can be mistaken for a similar one.",
            )
    if result.model_margin < ID_MARGIN:
        return explain(
            "narrow_model_margin",
            prefix_zh + f"与最近同族版本的相似度差为 {result.model_margin:.4f}，"
            f"低于 {ID_MARGIN:.2f}，仅给出家族候选。真实版本也可能未入库。",
            prefix_en + f"The similarity gap to the closest sibling is {result.model_margin:.4f}, "
            f"below {ID_MARGIN:.2f}. The actual version may be absent. Family only.",
        )
    result.level, result.model_id = "model_candidate", top.model_id
    return explain(
        "distinct_candidate", prefix_zh + f"库内最接近的模型 ID 为 `{top.model_id}`，仍需独立核验版本。",
        prefix_en + f"Closest enrolled ID is `{top.model_id}`. Verify the revision independently.",
    )


def _quality_cohort(
    profiles: list[FingerprintProfile], *, simulated: bool, builtins_only: bool
) -> tuple[list[ProbeQuality], int, int]:
    """Pick a common sampling regime by coverage alone. Never use live answers."""
    assignments = defaultdict(set)
    groups = defaultdict(list)
    for profile in profiles:
        key = profile.model_id.strip().casefold()
        if (
            not key or profile.family == "unknown" or profile.schema_version != "1.0"
            or profile.probe_pack_version != PROBE_PACK_VERSION
            or simulated != (profile.source == "demo" or profile.provider == "mock")
        ):
            continue
        assignments[key].add(profile.family)
        settings = profile.sampling_settings
        # Keep unrecorded settings separate from an explicit False or None.
        temperature = settings.get("supports_temperature")
        effort = settings.get("reasoning_effort")
        if ("supports_temperature" in settings and type(temperature) is not bool) or (
            effort is not None and (not isinstance(effort, str) or not effort.strip())
        ):
            continue
        regime = (str(temperature), "reasoning_effort" in settings, effort or "")
        rows = {
            pid: row for pid, row in profile.single_token.items()
            if (not builtins_only or pid in PROBE_BY_ID)
            and usable_row(pid, row)
            and (pid not in PROBE_BY_ID or isinstance(row, CodedRow) or all(
                normalize_single_token_answer(pid, answer) == answer for answer in row.counts
            ))
        }
        if rows:
            groups[regime].append(profile.model_copy(update={"single_token": rows}))

    best: list[ProbeQuality] = []
    best_size = (0, 0, 0)
    for regime in sorted(groups):
        references = select_references(
            groups[regime], probe_pack_version=PROBE_PACK_VERSION, simulated=simulated
        )
        families = defaultdict(list)
        for item in sorted(references, key=lambda p: (p.family, p.model_id, p.profile_id)):
            if len(assignments[item.model_id.strip().casefold()]) == 1:
                if coded(item):
                    item = align(item, *references)
                families[item.family].append(item.single_token)
        scores = measure_probes(families)
        # A model with no questions in common does not count toward coverage.
        shared = {entry.probe_id for entry in scores}
        participants = [
            sum(bool(shared.intersection(answers)) for answers in models)
            for models in families.values()
        ]
        size = (sum(n > 0 for n in participants), sum(participants), len(scores))
        if size > best_size:
            best, best_size = scores, size
    return best, best_size[0], best_size[1]


def rank_probes_by_discriminative_power(profiles: list[FingerprintProfile]) -> list[tuple[str, float]]:
    """Rank by excess unseen-answer rate across families, floored at zero.

    The previous raw JSD also rewarded disjoint samples of random answers.
    This diagnostic never sets the panel of a real verification.
    """
    simulated = all(p.source == "demo" or p.provider == "mock" for p in profiles)
    scores, _, _ = _quality_cohort(profiles, simulated=simulated, builtins_only=False)
    return [(row.probe_id, round(max(0.0, row.gap), 4)) for row in scores]


def probe_quality_report(profiles: list[FingerprintProfile]) -> dict[str, Any]:
    """Return only built-in labels and aggregate statistics for local display."""
    scores, families, models = _quality_cohort(profiles, simulated=False, builtins_only=True)
    return {
        "context_size": CONTEXT_SIZE,
        "total_profiles": len(profiles),
        "families": families,
        "models": models,
        "probes": [
            {
                "probe_id": row.probe_id,
                "label_zh": PROBE_BY_ID[row.probe_id].label_zh,
                "label_en": PROBE_BY_ID[row.probe_id].label_en,
                "families": row.families,
                "models": row.models,
                "same_unseen": round(row.same_unseen, 6),
                "other_unseen": round(row.other_unseen, 6),
                "gap": round(row.gap, 6),
            }
            for row in scores
        ],
    }
