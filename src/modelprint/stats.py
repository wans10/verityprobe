"""Statistical divergence, calibration, verdict fusion, and model identification."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from modelprint.config import FAMILY_LABELS
from modelprint.models import (
    FingerprintProfile,
    HardProbeProfile,
    IdentificationMatch,
    LayerScore,
    ProtocolDNA,
    SingleTokenDistribution,
    StylometryProfile,
    TokenizerProfile,
    Verdict,
)
from modelprint.probes.single_token import PROBE_BY_ID
from modelprint.probes.tokenizer import TOKENIZER_LABELS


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
        vocab = sorted(rc.keys())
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


def compute_permutation_null_jsd(
    target_counts: dict[str, dict[str, int]],
    ref_counts: dict[str, dict[str, int]],
    n_permutations: int = 200,
    seed: int = 42,
    alpha: float = 0.01,
) -> tuple[float, float, float]:
    """Exact two-sample permutation null distribution of mean JSD under H0: P_target == P_ref."""
    rng = np.random.default_rng(seed)
    shared = [
        pid
        for pid in sorted(set(target_counts) & set(ref_counts))
        if sum(target_counts[pid].values()) > 0 and sum(ref_counts[pid].values()) > 0
    ]
    if not shared:
        return 0.0, 0.05, 0.1

    prep: list[tuple[list[str], int]] = []
    for pid in shared:
        pool: list[str] = []
        n_t = 0
        for tok, cnt in target_counts[pid].items():
            pool.extend([tok] * int(cnt))
            n_t += int(cnt)
        for tok, cnt in ref_counts[pid].items():
            pool.extend([tok] * int(cnt))
        prep.append((pool, n_t))

    sim_means = np.zeros(n_permutations, dtype=np.float64)
    for s in range(n_permutations):
        total = 0.0
        for pool, n_t in prep:
            perm = rng.permutation(len(pool))
            sim_t: dict[str, int] = {}
            sim_r: dict[str, int] = {}
            for idx in perm[:n_t]:
                tok = pool[int(idx)]
                sim_t[tok] = sim_t.get(tok, 0) + 1
            for idx in perm[n_t:]:
                tok = pool[int(idx)]
                sim_r[tok] = sim_r.get(tok, 0) + 1
            total += jensen_shannon_divergence(sim_t, sim_r, alpha=alpha)
        sim_means[s] = total / len(prep)

    mean_v = float(np.mean(sim_means))
    std_v = float(max(np.std(sim_means), 0.015))
    p95_v = float(np.percentile(sim_means, 95))
    return mean_v, std_v, p95_v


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
) -> dict[str, Any]:
    """Compare single-token output distributions between target and reference."""
    overlap_all = sorted(
        pid
        for pid in set(target) & set(reference)
        if sum(target[pid].counts.values()) > 0 and sum(reference[pid].counts.values()) > 0
    )
    # Guard against single-trial survivors after rate limiting when healthier probes exist
    shared_robust = [
        pid
        for pid in overlap_all
        if sum(target[pid].counts.values()) >= 3 and sum(reference[pid].counts.values()) >= 3
    ]
    shared_ids = shared_robust if shared_robust else overlap_all
    if not shared_ids:
        return {
            "available": False,
            "num_probes": 0,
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
                "target_top": top_t,
                "ref_top": top_r,
                "target_trials": target_trials[pid],
                "ref_trials": sum(rc.values()),
            }
        )

    per_probe.sort(key=lambda x: x["jsd"], reverse=True)
    mean_jsd = float(np.mean(jsds))

    target_counts_map = {pid: target[pid].counts for pid in shared_ids}
    null_mean, null_std, null_p95 = compute_permutation_null_jsd(
        target_counts=target_counts_map,
        ref_counts=ref_counts,
        n_permutations=200,
    )
    # Note: is_live_ab is retained for API compatibility; the exact two-sample permutation
    # null natively handles finite-sample variance on BOTH sides.
    _ = is_live_ab

    excess_jsd = mean_jsd - null_mean
    z_score = excess_jsd / max(null_std, 0.015)

    # Convert excess divergence smoothly into a [0, 1] similarity score
    clipped_excess = max(0.0, excess_jsd)
    similarity = float(max(0.0, min(1.0, math.exp(-clipped_excess / 0.24))))

    return {
        "available": True,
        "num_probes": len(shared_ids),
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
    """Compare differential tokenizer token-count deltas (immune to system prompt overhead)."""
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
    if not shared:
        return {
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
    if not target.available or not reference.available:
        return {
            "available": False,
            "num_tasks": 0,
            "target_avg_score": 0.0,
            "ref_avg_score": 0.0,
            "capability_drop": 0.0,
            "mean_score_diff": 0.0,
            "long_context_token_rel_diff": None,
            "long_context_routing_suspect": False,
            "distance": 0.0,
            "similarity": 0.5,
            "per_task": [],
        }

    shared = [pid for pid in target.results if pid in reference.results]
    if not shared:
        return {
            "available": False,
            "num_tasks": 0,
            "target_avg_score": 0.0,
            "ref_avg_score": 0.0,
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
    if target.long_context_prompt_tokens and reference.long_context_prompt_tokens:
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
    z_threshold: float = 3.0,
    n_permutations: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """API-TAIL (arXiv:2610.36801): Temperature-aligned likelihood tail audit.

    Detects stealthy partial/probabilistic model substitution while absorbing honest
    batch-level shifts (e.g., undocumented temperature, top_p, or sampling tweaks).
    """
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
        base_probs = {tok: (1.0 - p_oov) * (float(c) / n_ref) for tok, c in rc.items() if c > 0}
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

    target_counts_map = {pid: target[pid].counts for pid in shared_ids}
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
        pool: list[str] = []
        n_t = 0
        for tok, cnt in target[pid].counts.items():
            pool.extend([tok] * int(cnt))
            n_t += int(cnt)
        for tok, cnt in reference[pid].counts.items():
            pool.extend([tok] * int(cnt))
        prep.append((pid, pool, n_t))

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
        "estimated_substitution_rate": round(float(est_rate), 4),
        "partial_substitution_suspect": suspect,
        "similarity": round(float(similarity), 4),
    }


def fuse_verification_verdict(
    st_cmp: dict[str, Any],
    tok_cmp: dict[str, Any],
    style_cmp: dict[str, Any],
    protocol_dna: ProtocolDNA,
    hard_cmp: dict[str, Any] | None = None,
    api_tail_cmp: dict[str, Any] | None = None,
) -> tuple[Verdict, float, float, list[LayerScore], list[str], str, str]:
    """Fuse all available probe layers + protocol red flags into a final forensic verdict."""
    has_hard = bool(hard_cmp and hard_cmp.get("available"))
    has_tail = bool(api_tail_cmp and api_tail_cmp.get("available"))
    raw_weights = {
        "single_token": 0.42 if (st_cmp.get("available") and has_hard) else (0.55 if st_cmp.get("available") else 0.0),
        "tokenizer": 0.25 if (tok_cmp.get("available") and has_hard) else (0.30 if tok_cmp.get("available") else 0.0),
        "hard_probes": 0.20 if has_hard else 0.0,
        "stylometry": 0.13 if (style_cmp.get("available") and has_hard) else (0.15 if style_cmp.get("available") else 0.0),
        "api_tail": 0.15 if has_tail else 0.0,
    }
    w_sum = sum(raw_weights.values())
    if w_sum > 0:
        weights = {k: v / w_sum for k, v in raw_weights.items()}
    else:
        weights = {k: 0.0 for k in raw_weights}

    layers: list[LayerScore] = []
    red_flags = list(protocol_dna.red_flags)

    # Layer 1: Single-Token Distribution
    if st_cmp.get("available"):
        z = float(st_cmp["z_score"])
        ex = float(st_cmp["excess_jsd"])
        sim = float(st_cmp["similarity"])
        if z > 4.0 and ex > 0.10:
            status = "fail"
            summary_zh = f"单 Token 分布显著偏离官方基线 (JSD={st_cmp['mean_jsd']:.3f}, 超出基线 {ex:+.3f}, Z={z:.1f})。"
            summary_en = f"Single-token distribution strongly diverges (JSD={st_cmp['mean_jsd']:.3f}, excess {ex:+.3f}, Z={z:.1f})."
            red_flags.append(summary_zh)
        elif (z > 2.5 and ex > 0.05) or ex > 0.10:
            status = "warn"
            summary_zh = f"单 Token 分布存在轻中度偏移 (JSD={st_cmp['mean_jsd']:.3f}, Z={z:.1f})，可能被注入提示词、量化或为同系列变体。"
            summary_en = f"Moderate single-token drift (JSD={st_cmp['mean_jsd']:.3f}, Z={z:.1f}); possible prompt injection or sibling model."
        else:
            status = "pass"
            summary_zh = f"单 Token 分布与官方高度一致 (JSD={st_cmp['mean_jsd']:.3f}, Z={z:.1f}, 位于正常采样噪声内)。"
            summary_en = f"Single-token distribution matches reference (JSD={st_cmp['mean_jsd']:.3f}, Z={z:.1f})."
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
                summary_zh="样本不足，已跳过单 Token 分布检验。",
                summary_en="Insufficient samples; single-token layer skipped.",
            )
        )

    # Layer 2: Differential Tokenizer
    if tok_cmp.get("available"):
        rel_err = float(tok_cmp["rel_l1_error"])
        exact_ratio = float(tok_cmp["exact_match_ratio"])
        sim = float(tok_cmp["similarity"])
        exact_pct = int(round(exact_ratio * 100))
        if int(tok_cmp["num_probes"]) >= 6 and (rel_err > 0.15 or (rel_err > 0.08 and exact_ratio < 0.60)):
            status = "fail"
            summary_zh = f"差分分词器指纹不匹配 (相对误差 {rel_err:.1%}, 完全吻合率仅 {exact_pct}%)，几乎可断定底层词表不同。"
            summary_en = f"Differential tokenizer mismatch (rel L1 error {rel_err:.1%}, exact match {exact_pct}%)."
            red_flags.append(summary_zh)
        elif rel_err > 0.05:
            status = "warn"
            summary_zh = f"差分分词器存在轻微差异 (相对误差 {rel_err:.1%}, 吻合率 {exact_pct}%)。"
            summary_en = f"Minor tokenizer delta variance (rel L1 error {rel_err:.1%}, exact match {exact_pct}%)."
        else:
            status = "pass"
            summary_zh = f"差分分词器指纹完全/高度吻合 (相对误差 {rel_err:.1%}, 吻合率 {exact_pct}%)，已排除隐藏系统提示词干扰。"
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
            summary_zh = f"写作风格与排版习惯高度吻合 (相似度 {sim:.0%})。"
            summary_en = f"Stylometry matches reference closely (similarity {sim:.0%})."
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
                summary_zh="未采集到足够的行为文本样本。",
                summary_en="Insufficient behavioral outputs collected.",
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
            msg_zh = f"检测到长文本动态分流嫌疑：长上下文（~2800 token）的分词计数与官方偏差 {pct}，中转站可能对长请求切换了底层模型！"
            red_flags.append(msg_zh)
        if hard_cap_drop:
            red_flags.append(
                f"高难度题能力大幅下降：中转站平均得分 {t_avg:.0%} vs 官方 {r_avg:.0%}（落差 -{cap_drop:.0%}），疑似难题降级。"
            )

        if hard_lc_severe or (hard_cap_drop and cap_drop >= 0.50):
            h_status = "fail"
            h_zh = f"高难度防分流检验不通过（中转站 {t_avg:.0%} vs 官方 {r_avg:.0%}，存在明显降级/分流嫌疑）。"
            h_en = f"Hard anti-routing check failed (target {t_avg:.0%} vs official {r_avg:.0%})."
        elif hard_lc_suspect or hard_cap_drop or h_sim < 0.70:
            h_status = "warn"
            h_zh = f"高难度题存在差异（中转站 {t_avg:.0%} vs 官方 {r_avg:.0%}，相似度 {h_sim:.0%}）。"
            h_en = f"Hard probe variance detected (target {t_avg:.0%} vs official {r_avg:.0%})."
        else:
            h_status = "pass"
            h_zh = f"高难度防分流检验通过（中转站 {t_avg:.0%} vs 官方 {r_avg:.0%}，未发现长短分流）。"
            h_en = f"Hard anti-routing check passed (target {t_avg:.0%} vs official {r_avg:.0%})."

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
        layers.append(
            LayerScore(
                name="hard_probes",
                available=False,
                weight=0.0,
                status="skipped",
                summary_zh="未采集到足够的高难度防分流题结果。",
                summary_en="Insufficient hard anti-routing probe results.",
            )
        )

    # Layer 5: API-TAIL temperature-aligned likelihood tail audit (arXiv:2610.36801)
    tail_suspect = False
    tail_severe = False
    if has_tail and api_tail_cmp is not None:
        t_sim = float(api_tail_cmp["similarity"])
        k_tail = int(api_tail_cmp["tail_count"])
        n_tot = int(api_tail_cmp["total_responses"])
        tau99 = float(api_tail_cmp["tail_threshold_99"])
        t_hat = float(api_tail_cmp["aligned_temperature"])
        est_rate = float(api_tail_cmp["estimated_substitution_rate"])
        tail_suspect = bool(api_tail_cmp.get("partial_substitution_suspect"))
        tail_severe = bool(tail_suspect and (est_rate >= 0.20 or protocol_dna.mixed_backend_suspect))

        if tail_suspect:
            red_flags.append(
                f"API-TAIL 似然尾部异常：温度对齐后（T̂={t_hat:.2f}）仍有 {k_tail}/{n_tot} 条异常高惊奇度回复（超 99% 阈值 τ={tau99:.1f}），估算掺假/偷换比例约 {est_rate:.0%}！"
            )
        if tail_severe:
            t_status = "fail"
            t_zh = f"检测到显著掺假/部分偷换尾部（T̂={t_hat:.2f}, K={k_tail}/{n_tot} > τ={tau99:.1f}, 估算比例 ~{est_rate:.0%}）。"
            t_en = f"API-TAIL detected partial substitution (T_hat={t_hat:.2f}, K={k_tail}/{n_tot} > tau={tau99:.1f}, est ~{est_rate:.0%})."
        elif tail_suspect:
            t_status = "warn"
            t_zh = f"似然尾部偏高（T̂={t_hat:.2f}, K={k_tail}/{n_tot} > τ={tau99:.1f}），怀疑存在小比例掺假偷换（~{est_rate:.0%}）。"
            t_en = f"Elevated likelihood tail (T_hat={t_hat:.2f}, K={k_tail}/{n_tot} > tau={tau99:.1f}, est ~{est_rate:.0%})."
        else:
            t_status = "pass"
            t_zh = f"温度对齐似然尾部正常（T̂={t_hat:.2f}, K={k_tail}/{n_tot} ≤ τ={tau99:.1f}），未检出部分掺假。"
            t_en = f"API-TAIL normal (T_hat={t_hat:.2f}, K={k_tail}/{n_tot} <= tau={tau99:.1f})."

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

    # Decision rules
    st_fail = bool(st_cmp.get("available") and float(st_cmp["z_score"]) > 4.0 and float(st_cmp["excess_jsd"]) > 0.10)
    st_warn = bool(
        st_cmp.get("available")
        and (
            (float(st_cmp["z_score"]) > 2.5 and float(st_cmp["excess_jsd"]) > 0.05)
            or float(st_cmp["excess_jsd"]) > 0.10
        )
    )
    tok_fail = bool(
        tok_cmp.get("available")
        and int(tok_cmp["num_probes"]) >= 6
        and (
            float(tok_cmp["rel_l1_error"]) > 0.15
            or (float(tok_cmp["rel_l1_error"]) > 0.08 and float(tok_cmp["exact_match_ratio"]) < 0.60)
        )
    )
    tok_warn = bool(tok_cmp.get("available") and float(tok_cmp["rel_l1_error"]) > 0.05)

    anomalous_layers = sum(1 for layer in layers if layer.available and layer.status in ("warn", "fail"))
    corroborated_spoof = bool(
        anomalous_layers >= 3
        or (protocol_dna.model_echo_mismatch and (tok_warn or st_warn or hard_lc_suspect))
    )

    if protocol_dna.official_model_exists is False:
        verdict: Verdict = "FAKE_SPOOFED"
        confidence = 99.0
        summary_zh = "高度疑似假模型：宣称的模型 ID 在官方接口的模型列表中根本不存在！"
        summary_en = "Likely spoofed: the claimed model ID does not exist in the official provider's model list."
    elif w_sum == 0:
        verdict = "INCONCLUSIVE"
        confidence = 20.0
        summary_zh = "证据不足：未能采集到有效的对比数据，请检查 API 地址、Key 或网络状态。"
        summary_en = "Inconclusive: insufficient probe data collected."
    elif tok_fail or st_fail or hard_lc_severe or tail_severe or corroborated_spoof:
        verdict = "FAKE_SPOOFED"
        if tok_fail and st_fail:
            confidence = min(99.0, 90.0 + (1.0 - composite_sim) * 9.0)
            summary_zh = "高度疑似假模型 / 偷换底层：单 Token 概率分布与分词器差分指纹双重不匹配！"
            summary_en = "Strongly likely spoofed: both single-token distribution and differential tokenizer failed."
        elif corroborated_spoof and not (tok_fail or st_fail or hard_lc_severe or tail_severe):
            confidence = round(min(96.0, 84.0 + (1.0 - composite_sim) * 20.0), 1)
            leaked = protocol_dna.echoed_models[0] if (protocol_dna.model_echo_mismatch and protocol_dna.echoed_models) else ""
            if leaked:
                summary_zh = f"高度疑似假模型：多层取证交叉指向偷换底层，且响应头已泄露真实模型名为 `{leaked}`！"
                summary_en = f"Strongly likely spoofed: multi-layer evidence corroborates substitution and echoed model leaked `{leaked}`."
            else:
                summary_zh = f"高度疑似假模型：{anomalous_layers} 层取证同时出现异常信号（交叉印证底层不一致）！"
                summary_en = f"Strongly likely spoofed: {anomalous_layers} layers independently flagged anomalies."
        elif tail_severe and not (tok_fail or st_fail):
            confidence = round(min(94.0, 82.0 + (1.0 - composite_sim) * 14.0), 1)
            summary_zh = "高度疑似按比例掺假偷换：API-TAIL 温度对齐似然尾部与多后端抖动证实中转站混入了其他模型！"
            summary_en = "Likely probabilistic substitution: API-TAIL likelihood tails and mixed-backend telemetry confirm partial spoofing."
        elif hard_lc_severe and not (tok_fail or st_fail):
            confidence = round(min(94.0, 82.0 + (1.0 - composite_sim) * 14.0), 1)
            summary_zh = "高度疑似长短分流偷换：短题看似正常，但长上下文分词计数与难题表现和官方严重不符！"
            summary_en = "Likely dynamic routing spoof: short probes pass, but long-context token counts & hard probes diverge sharply."
        elif tok_fail:
            confidence = min(97.0, 84.0 + float(tok_cmp["rel_l1_error"]) * 35.0)
            summary_zh = "高度疑似假模型：底层分词器（Tokenizer）差分特征与官方明显不同。"
            summary_en = "Strongly likely spoofed: underlying tokenizer deltas clearly differ from official."
        else:
            confidence = min(95.0, 78.0 + min(float(st_cmp["z_score"]), 10.0) * 1.6)
            summary_zh = "高度疑似假模型：单 Token 输出概率分布显著偏离官方基线。"
            summary_en = "Strongly likely spoofed: single-token probability distribution diverges sharply."
    elif (
        st_warn
        or tok_warn
        or hard_lc_suspect
        or hard_cap_drop
        or tail_suspect
        or protocol_dna.mixed_backend_suspect
        or protocol_dna.model_echo_mismatch
        or (style_cmp.get("available") and float(style_cmp["similarity"]) < 0.45)
    ):
        verdict = "SUSPICIOUS_MODIFIED"
        confidence = round(min(85.0, 58.0 + (1.0 - composite_sim) * 28.0), 1)
        summary_zh = "疑似套壳修改 / 混用：存在部分特征偏移、似然尾部异常、难题能力落差或同题多后端抖动。"
        summary_en = "Suspicious / modified: partial drift, elevated likelihood tail, hard-task drop, or mixed-backend oscillation detected."
    else:
        verdict = "VERIFIED_GENUINE"
        confidence = round(min(97.0, 72.0 + composite_sim * 25.0), 1)
        summary_zh = "通过鉴定（与官方一致）：单 Token 分布、分词器指纹、高难度防分流题、API-TAIL 尾部审计与风格特征均正常。"
        summary_en = "Verified genuine: all distribution, tokenizer, hard-probe, API-TAIL, and stylometry checks match the official baseline."

    return verdict, round(float(confidence), 1), composite_sim, layers, dedup_flags, summary_zh, summary_en


def rank_candidate_models(
    target_profile: FingerprintProfile,
    candidates: list[FingerprintProfile],
    temperature: float = 0.14,
) -> tuple[list[dict[str, Any]], list[IdentificationMatch]]:
    """Stage 2 (Family) & Stage 3 (Exact Model ID) ranking against enrolled profiles."""
    if not candidates:
        return [], []

    scored: list[dict[str, Any]] = []
    for cand in candidates:
        st_cmp = compare_single_token_profiles(target_profile.single_token, cand.single_token)
        tok_cmp = compare_tokenizer_profiles(target_profile.tokenizer, cand.tokenizer)
        style_cmp = compare_stylometry_profiles(target_profile.stylometry, cand.stylometry)
        hard_cmp = compare_hard_probe_profiles(target_profile.hard_probes, cand.hard_probes)

        raw_w = {
            "st": 0.42 if st_cmp["available"] else 0.0,
            "tok": 0.25 if tok_cmp["available"] else 0.0,
            "hard": 0.20 if hard_cmp["available"] else 0.0,
            "sty": 0.13 if style_cmp["available"] else 0.0,
        }
        w_sum = sum(raw_w.values())
        if w_sum <= 0:
            continue

        st_dist = 1.0 - float(st_cmp["similarity"]) if st_cmp["available"] else 0.5
        tok_dist = float(tok_cmp["distance"]) if tok_cmp["available"] else None
        hard_dist = float(hard_cmp["distance"]) if hard_cmp["available"] else None
        sty_dist = float(style_cmp["distance"]) if style_cmp["available"] else None

        comp_dist = (
            raw_w["st"] * st_dist
            + raw_w["tok"] * (tok_dist or 0.0)
            + raw_w["hard"] * (hard_dist or 0.0)
            + raw_w["sty"] * (sty_dist or 0.0)
        ) / w_sum
        comp_sim = max(0.0, min(1.0, 1.0 - comp_dist))

        scored.append(
            {
                "candidate": cand,
                "comp_dist": comp_dist,
                "comp_sim": comp_sim,
                "jsd_dist": float(st_cmp["mean_jsd"]) if st_cmp["available"] else 1.0,
                "tok_dist": tok_dist,
                "sty_dist": sty_dist,
            }
        )

    if not scored:
        return [], []

    # Softmax over negative composite distance
    logits = np.array([-item["comp_dist"] / max(temperature, 0.05) for item in scored], dtype=np.float64)
    logits -= np.max(logits)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l)

    matches: list[IdentificationMatch] = []
    family_probs: dict[str, float] = {}
    family_best_sim: dict[str, float] = {}
    for item, prob in zip(scored, probs, strict=False):
        cand: FingerprintProfile = item["candidate"]
        p_val = float(prob)
        matches.append(
            IdentificationMatch(
                profile_id=cand.profile_id,
                family=cand.family,
                model_id=cand.model_id,
                display_name=cand.display_name,
                posterior_prob=round(p_val, 4),
                composite_similarity=round(float(item["comp_sim"]), 4),
                jsd_distance=round(float(item["jsd_dist"]), 4),
                tokenizer_distance=round(float(item["tok_dist"]), 4) if item["tok_dist"] is not None else None,
                stylometry_distance=round(float(item["sty_dist"]), 4) if item["sty_dist"] is not None else None,
            )
        )
        family_probs[cand.family] = family_probs.get(cand.family, 0.0) + p_val
        family_best_sim[cand.family] = max(family_best_sim.get(cand.family, 0.0), float(item["comp_sim"]))

    matches.sort(key=lambda m: (m.posterior_prob, m.composite_similarity), reverse=True)

    closest_families: list[dict[str, Any]] = []
    for fam, prob in sorted(family_probs.items(), key=lambda x: x[1], reverse=True):
        labels = FAMILY_LABELS.get(fam, {"zh": fam, "en": fam})
        closest_families.append(
            {
                "family": fam,
                "label_zh": labels["zh"],
                "label_en": labels["en"],
                "probability": round(prob, 4),
                "best_similarity": round(family_best_sim.get(fam, 0.0), 4),
            }
        )

    return closest_families, matches


def rank_probes_by_discriminative_power(profiles: list[FingerprintProfile]) -> list[tuple[str, float]]:
    """Compute average pairwise inter-model JSD per probe to guide fast adaptive probing."""
    if len(profiles) < 2:
        return []
    all_pids: set[str] = set()
    for p in profiles:
        all_pids.update(p.single_token.keys())

    scores: list[tuple[str, float]] = []
    for pid in sorted(all_pids):
        pair_jsds: list[float] = []
        for i in range(len(profiles)):
            for j in range(i + 1, len(profiles)):
                d1 = profiles[i].single_token.get(pid)
                d2 = profiles[j].single_token.get(pid)
                if d1 and d2 and d1.counts and d2.counts:
                    pair_jsds.append(jensen_shannon_divergence(d1.counts, d2.counts))
        if pair_jsds:
            scores.append((pid, round(float(np.mean(pair_jsds)), 4)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores
