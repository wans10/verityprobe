"""Tests for API-TAIL (arXiv:2610.36801) temperature-aligned likelihood tail audit."""

from __future__ import annotations

import numpy as np

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import SingleTokenDistribution
from verityprobe.stats import compute_api_tail_audit


def _build_dist(probe_id: str, counts: dict[str, int]) -> SingleTokenDistribution:
    return SingleTokenDistribution(
        probe_id=probe_id,
        counts=counts,
        total_trials=sum(counts.values()),
    )


def test_api_tail_genuine_no_false_positive():
    ref = {
        "p1": _build_dist("p1", {"a": 40, "b": 30, "c": 20, "d": 10}),
        "p2": _build_dist("p2", {"x": 50, "y": 30, "z": 15, "w": 5}),
        "p3": _build_dist("p3", {"1": 45, "2": 35, "3": 12, "4": 8}),
    }
    rng = np.random.default_rng(7)
    tgt = {}
    for pid, d in ref.items():
        keys = list(d.counts.keys())
        probs = np.array([d.counts[k] for k in keys], dtype=float)
        probs /= probs.sum()
        draw = rng.multinomial(60, probs)
        tgt[pid] = _build_dist(pid, {k: int(c) for k, c in zip(keys, draw, strict=False) if c > 0})

    res = compute_api_tail_audit(tgt, ref, n_permutations=150, seed=42)
    assert res["available"] is True
    assert res["partial_substitution_suspect"] is False
    assert res["estimated_substitution_rate"] < 0.08


def test_api_tail_absorbs_honest_temperature_shift():
    # Reference at T=1.0
    ref = {
        f"p{i}": _build_dist(f"p{i}", {"a": 50, "b": 25, "c": 15, "d": 10})
        for i in range(6)
    }
    # Target sampled at lower temperature (sharper distribution over SAME tokens, zero foreign tokens!)
    tgt_sharp = {
        f"p{i}": _build_dist(f"p{i}", {"a": 42, "b": 12, "c": 4, "d": 2})
        for i in range(6)
    }
    res_sharp = compute_api_tail_audit(tgt_sharp, ref, n_permutations=150, seed=42)
    assert res_sharp["available"] is True
    assert res_sharp["partial_substitution_suspect"] is False
    assert res_sharp["aligned_temperature"] <= 1.0


def test_api_tail_catches_25pct_partial_substitution():
    ref = {
        f"p{i}": _build_dist(f"p{i}", {"a": 55, "b": 25, "c": 15, "d": 5})
        for i in range(8)
    }
    # 75% authentic + 25% completely foreign model tokens
    tgt_mixed = {
        f"p{i}": _build_dist(
            f"p{i}",
            {"a": 24, "b": 12, "c": 7, "d": 2, f"ds_foreign_{i}_1": 8, f"ds_foreign_{i}_2": 7},
        )
        for i in range(8)
    }
    res = compute_api_tail_audit(tgt_mixed, ref, n_permutations=150, seed=42)
    assert res["available"] is True
    assert res["partial_substitution_suspect"] is True
    assert res["tail_count"] > res["tail_threshold_99"]
    assert res["estimated_substitution_rate"] >= 0.12


def test_api_tail_peaked_genuine_stays_near_t1():
    # Very peaked genuine distribution (mode ~72%), which previously caused median centering
    # to collapse onto the lower boundary T_hat = 0.333.
    ref = {
        f"p{i}": _build_dist(f"p{i}", {"mode_tok": 72, "alt_a": 14, "alt_b": 9, "alt_c": 5})
        for i in range(8)
    }
    rng = np.random.default_rng(123)
    tgt = {}
    for pid, d in ref.items():
        keys = list(d.counts.keys())
        probs = np.array([d.counts[k] for k in keys], dtype=float)
        probs /= probs.sum()
        draw = rng.multinomial(50, probs)
        tgt[pid] = _build_dist(pid, {k: int(c) for k, c in zip(keys, draw, strict=False) if c > 0})

    res = compute_api_tail_audit(tgt, ref, n_permutations=150, seed=42)
    assert res["available"] is True
    assert 0.75 <= res["aligned_temperature"] <= 1.35
    assert res["partial_substitution_suspect"] is False


async def test_demo_partial_spoof_25pct_end_to_end():
    engine = VerityProbeEngine()
    report = await engine.run_demo(scenario="partial_spoof_25pct", depth="standard")
    assert report.api_tail.get("available") is True
    layer_names = [layer.name for layer in report.layers]
    assert "api_tail" in layer_names
    assert report.verdict in ("FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
    assert any("同题多后端抖动" in f for f in report.red_flags)
