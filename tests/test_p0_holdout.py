"""Small deterministic checks for the no-network P0 research gate."""

from benchmarks.p0_holdout import check_result, evaluate


def test_p0_holdout_has_expected_inventory_and_safety_controls():
    result = evaluate(rounds=2, seed=20270102)
    check_result(result)
    assert result["requests"] == 0
    assert result["missing_versions"] == ["claude-sonnet-5-5", "claude-opus-5-5"]
