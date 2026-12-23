"""Offline diagnostics must keep missing attempts and separate live and prior samples."""

import json

import pytest

from benchmarks import history_weighting, live_history, transfer_gap
from benchmarks.panel_selection import UNSEEN
from benchmarks.public_fingerprints import FAMILIES


def test_offline_novelty_uses_both_earlier_batches_and_counts_occurrences():
    def block(values):
        return {str(i): list(values) for i in range(10)}

    h, r = block("A" * 10), block("B" * 10)
    t, alt = block("ABCCCCCC"), block("AC" * 5)
    t["0"].extend(["", ""])
    assert transfer_gap.novelty(h, r, t, alt) == {"same": 0.75, "alternative": 0.5}
    t["0"][0] = ""
    assert transfer_gap.novelty(h, r, t, alt) is None


def test_public_controls_deduplicated_and_missing_alternatives_retained(tmp_path):
    assert transfer_gap.EXTERNAL.isdisjoint(FAMILIES.keys() | UNSEEN.keys())
    path = tmp_path / "samples.jsonl"

    def row(prefix, lang, key, rep):
        return (
            json.dumps(
                dict(
                    model=f"{prefix}/test",
                    run_id="main-02",
                    temperature=1,
                    lang=lang,
                    task_id=f"q{key}",
                    rep=rep,
                    answer_class="valid",
                    # Repeated pairs within each split keep the variation gate meaningful.
                    normalized=f"{prefix}-{rep // 2}",
                )
            )
            + "\n"
        )

    with path.open("w") as f:
        for lang in ("en", "zh"):
            for i in range(9):
                for prefix in ["openai", *sorted(transfer_gap.EXTERNAL)]:
                    # Keep one label even when its final ten attempts are all missing.
                    for rep in range(20 if prefix == "amazon" else 30):
                        f.write(row(prefix, lang, i, rep))
    rows = list(transfer_gap.observed(path, ["en", "zh"], "external", 17))
    assert len(rows) == 6
    for tag, _, _, _, h, r, t, alt in rows:
        assert len(h) == len(r) == len(t) == len(alt) == 18
        for key in h:
            for start, part in [(0, h), (10, r), (20, t)]:
                assert part[key] == [f"openai-{i // 2}" for i in range(start, start + 10)]
            if "amazon/" in tag:
                assert alt[key] == [""] * 10
            else:
                assert [int(v.split("-")[-1]) for v in alt[key]] == [i // 2 for i in range(20, 30)]
    result = transfer_gap.evaluate(rows, [0, 100, 100])
    assert result["novelty_pairs"] == 5
    assert result["rates"][0]["trials"] == 1
    assert result["rates"][100]["trials"] == 6
    assert result["rates"][100]["inconclusive"] == 1
    with path.open("a") as f:
        f.write(row("cohere", "en", 0, 20))
    with pytest.raises(ValueError, match="Repeated"):
        list(transfer_gap.observed(path, ["en", "zh"], "external", 17))


def test_identical_synthetic_answers_still_count_as_distinct_trials(monkeypatch):
    monkeypatch.setattr(transfer_gap, "draw", lambda *args: [""] * 10)
    rows = transfer_gap.synthetic("original", 30, 2)
    result = transfer_gap.evaluate(rows, [0, 5])
    assert result["pairs"] == 4
    assert result["novelty_pairs"] == 0
    assert result["novelty"] == {"same": None, "alternative": None}
    for counts in result["rates"].values():
        assert counts["trials"] == counts["inconclusive"] == 4
        assert counts["after"] == 0


@pytest.mark.parametrize("cohort", ["original", "cross"])
def test_simulated_budget_and_alerts_match_paired_benchmark(cohort):
    rates = [0, 5, 10]
    result = transfer_gap.evaluate(transfer_gap.synthetic(cohort, 615, 1), rates)
    original = history_weighting.simulations(
        history_weighting.SIM_PAIRS[cohort], 615, 1, rates, "standard", False, history_trials=10
    )
    for row in history_weighting.summarize(original):
        rate = row.pop("rate")
        assert result["rates"][rate] == row


async def test_replay_rejects_seed_reuse():
    with pytest.raises(ValueError, match="separate"):
        await live_history.evaluate([], 2, [0], True, False, seed_start=30, history_seed=31)
