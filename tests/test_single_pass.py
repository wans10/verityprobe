"""Fixed-window evidence, protocol controls, and end-to-end fail-closed tests."""

import math
from collections import Counter
from itertools import combinations

import pytest

from benchmarks import new_api_fixture, relay_lab
from verityprobe import single_pass, within_provider
from verityprobe.report import report_to_json, report_to_markdown


@pytest.mark.parametrize("pool", [(3, 7), (5, 5), (1,) * 10, (1, 3, 5, 6), (15,), (1,) * 15])
def test_window_exact_against_enumeration(pool):
    n = sum(pool) - 5
    symbols = [i for i, total in enumerate(pool) for _ in range(total)]
    expected = Counter()
    for group in combinations(symbols, 5):
        a = Counter(group)
        b = Counter(symbols) - a
        score = sum(abs(2 * a[k] - (10 // n) * b[k]) for k in range(len(pool))) // 2
        expected[score] += 1
    hist = within_provider._histogram(pool, 5, n)
    assert hist == tuple(expected[i] for i in range(11))
    assert sum(hist) == math.comb(n + 5, 5)
    for value in range(11):
        assert within_provider._tail({"a": (value, hist)}, frozenset("a")) == sum(
            hist[value:]
        ) / sum(hist)


@pytest.mark.parametrize("left,right", [(0, 5), (5, 4), (4, 10), (10, 5), (5.0, 5), (True, 10)])
def test_invalid_sizes(left, right):
    with pytest.raises(ValueError):
        within_provider._histogram((left + right,), left, right)


def test_reject_copies_or_shift():
    keys = single_pass.STANDARD
    a = {k: Counter({"x": 2, "y": 3}) for k in keys}
    b = {k: Counter({"z": 5}) for k in keys}
    assert not single_pass._consistent(a, a)
    assert not single_pass._consistent(a, b)
    b.pop(next(iter(keys)))
    with pytest.raises(ValueError):
        single_pass._five_draws(a, b, 5)


def test_laboratory_coverage_and_prompt_integrity(monkeypatch):
    cases = relay_lab.plan()
    assert len(cases) == len(set(cases)) == 34
    assert Counter(c.kind for c in cases) == {
        "tier": 3,
        "version": 1,
        "same": 5,
        "cross": 15,
        "translated": 10,
    }
    for c in cases:
        if c.kind in ("tier", "version"):
            assert relay_lab.Case("same", c.claim, c.claim) in cases
        if c.kind in ("translated", "cross"):
            assert c.upstream in relay_lab.DOMESTIC
    assert new_api_fixture.kind("sim-doubao-pro") == 1
    monkeypatch.setattr(new_api_fixture, "sequence", 1)
    assert new_api_fixture.has_prompt({"contents": [{"text": "abc"}]}, "abc")
    assert not new_api_fixture.has_prompt({"input": "prefix abc"}, "abc")
    assert not relay_lab.intact("/v1/messages", {}, "7", 45)
    assert not relay_lab.intact("/v1/chat/completions", relay_lab.simulated("7", 13, 1), "7", 14)


@pytest.mark.parametrize("claim", [relay_lab.GPT, relay_lab.GEMINI])
async def test_real_engine_and_history_no_extra_requests(monkeypatch, claim, tmp_path):
    from verityprobe.history import HistoryStore

    seen = []
    attach = single_pass.attach

    def record(report, *args):
        attach(report, *args)
        seen.append(report)

    monkeypatch.setattr(single_pass, "attach", record)
    row = await relay_lab.trial(relay_lab.Case("translated", claim, "sim-glm-4", True))
    assert (
        row["calls"] == 204
        and row["screen"] == "retest"
        and row["verdict"] == "SUSPICIOUS_MODIFIED"
    )
    (report,) = seen
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert saved.composite_similarity is None and saved.similarity_status == "sampling_mismatch"
    assert saved.confidence == 0 and saved.identification.model_id is None
    assert saved.reference_info["single_pass"]["extra_calls"] == 0
    text = report_to_json(saved) + report_to_markdown(saved)
    assert "90 条" in text and "无法确认换模" in text
    assert all(
        v not in text for v in ["test-204", "fake-local-only", "sim-glm-4", "ordered_answers"]
    )


async def test_receipt_and_sampling_vetoes(monkeypatch):
    seen = []

    def keep(*args):
        seen.append(args)

    monkeypatch.setattr(single_pass, "attach", keep)
    case = relay_lab.Case("translated", relay_lab.GEMINI, "sim-kimi-k2", True)
    row = await relay_lab.trial(case)
    assert row["verdict"] == "INCONCLUSIVE"
    monkeypatch.undo()
    from copy import deepcopy

    for fault in (
        "repeated",
        "missing_id",
        "changed",
        "mismatched_order",
        "fewer",
        "not_signed",
        "incomplete",
        "wrong_meter",
        "changed_count",
        "partial",
        "drift",
        "provisional",
        "mixed",
        "template",
        "no_control",
        "limited",
        "alias",
        "coded_personal_clone",
        "altered_official",
    ):
        report, sample, refs, order, obs = deepcopy(seen[0])
        key = next(iter(order))
        if fault in ("repeated", "missing_id", "changed"):
            setattr(obs, fault, True)
        elif fault == "mismatched_order":
            order[key][0] = "unrelated"
        elif fault == "fewer":
            obs.ids.pop()
        elif fault == "not_signed":
            refs[0].single_token[key]._release_version = None
        elif fault == "incomplete":
            refs.pop()
        elif fault == "wrong_meter":
            sample.tokenizer = refs[0].tokenizer
        elif fault == "changed_count":
            sample.single_token[key].prompt_token_variants = [21, 22]
        elif fault == "partial":
            order[key].pop()
        elif fault == "drift":
            report.probe_stats["within_scan"]["suspect"] = True
        elif fault == "provisional":
            report.reference_info["settings_review"]["reason"] = "answers"
        elif fault == "mixed":
            sample.protocol_dna.mixed_backend_suspect = True
        elif fault == "template":
            sample.protocol_dna.constant_template_suspect = True
        elif fault == "no_control":
            report.reference_info.pop("settings_review")
        elif fault == "limited":
            sample.stylometry.checks.clear()
            sample.stylometry.sample_outputs.clear()
        elif fault == "alias":
            report.reference_info["model_id"] = "unknown"
        elif fault == "coded_personal_clone":
            clone = refs[0].model_copy(deep=True)
            clone.source = "user"
            refs.append(clone)
        elif fault == "altered_official":
            refs[0].model_id = "altered"
        single_pass.attach(report, sample, refs, order, obs)
        assert report.verdict == "INCONCLUSIVE" and "single_pass" not in report.reference_info, (
            fault
        )


@pytest.mark.parametrize("fault", ["missing", "identical", "changed_counts", "no_usage"])
async def test_unsafe_relay_does_not_trigger(monkeypatch, fault):
    simulate = relay_lab.simulated

    def faulty(text, n, i):
        data = simulate(text, n, i)
        if fault == "missing" and i == 42:
            data.pop("id")
        if fault == "identical":
            data["id"] = "same"
        if fault == "changed_counts":
            data["usage"].update(prompt_tokens=n + i, input_tokens=n + i)
        if fault == "no_usage":
            del data["usage"]
        return data

    monkeypatch.setattr(relay_lab, "simulated", faulty)
    row = await relay_lab.trial(
        relay_lab.Case("translated", relay_lab.GPT, "sim-deepseek-v3", True)
    )
    assert row["calls"] == 204 and row["screen"] is None and row["verdict"] != "FAKE_SPOOFED"


def test_experimental_direction_keeps_ties_and_excludes_two_rows():
    from benchmarks.relay_contrast import supports, tail

    assert tail([(10, 0)]) == 1 / math.comb(20, 10)
    assert tail([(8, 8)]) >= 0.5
    keys = sorted(single_pass.STANDARD)
    q = {k: Counter({"a": 10}) for k in keys}
    anchor = {k: Counter({"b": 10}) for k in keys}
    assert not supports(q, anchor, {k: {"a"} for k in keys[:2]})
    assert supports(q, anchor, {k: {"a"} for k in keys[:3]})
    assert not supports(anchor, q, {k: {"a"} for k in keys[:3]})
    assert not supports(anchor, anchor, {k: {"a"} for k in keys})


async def test_gateway_cannot_drop_or_transform_a_probe():
    calls = 0

    async def wrong(packet):
        nonlocal calls
        calls += 1
        return relay_lab.simulated(packet[3], packet[4] + 1, calls), "chat"

    with pytest.raises((RuntimeError, ValueError)):
        await relay_lab.trial(relay_lab.plan()[-1], forward=wrong)
    assert calls == 1
