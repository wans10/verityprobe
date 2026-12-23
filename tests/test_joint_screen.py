"""Joint calibration, exact tiny tables and integrated first-pass reports."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter

import numpy as np
import pytest

from benchmarks.joint_screen import paired
from benchmarks.live_history import SimulatedRelay
from verityprobe.engine import VerityProbeEngine, _defer_attribution
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, ProtocolDNA, SingleTokenDistribution
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.routing import (
    JOINT_ALPHA,
    ROUTING_ALPHA,
    SUPPLEMENT_ALPHA,
    _joint_screen,
    routing_test,
)
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict


def brute_force(x, y):
    """Count all at-least-as-extreme scores literally, without sorting or searchsorted."""
    n = len(x)
    ranks = []
    for values in (x, y):
        ranks.append([int(np.count_nonzero(values >= v - 1e-10)) for v in values])
    order = []
    for a, b in zip(*ranks, strict=True):
        protected = a / n <= 0.005 or b / n <= 0.001
        order.append((not protected, a * b * b))
    return order


@pytest.mark.parametrize("kind", ["same", "opposite", "ties", "random", "near_ties", "flat"])
def test_exact_rank_oracle_and_joint_size_for_every_observed_position(kind):
    rng = np.random.default_rng(990043)
    n = 1000
    x = np.arange(n, dtype=float)
    y = rng.permutation(x)
    if kind == "same":
        y = x.copy()
    elif kind == "opposite":
        y = x[::-1].copy()
    elif kind == "ties":
        x = x // 2
        y = y // 3
    elif kind == "near_ties":
        x[-3:] = [999, 999 + 0.9e-10, 999 + 1.8e-10]
        y = x[::-1].copy()
    elif kind == "flat":
        x.fill(1)
        y.fill(1)
    order = brute_force(x, y)
    count = 0
    for i, key in enumerate(order):
        # Treat each labeling in turn as the observation. Pairing is preserved.
        result = _joint_screen(np.roll(x, -i), np.roll(y, -i))
        assert result["permutation_p"] == sum(other <= key for other in order) / n
        assert result["priority_count"] == sum(not item[0] for item in order)
        assert result["threshold"] == JOINT_ALPHA == ROUTING_ALPHA + SUPPLEMENT_ALPHA
        assert result["suspect"] == (result["permutation_p"] <= 0.006)
        if not key[0]:
            assert result["suspect"]
        count += result["suspect"]
    assert count <= 6
    if kind in ("same", "opposite"):
        assert count == 6
    if kind == "flat":
        assert count == 0


def test_exact_binary_permutations_never_split_a_tie_at_the_boundary():
    # Ten prompts, one singleton per prompt, each with two possible allocations.
    scores = np.array([sum(bits) for bits in itertools.product((1, 0), repeat=10)], dtype=float)
    assert _joint_screen(scores, scores)["permutation_p"] == 1 / 1024
    second = np.roll(scores, -1)
    result = _joint_screen(second, second)
    assert result["permutation_p"] == 11 / 1024 and not result["suspect"]


@pytest.mark.parametrize("size", [999, 1001, 1333, 1999, 5000])
def test_size_not_a_multiple_of_one_thousand(size):
    scores = np.arange(size, dtype=float)
    allowed = math.floor(size * 0.006)
    # Identical rankings consume fewer joint positions than disjoint rankings.
    for rank in (allowed, allowed + 1):
        x = np.roll(scores, rank)
        result = _joint_screen(x, x)
        assert result["permutation_p"] == rank / size
        assert result["suspect"] == (rank <= allowed)


@pytest.mark.parametrize("shapes", [((10,), (9,)), ((0,), (0,)), ((2, 3), (2, 3))])
def test_unpaired_or_empty_arrays_rejected(shapes):
    with pytest.raises(ValueError, match="paired"):
        _joint_screen(np.ones(shapes[0]), np.ones(shapes[1]))


def batch(n, uncommon):
    return {
        str(i): SingleTokenDistribution(
            probe_id=str(i), total_trials=n, counts={f"base-{i}": n - uncommon, "other": uncommon}
        )
        for i in range(18)
    }


@pytest.mark.parametrize("use_history", [False, True])
@pytest.mark.parametrize("bank", [False, True])
def test_original_screen_and_conditional_probabilities_unchanged(use_history, bank):
    t, r = batch(10, 4), batch(10, 2)
    history = batch(15, 1) if use_history else None
    other = {k: Counter(other=10) for k in t}
    groups = {"qwen": other, "kimi": other} if bank else None
    basic = routing_test(t, r, groups)
    combined = routing_test(t, r, groups, supplemental=True, history=history)
    supplement = combined.pop("supplement")
    assert combined == basic
    assert supplement["method"] == ("history" if use_history else "rare")
    assert supplement["suspect"] == (supplement["permutation_p"] <= 0.001)
    assert supplement["joint"]["priority_count"] <= 6
    if combined["suspect"] or supplement["suspect"]:
        assert supplement["joint"]["suspect"]
    reordered = routing_test(
        dict(reversed(list(t.items()))), r, groups, supplemental=True, history=history
    )
    assert reordered["supplement"] == supplement
    assert "supplement" not in routing_test(t, r, pilot_reference=batch(10, 1))
    assert "supplement" not in routing_test(t, r, supplemental=True, n_permutations=998)
    assert "supplement" not in routing_test(batch(5, 1), batch(5, 2), supplemental=True)


def test_joint_warning_does_not_override_quality_or_add_similarity_weight():
    t, r = batch(10, 2), batch(10, 2)
    short = compare_single_token_profiles(t, r)
    route = short["routing"] = routing_test(t, r, supplemental=True)
    supplement = route["supplement"]
    assert not route["suspect"] and not supplement["suspect"]

    def verdict(**kwargs):
        return fuse_verification_verdict(short, {}, {}, ProtocolDNA(), **kwargs)

    original = verdict()
    supplement["joint"].update(permutation_p=0.006, suspect=True)
    now = verdict()
    assert original[0] == "VERIFIED_GENUINE" and now[0] == "SUSPICIOUS_MODIFIED"
    assert now[2] == original[2] and now[3][0].weight == original[3][0].weight
    assert now[3][0].status == "warn" and _defer_attribution(short, now[0])
    assert "联合检查" in now[5] and "joint check" in now[6]
    assert verdict(sampling_mismatch=True)[0] == "INCONCLUSIVE"
    short["reference_window"] = {"suspect": True}
    assert verdict()[0] == "INCONCLUSIVE"
    short["sufficient_data"] = False
    assert verdict()[0] == "INCONCLUSIVE"


def test_benchmark_denominator_keeps_inconclusive_cases():
    result = paired({}, batch(10, 2), {}, None)
    assert result["trials"] == result["inconclusive"] == 1
    assert not result["before"] and not result["after"] and not result["gained"]


async def test_joint_only_skips_paid_retest_and_roundtrips(tmp_path):
    direct = EndpointConfig(base_url="mock://direct", model="sim-gpt-flagship", provider="mock")
    relay = direct.model_copy(update={"base_url": "mock://relay"})
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    # The reference enrollment supplies a candidate for the attribution check.
    # It is not used for weighting, and there are no other family directions.
    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=818117)) as client:
        await VerityProbeEngine(registry, client).enroll_official(direct, depth="deep")
    reports = []
    for adaptive in (False, True):
        backend = SimulatedRelay(950007, 10, "sim-deepseek-v3")
        async with UnifiedLLMClient(mock_backend=backend) as client:
            report = await VerityProbeEngine(registry, client).verify_live_ab(
                relay, direct, adaptive=adaptive
            )
        reports.append(report)
        assert backend.calls.total() == 203
        assert report.probe_stats["total_calls"] == 406
        assert report.verdict == "SUSPICIOUS_MODIFIED"
        detail = report.layers[0].details
        route = detail["routing"]
        assert "followup" not in route and detail["paired_answers"] == 180
        assert not route["suspect"] and not route["supplement"]["suspect"]
        joint = route["supplement"]["joint"]
        assert joint["suspect"] and joint["permutation_p"] <= 0.006
        assert report.identification.reason == "distribution_shift"
        assert "联合检查" in report_to_markdown(report)
        assert "joint check" in report.summary_en
        assert json.loads(report_to_json(report))["layers"][0]["details"]["routing"] == route
    assert reports[0].composite_similarity == reports[1].composite_similarity
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.get_report(report.report_id).layers[0].details["routing"] == route


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_scores_cannot_create_joint_warning(value):
    invalid = np.arange(1000, dtype=float)
    invalid[42] = value
    with pytest.raises(ValueError, match="finite"):
        _joint_screen(invalid, np.zeros(1000))


def test_disjoint_rejections_use_the_entire_first_pass_budget():
    primary = np.arange(1000, dtype=float)
    extra = primary[::-1]
    # Largest supplemental score is on the opposite end of the primary order.
    for i in [0, 1, 994, 995, 999]:
        result = _joint_screen(np.roll(primary, -i), np.roll(extra, -i))
        assert result["priority_count"] == 6
        assert result["suspect"] == (i == 0 or i >= 995)


def test_joint_ranks_depend_on_pairing_and_keep_boundary_ties():
    primary = np.arange(1000, dtype=float)
    aligned = _joint_screen(np.roll(primary, 6), np.roll(primary, 6))
    assert aligned["priority_count"] == 5 and aligned["suspect"]
    assert aligned["permutation_p"] == 0.006
    primary[993] = primary[994]
    tied = _joint_screen(np.roll(primary, 6), np.roll(primary, 6))
    assert not tied["suspect"] and tied["permutation_p"] == 0.007


def test_same_label_controls_preserve_missing_slots_and_independent_counts(monkeypatch):
    from benchmarks import joint_screen

    labels = {"test": "glm"}

    def panel(path, languages, seed):
        def take(name, offset):
            return {"probe": [str(i) if i != 13 else "" for i in range(offset, offset + 10)]}

        return labels, ["probe"], take

    def compare(target, ref, groups, history):
        assert not groups
        rows = [batch["probe"] for batch in (target, ref, history)]
        assert len({id(row.counts) for row in rows}) == 3
        assert all(row.total_trials == 10 for row in rows)
        assert sum(row.error_count for row in rows) == 1
        assert sum((Counter(row.counts) for row in rows), Counter()) == Counter(
            str(i) for i in range(30) if i != 13
        )
        return Counter(trials=1)

    monkeypatch.setattr(joint_screen, "public_panel", panel)
    monkeypatch.setattr(joint_screen, "paired", compare)
    # The production history gate requires six prompts. Pass the one-prompt
    # enrollment through here to inspect all three batches, even if incomplete.
    monkeypatch.setattr(
        joint_screen, "historical_answers", lambda ref, archive: archive[0].single_token
    )
    counts = joint_screen.controls(None, ["en", "zh"], 18, 5, history=True)
    assert counts["trials"] == 5 and counts["models"] == 1
    with pytest.raises(ValueError):
        joint_screen.controls(None, [], 18, 0)


async def test_trace_uses_separate_reverse_streams_and_preserves_standard_budget():
    from benchmarks.live_history import evaluate

    pairs = [("sim-claude-flagship", "sim-kimi-k2"), ("sim-doubao-pro", "sim-kimi-k2")]
    result = await evaluate(
        pairs, 1, [0], False, False, seed_start=99, reverse=True, focused=True, trace=True
    )
    assert [r["observations"][0]["seed"] for r in result] == [198, 199]
    assert {r["claimed"] for r in result} == {"sim-kimi-k2"}
    assert all(r["observations"][0]["probes"] == r["probes"] == 406 for r in result)
    with pytest.raises(ValueError, match="separate"):
        await evaluate(pairs, 1, [0], True, False, seed_start=99, reverse=True, history_seed=198)


async def test_in_process_web_job_history_and_bilingual_reports(tmp_path, monkeypatch):
    import io
    import shutil
    import subprocess

    import httpx
    from rich.console import Console

    import verityprobe.web.app as web
    from verityprobe import cli
    from verityprobe.models import VerificationReport

    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    monkeypatch.setitem(
        web.PROVIDER_PRESETS, "joint-mock", {"base_url": "mock://direct", "provider": "mock"}
    )
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(
        web,
        "UnifiedLLMClient",
        lambda: UnifiedLLMClient(mock_backend=SimulatedRelay(950007, 10, "sim-deepseek-v3")),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://testserver"
    ) as client:
        start = await client.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "mock://relay",
                "target_provider": "mock",
                "target_api_key": "sample-only",
                "target_model": "sim-gpt-flagship",
                "official_preset": "joint-mock",
                "official_api_key": "sample-direct",
                "depth": "standard",
                "adaptive": True,
            },
        )
        url = "/api/jobs/" + start.json()["job_id"]
        assert "completed" in (await client.get(url + "/events")).text
        payload = (await client.get(url + "/export?format=json")).json()
        md = (await client.get(url + "/export?format=markdown")).text
    report = VerificationReport.model_validate(payload)
    assert report.verdict == "SUSPICIOUS_MODIFIED" and report.probe_stats["total_calls"] == 406
    route = report.layers[0].details["routing"]
    assert route["supplement"]["joint"]["suspect"] and not route["supplement"]["suspect"]
    assert web._get_history().get_report(report.report_id).layers[0].details["routing"] == route
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=260, force_terminal=False))
    cli._render_report(report)
    for text in [stream.getvalue(), md]:
        assert "联合检查" in text
        assert "sample-direct" not in text and "sample-only" not in text
    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline renderer")
    code = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const report=JSON.parse(fs.readFileSync(0,"utf8"));
const el={classList:{remove(){}},scrollIntoView(){}};
const document={addEventListener(){},getElementById:()=>el};
const ctx=vm.createContext({report,document});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
for(const lang of ["zh","en"]){
  ctx.lang=lang;
  vm.runInContext("state.lang=lang;renderReport(report,'report')",ctx);
  assert.ok(el.innerHTML.includes(lang==="zh"?"联合检查":"joint check"));
  assert.ok(el.innerHTML.includes("0.006"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(web.STATIC_DIR / "app.js")],
        cwd=tmp_path,
        check=True,
        text=True,
        input=report_to_json(report),
    )
