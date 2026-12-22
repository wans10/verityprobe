"""The optional pooled control can only add a warning on comparable live samples."""

from __future__ import annotations

import copy
import json

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from typer.testing import CliRunner

from benchmarks.live_history import SimulatedRelay
from benchmarks.pooled_history import altered_history, evaluate
from benchmarks.transfer_gap import synthetic
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, ProtocolDNA, SingleTokenDistribution
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.routing import pooled_history_check, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict
from verityprobe.web.app import VerifyJobRequest, start_verify_job


def answers(changed=0, n=10):
    return {
        str(i): SingleTokenDistribution(
            probe_id=str(i),
            counts={str(i): n - 1, "rare": 1} if i < changed else {str(i): n},
            total_trials=n,
        )
        for i in range(18)
    }


def borderline(p=0.01):
    return {"available": True, "supplement": {"method": "history", "permutation_p": p}}


def test_pool_has_separate_counts_and_does_not_reuse_main_result():
    t, r, h = answers(7), answers(), answers(n=20)
    live = routing_test(t, r, supplemental=True, history=h)
    data = copy.deepcopy((t, r, h, live))
    check = pooled_history_check(t, r, h, live)
    assert (t, r, h, live) == data
    assert check["available"] and check["shared_prompts"] == 18
    assert check["target_answers"] == check["direct_answers"] == 180
    assert check["history_answers"] == 360
    assert check["num_probes"] == 7
    assert check["n_permutations"] == 4999 and check["threshold"] == 0.0002
    # One rare event on each of seven prompts. Chance of all seven landing
    # in the target after shuffling the 40 observations of each prompt.
    assert check["permutation_p"] == pytest.approx((10 / 40) ** 7, abs=0.001)
    assert check["suspect"] == (check["permutation_p"] <= check["threshold"])
    assert pooled_history_check(t, r, h, live) == check


@pytest.mark.parametrize("p", [None, 0, -1, float("nan"), float("inf"), 1.1, 0.001, 0.02501])
def test_live_signal_required(p):
    result = pooled_history_check(answers(7), answers(), answers(), borderline(p))
    assert not result["available"] and "permutation_p" not in result


def test_band_boundary_and_history_selection():
    t, r, h = answers(7), answers(), answers()
    assert pooled_history_check(t, r, h, borderline(0.025))["available"]
    assert not pooled_history_check(t, r, h, {**borderline(), "suspect": True})["available"]
    assert not pooled_history_check(t, r, h, routing_test(t, r, supplemental=True))["available"]
    assert pooled_history_check(t, r, {}, borderline())["reason"] == "no_history"
    assert not pooled_history_check(t, r, answers(n=21), borderline())["available"]
    for k in ("17", "16", "15"):
        h[k].counts = {"bad": 0}
    partial = pooled_history_check(t, r, h, borderline())
    assert partial["shared_prompts"] == 15 and partial["history_answers"] == 150
    h["14"].error_count = 1
    assert pooled_history_check(t, r, h, borderline())["reason"] == "insufficient_data"


def test_three_sets_must_be_independent():
    t, r, h = answers(7), answers(), answers()
    for duplicate in (t, r):
        with pytest.raises(ValueError, match="separate"):
            pooled_history_check(t, r, duplicate, borderline())
    h["1"] = r["1"].model_copy()
    with pytest.raises(ValueError, match="separate"):
        pooled_history_check(t, r, h, borderline())


def test_block_changed_or_overconcentrated_priors():
    t, r, h = answers(7), answers(), answers()
    for row in h.values():
        row.counts = {"different" + row.probe_id: 10}
    result = pooled_history_check(t, r, h, borderline())
    assert not result["available"] and result["reason"] == "history_drift"
    # A direct singleton excess may be visible even without a significant JSD.
    result = pooled_history_check(t, answers(7), answers(), borderline())
    assert not result["available"] and result["reason"] == "control_rarity"
    assert result["drift_p"] >= 0.05 and result["control_rare_p"] < 0.05


@pytest.mark.parametrize("reason", ["history_drift", "control_rarity", "outside_band"])
def test_skips_reported_without_alert(reason):
    t, r, h = answers(), answers(), answers()
    short = compare_single_token_profiles(t, r)
    live = routing_test(answers(7), r, supplemental=True, history=h)
    baseline = fuse_verification_verdict({**short, "routing": live}, {}, {}, ProtocolDNA())
    live["history_pool"] = {"available": False, "reason": reason, "drift_p": 0.002}
    result = fuse_verification_verdict({**short, "routing": live}, {}, {}, ProtocolDNA())
    assert result[:3] == baseline[:3]
    assert "合并" in result[3][0].summary_zh


async def replay(tmp_path, *, enroll=True, pool=True, unstable=False, depth="standard"):
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    model = "sim-gpt-flagship"
    direct = EndpointConfig(base_url="mock://direct", model=model, provider="mock")
    relay = direct.model_copy(update={"base_url": "mock://relay"})
    if enroll and not registry.list_profiles():
        async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=909801)) as client:
            await VerityProbeEngine(registry, client).enroll_official(direct, depth="deep")
    backend = SimulatedRelay(0, 10, "sim-deepseek-v3")
    async with UnifiedLLMClient(mock_backend=backend) as client:
        engine = VerityProbeEngine(registry, client)
        if unstable:
            original = engine.collect_fingerprint

            async def collect(ep, **kwargs):
                profile, stats = await original(ep, **kwargs)
                if ep is direct:
                    stats["within_scan"] = {"available": True, "suspect": True}
                return profile, stats

            engine.collect_fingerprint = collect
        return await engine.verify_live_ab(
            relay, direct, depth=depth, use_enrollment=not pool, pool_history=pool
        )


async def test_live_only_adds_retest_warning_and_keeps_real_denominators(tmp_path):
    before = await replay(tmp_path, pool=False)
    after = await replay(tmp_path)
    assert before.verdict == "VERIFIED_GENUINE"
    assert after.verdict == "SUSPICIOUS_MODIFIED"
    assert after.identification.reason == "distribution_shift"
    assert after.probe_stats["total_calls"] == before.probe_stats["total_calls"] == 406
    assert before.composite_similarity == after.composite_similarity
    assert before.closest_models == after.closest_models
    details = after.layers[0].details
    assert details["paired_answers"] == 180 and details["enrollment_weighting"] == "applied"
    route = details["routing"].copy()
    check = route.pop("history_pool")
    assert route == before.layers[0].details["routing"]
    assert check["suspect"] and check["history_answers"] == 360
    assert "历史合并检查" in report_to_markdown(after)
    assert "pooled check" in after.layers[0].summary_en
    assert (
        json.loads(report_to_json(after))["layers"][0]["details"]["routing"]["history_pool"]
        == check
    )
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(after)
    assert store.get_report(after.report_id).layers[0].details == details


async def test_live_fallback_and_bad_reference(tmp_path):
    missing = await replay(tmp_path, enroll=False)
    details = missing.layers[0].details
    assert details["enrollment_weighting"] == "no_compatible_profile"
    assert details["routing"]["supplement"]["method"] == "rare"
    assert details["routing"]["history_pool"]["reason"] == "no_history"
    ref = await replay(tmp_path, unstable=True)
    assert ref.verdict == "INCONCLUSIVE" and ref.similarity_status == "unstable_reference"
    assert ref.layers[0].details["routing"]["history_pool"]["reason"] == "unstable_reference"
    with pytest.raises(ValueError, match="History pooling"):
        await replay(tmp_path, depth="quick")


async def test_new_option_rejected_before_scheduling_or_calling():
    params = dict(target_base_url="mock://relay", target_model="gpt", target_api_key="test")
    assert not VerifyJobRequest(**params).pool_history
    with pytest.raises(ValidationError):
        VerifyJobRequest(**params, pool_history="false")
    for bad in ({"depth": "quick"}, {"mode": "registry"}):
        with pytest.raises(HTTPException, match="历史合并检查"):
            await start_verify_job(VerifyJobRequest(**params, **bad, pool_history=True))
    args = [
        "verify",
        "--base-url",
        "mock://relay",
        "--model",
        "gpt",
        "--api-key",
        "test",
        "--pool-history",
    ]
    for extra in ([], ["--official-provider", "openai", "--depth", "quick"]):
        reply = CliRunner().invoke(cli.app, [*args, *extra])
        assert reply.exit_code != 0 and "标准或深度实时对照" in reply.output


def test_offline_replay_controls_and_prior_stress():
    prior = {"a": ["A", "B", "B", "A", "A", "C"]}
    alternate = {"a": ["Z"] * 6}
    assert altered_history(prior, alternate, "cache") == {"a": ["A", "A", "B", "B", "A", "A"]}
    assert altered_history(prior, alternate, "constant") == {"a": ["A"] * 6}
    assert altered_history(prior, alternate, "drift") == {"a": ["Z", "B", "B", "A", "A", "Z"]}
    rows = list(synthetic("original", 300, 1))
    controls, changed = evaluate([rows[0], rows[0], rows[1]], [0, 10])
    assert controls["trials"] == 2 and changed["trials"] == 3
    assert not controls["lost"] and not changed["lost"]
    with pytest.raises(ValueError, match="unmodified"):
        evaluate(rows, [5], "cache")


@pytest.fixture
def mock_controls(tmp_path, monkeypatch):
    import verityprobe.web.app as web

    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    monkeypatch.setitem(
        cli.PROVIDER_PRESETS, "offline-pool", {"base_url": "mock://direct", "provider": "mock"}
    )
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(registry))
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    return web


def test_cli_pool_implies_weighting_with_safe_fallback(tmp_path, mock_controls):
    output = tmp_path / "report.json"
    reply = CliRunner().invoke(
        cli.app,
        [
            "verify",
            "--base-url",
            "mock://relay",
            "--api-key",
            "mock",
            "--provider",
            "mock",
            "--model",
            "sim-gpt-flagship",
            "--official-provider",
            "offline-pool",
            "--official-key",
            "fake",
            "--pool-history",
            "--json-out",
            str(output),
        ],
    )
    assert reply.exit_code == 0, reply.output
    short = json.loads(output.read_text())["layers"][0]["details"]
    assert short["enrollment_weighting"] == "no_compatible_profile"
    assert short["routing"]["history_pool"]["reason"] == "no_history"


async def test_web_pool_on_its_own_and_exports(tmp_path, mock_controls, monkeypatch):
    import httpx

    await replay(tmp_path, pool=False)
    monkeypatch.setattr(
        mock_controls,
        "UnifiedLLMClient",
        lambda: UnifiedLLMClient(mock_backend=SimulatedRelay(0, 10, "sim-deepseek-v3")),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_controls.app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "mock://relay",
                "target_provider": "mock",
                "target_api_key": "example-only",
                "target_model": "sim-gpt-flagship",
                "official_preset": "offline-pool",
                "official_api_key": "example-direct",
                "pool_history": True,
                "depth": "standard",
            },
        )
        url = "/api/jobs/" + response.json()["job_id"]
        assert "completed" in (await client.get(url + "/events")).text
        payload = (await client.get(url + "/export?format=json")).json()
        assert payload["probe_stats"]["total_calls"] == 406
        assert payload["layers"][0]["details"]["routing"]["history_pool"]["suspect"]
        assert "历史合并检查" in (await client.get(url + "/export?format=markdown")).text


async def test_new_budget_does_not_use_history_seed_as_live_seed():
    from benchmarks.live_history import evaluate as live_evaluate

    with pytest.raises(ValueError, match="separate"):
        await live_evaluate(
            [], 1, [0], False, False, seed_start=12, history_seed=12, pool_history=True
        )
