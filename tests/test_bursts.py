"""Time ordering, quality, reporting and routing controls for the opt-in scan."""

from __future__ import annotations

import io
import json
from collections import Counter

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from rich.console import Console
from typer.testing import CliRunner

from benchmarks.burst_replay import evaluate, inject, shuffled
from benchmarks.live_bursts import ScheduledRelay
from verityprobe import cli
from verityprobe.bursts import _windows, burst_test
from verityprobe.engine import VerityProbeEngine, _defer_attribution
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, ProtocolDNA
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.stats import fuse_verification_verdict
from verityprobe.web.app import VerifyJobRequest, start_verify_job


def steady(m=18, n=10):
    return {f"k{i}": [f"answer{i}"] * n for i in range(m)}


def clustered(m=18, n=10):
    rows = steady(m, n)
    for i in range(m // 2):
        rows[f"k{i}"][4] = f"alternate{i}"
    return rows


@pytest.mark.parametrize(("m", "n"), [(18, 10), (24, 20)])
def test_only_order_changes_and_each_side_is_checked(m, n):
    t = clustered(m, n)
    r = steady(m, n)
    baseline = burst_test(t, r)
    assert baseline["available"] and baseline["target"]["suspect"]
    assert baseline["n_permutations"] == 4999 and baseline["threshold"] == 0.0002
    assert baseline["target"]["permutation_p"] == 0.0002
    assert baseline["reference"] == {"permutation_p": 1.0, "suspect": False}
    assert baseline == burst_test(t, r)
    assert baseline["target"] == burst_test(r, t)["reference"]
    randomized = shuffled(t, "shuffle")
    assert all(Counter(t[k]) == Counter(randomized[k]) for k in t)
    assert not burst_test(randomized, r)["target"]["suspect"]
    assert "first_slot" not in baseline["reference"]
    # Include a burst touching the right edge, even with a non-divisible stride.
    starts, ends = _windows(m, n)
    pairs = set(zip(starts, ends, strict=True))
    assert len(pairs) == len(starts) == baseline["windows"]
    for size in (m // 2, m, m * 2):
        assert (0, size) in pairs and (m * n - size, m * n) in pairs
    assert "alternate" not in json.dumps(baseline)


def test_scan_corrects_for_all_locations_and_ties():
    # Three rare answers in columns 0,2,4 maximize a five-slot sum exactly
    # when aligned in ANY round. Probability 10 / 10**3, not 1 / 10**3.
    a, b = steady(10), steady(10)
    for i in (0, 2, 4):
        a[f"k{i}"][0] = "rare"
    m = burst_test(a, b)
    assert m["target"]["permutation_p"] == pytest.approx(0.01, abs=0.008)
    assert not m["target"]["suspect"]
    assert burst_test(b, steady(10))["target"]["permutation_p"] == 1.0


def test_quality_gates_preserve_positions_and_exclude_invalid_prompts():
    a, b = clustered(), steady()
    assert not burst_test({}, {})["available"]
    assert not burst_test(a, a)["available"]
    assert not burst_test(a, dict(reversed(list(b.items()))))["available"]
    assert not burst_test(steady(10, 5), steady(10, 5))["available"]
    for i in (15, 16, 17):
        b[f"k{i}"][:3] = [""] * 3
    assert burst_test(a, b)["num_probes"] == 15
    b["k14"][:3] = [""] * 3
    assert not burst_test(a, b)["available"]
    b["k14"].pop()
    assert not burst_test(a, b)["available"]


def test_offline_replay_preserves_missingness_quota_and_control_denominator():
    original = steady()
    other = {k: ["sub"] * 10 for k in original}
    for rate in (0, 5, 10, 25):
        changed = inject(original, other, "seed", rate)
        positions = [
            j * 18 + i for j in range(10) for i, k in enumerate(changed) if changed[k][j] == "sub"
        ]
        assert len(positions) == round(180 * rate / 100)
        if positions:
            assert positions == list(range(positions[0], positions[0] + len(positions)))
    changed["k0"][3] = ""
    shuffled_answers = shuffled(changed, "a")
    assert not shuffled_answers["k0"][3]
    assert all(Counter(changed[k]) == Counter(shuffled_answers[k]) for k in changed)
    empty = {k: [""] * 10 for k in original}
    rows = [(tag, "shared", "a", "f", {}, empty, original, other) for tag in ("x", "y")]
    control, run, mixed = evaluate(rows, [0, 5, 5])
    assert control["trials"] == 1
    assert run["trials"] == mixed["trials"] == 2
    assert run["after_inconclusive"] == 2
    assert run["available"] == run["after"] == 0


async def replay(
    tmp_path, *, reverse=False, enabled=True, adaptive=False, depth="standard", mismatch=False
):
    name = "sim-gpt-flagship"
    official = EndpointConfig(base_url="mock://direct", provider="mock", model=name)
    relay = official.model_copy(update={"base_url": "mock://relay"})
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    backend = ScheduledRelay(11, 5, "sim-deepseek-v3", name)
    async with UnifiedLLMClient(mock_backend=backend) as client:
        if mismatch:
            settings = client.sampling_settings
            client.sampling_settings = lambda ep: {
                **settings(ep),
                "supports_temperature": ep is official,
            }
        engine = VerityProbeEngine(registry, client)
        endpoints = (official, relay) if reverse else (relay, official)
        result = await engine.verify_live_ab(
            *endpoints, check_bursts=enabled, adaptive=adaptive, depth=depth
        )
    return result


async def test_live_optional_signal_has_no_extra_vote_or_calls(tmp_path, monkeypatch):
    baseline = await replay(tmp_path, enabled=False)
    report = await replay(tmp_path, adaptive=True)
    assert baseline.verdict == "VERIFIED_GENUINE"
    assert "burst" not in baseline.layers[0].details
    assert report.verdict == "SUSPICIOUS_MODIFIED"
    assert report.probe_stats["total_calls"] == baseline.probe_stats["total_calls"] == 406
    details = report.layers[0].details
    assert details["routing"] == baseline.layers[0].details["routing"]
    assert "followup" not in details["routing"]
    assert details["burst"]["target"]["suspect"]
    assert _defer_attribution(details, report.verdict)
    assert report.composite_similarity == baseline.composite_similarity
    assert report.layers[0].status == "warn"
    assert "Rare relay answers clustered" in report.summary_en
    assert "缓存" in report.summary_zh
    assert "scheduled short-answer slots" in report.layers[0].summary_en
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=400, force_terminal=False))
    cli._render_report(report)
    for text in (stream.getvalue(), report_to_markdown(report), report_to_json(report)):
        assert "短时集中检查" in text and "19–27" in text
    payload = json.loads(report_to_json(report))
    assert "ordered_answers" not in str(payload) and "rounds" not in str(payload["probe_stats"])
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.get_report(report.report_id).layers[0].details["burst"] == details["burst"]


async def test_reference_cluster_is_inconclusive_and_blocks_retest(tmp_path):
    report = await replay(tmp_path, reverse=True, adaptive=True)
    assert report.verdict == "INCONCLUSIVE"
    assert report.reference_info["unstable_answers"]
    assert report.similarity_status == "unstable_reference"
    assert json.loads(report_to_json(report))["composite_similarity"] is None
    assert report.layers[0].details["burst"]["reference"]["suspect"]
    assert "官方对照" in report.summary_zh and "前后半段" not in report.summary_zh
    assert report.probe_stats["total_calls"] == 406


async def test_invalid_settings_and_insufficient_data_take_precedence(tmp_path):
    report = await replay(tmp_path, mismatch=True)
    assert report.verdict == "INCONCLUSIVE"
    assert report.layers[0].details["burst"] == {"available": False}
    assert "已跳过" in report.layers[0].summary_zh
    short = {"sufficient_data": False, "burst": burst_test(clustered(), steady())}
    assert fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="standard or deep"):
        await replay(tmp_path, depth="quick")


async def test_cli_web_modes_are_explicit_and_fail_before_scheduling():
    params = dict(target_base_url="mock://relay", target_api_key="mock", target_model="gpt")
    assert not VerifyJobRequest(**params).check_bursts
    with pytest.raises(ValidationError):
        VerifyJobRequest(**params, check_bursts="false")
    for invalid in ({"mode": "registry"}, {"depth": "quick"}):
        with pytest.raises(HTTPException, match="短时集中"):
            await start_verify_job(VerifyJobRequest(**params, **invalid, check_bursts=True))
    runner = CliRunner()
    args = [
        "verify",
        "--base-url",
        "mock://relay",
        "--model",
        "gpt",
        "--api-key",
        "mock",
        "--check-bursts",
    ]
    for extra in ([], ["--official-provider", "openai", "--depth", "quick"]):
        result = runner.invoke(cli.app, [*args, *extra])
        assert result.exit_code != 0 and "标准或深度实时对照" in result.output


@pytest.fixture
def mock_provider(tmp_path, monkeypatch):
    import verityprobe.web.app as web

    preset = {"provider": "mock", "base_url": "mock://direct", "label_zh": "模拟对照"}
    monkeypatch.setitem(cli.PROVIDER_PRESETS, "test-burst", preset)
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(registry))
    return web


def test_cli_successful_opt_in_exports_evidence(mock_provider, tmp_path):
    output = tmp_path / "result.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "verify",
            "--base-url",
            "mock://relay",
            "--provider",
            "mock",
            "--api-key",
            "fake-test-key",
            "--model",
            "sim-gpt-flagship",
            "--official-provider",
            "test-burst",
            "--official-key",
            "fake-official",
            "--check-bursts",
            "--json-out",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(output.read_text())
    assert data["layers"][0]["details"]["burst"]["available"]
    assert data["probe_stats"]["total_calls"] == 406


async def test_web_job_and_exports_deep(mock_provider):
    import httpx

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_provider.app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "mock://relay",
                "target_api_key": "test-key",
                "target_provider": "mock",
                "target_model": "sim-gpt-flagship",
                "official_preset": "test-burst",
                "official_api_key": "test-direct-key",
                "depth": "deep",
                "check_bursts": True,
                "use_enrollment": True,
            },
        )
        assert response.status_code == 200
        job_url = "/api/jobs/" + response.json()["job_id"]
        events = await client.get(job_url + "/events")
        assert "completed" in events.text
        result = (await client.get(job_url)).json()["result"]
        assert result["probe_stats"]["total_calls"] == 1008
        details = result["layers"][0]["details"]
        assert details["burst"]["total_slots"] == 480
        assert details["enrollment_weighting"] == "no_compatible_profile"
        assert "Burst screen" in result["layers"][0]["summary_en"]
        assert "短时集中检查" in (await client.get(job_url + "/export?format=markdown")).text
        exported = await client.get(job_url + "/export?format=json")
        assert exported.json()["layers"][0]["details"]["burst"] == details["burst"]


async def test_renderer_explains_order_in_both_languages(tmp_path):
    import shutil
    import subprocess

    from verityprobe.web.app import STATIC_DIR

    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline renderer")
    report = await replay(tmp_path)
    code = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const report=JSON.parse(fs.readFileSync(0,"utf8"));
const el={classList:{remove(){}},scrollIntoView(){}};
const document={addEventListener(){},getElementById:()=>el};
const ctx=vm.createContext({document,report});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
for (const lang of ["zh","en"]) {
  ctx.lang=lang;
  vm.runInContext("state.lang=lang;renderReport(report,'result')",ctx);
  assert.ok(el.innerHTML.includes(lang==="zh"?"并发请求":"Concurrent requests"));
  assert.ok(el.innerHTML.includes("19–27"));
  assert.ok(el.innerHTML.includes(lang==="zh"?"缓存":"caching"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(STATIC_DIR / "app.js")],
        check=True,
        input=report_to_json(report),
        text=True,
    )
