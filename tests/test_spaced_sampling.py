"""Fixed-budget split timing, failure cleanup, quality and offline scheduling controls."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from benchmarks import spaced_sampling as replay
from benchmarks.live_focus import SlotRelay
from verityprobe import schedule
from verityprobe.bursts import _windows, burst_test
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown, similarity_text
from verityprobe.routing import within_scan_drift
from verityprobe.web.app import VerifyJobRequest, start_verify_job

MODEL = "sim-gpt-flagship"
DIRECT = EndpointConfig(model=MODEL, base_url="mock://direct", provider="mock")
RELAY = DIRECT.model_copy(update={"base_url": "mock://relay"})
FORM = dict(
    target_base_url=RELAY.base_url,
    target_api_key="mock-only",
    target_model=MODEL,
    target_provider="mock",
    official_preset="offline-spaced",
    official_api_key="mock-direct",
)


@pytest.fixture
def reg(tmp_path):
    return FingerprintRegistry(tmp_path / "official", tmp_path / "user")


@pytest.fixture
def pauses(monkeypatch):
    calls = []

    async def skip(seconds):
        calls.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(schedule, "asyncio", SimpleNamespace(Barrier=asyncio.Barrier, sleep=skip))
    return calls


@pytest.mark.parametrize("delay", [True, False, 1.5, -1, 3601, "30", None])
async def test_delay_checked_before_preflight(delay, reg, monkeypatch):
    engine = VerityProbeEngine(reg)

    def fail(*args):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(engine.client, "list_models", fail)
    with pytest.raises(ValueError, match="split_delay"):
        await engine.verify_live_ab(RELAY, DIRECT, split_delay=delay)
    with pytest.raises(ValidationError):
        VerifyJobRequest(**FORM, split_delay=delay)


async def test_pause_only_for_live_standard_and_deep(reg):
    assert VerifyJobRequest(**FORM).split_delay == 0
    for bad in [dict(mode="registry"), dict(depth="quick")]:
        with pytest.raises(HTTPException, match="分时采样"):
            await start_verify_job(VerifyJobRequest(**FORM, split_delay=1, **bad))
    with pytest.raises(ValueError, match="standard or deep"):
        await VerityProbeEngine(reg).verify_live_ab(RELAY, DIRECT, depth="quick", split_delay=1)


@pytest.mark.parametrize(
    ("depth", "focus", "calls", "sizes"),
    [
        ("standard", False, 406, [90, 90]),
        ("standard", True, 406, [84, 96]),
        ("deep", False, 1008, [240, 240]),
    ],
)
async def test_both_endpoints_reach_each_boundary_before_resuming(
    reg, pauses, depth, focus, calls, sizes
):
    finished = Counter()
    started = Counter()
    events = []

    class Uneven(MockLLMBackend):
        async def complete(self, endpoint, prompt, **kw):
            key = endpoint.base_url
            if endpoint == DIRECT:
                await asyncio.sleep(0)
            if kw["probe_kind"] == "single_token":
                assert finished["other"] == calls - 2 * sum(sizes)
                if started[key] >= sizes[0]:
                    assert (
                        pauses == [3600]
                        and min(finished[ep.base_url] for ep in [RELAY, DIRECT]) >= sizes[0]
                    )
                else:
                    assert not pauses
                started[key] += 1
            response = await super().complete(endpoint, prompt, **kw)
            if kw["probe_kind"] == "single_token":
                finished[key] += 1
            else:
                finished["other"] += 1
            return response

    async with UnifiedLLMClient(mock_backend=Uneven(seed=544)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(
            RELAY, DIRECT, split_delay=3600, depth=depth, focused=focus, progress_cb=events.append
        )
    assert report.probe_stats["total_calls"] == calls
    assert started == {ep.base_url: sum(sizes) for ep in (DIRECT, RELAY)}
    assert pauses == [3600]
    (pause,) = [e for e in events if "pause_seconds" in e]
    assert pause["done"] == calls - 2 * sizes[1] and pause["total"] == calls
    assert [e["done"] for e in events if "pause_seconds" not in e] == list(range(calls + 1))
    split = report.layers[0].details["split"]
    assert [r["attempts_per_side"] for r in split["windows"]] == sizes
    assert [r["paired_answers"] for r in split["windows"]] == sizes
    assert split["sufficient_data"]
    assert "分时采样" in report_to_markdown(report)
    assert "Spaced sampling" in report_to_json(report)
    assert all("permutation_p" not in r for r in split["windows"])


async def test_real_one_second_wait_confirms_no_early_calls(reg):
    observed = []

    class Clock(MockLLMBackend):
        async def complete(self, endpoint, prompt, **kw):
            if kw["probe_kind"] == "single_token":
                observed.append((endpoint.base_url, time.monotonic()))
            return await super().complete(endpoint, prompt, **kw)

    async with UnifiedLLMClient(mock_backend=Clock(seed=1)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(RELAY, DIRECT, split_delay=1)
    assert len(observed) == 360 and observed[180][1] - observed[179][1] >= 0.99
    assert report.layers[0].details["split"]["elapsed_seconds"] >= 0.99


async def test_adaptive_batch_never_waits_again_or_changes_budget(reg, pauses):
    results = []
    for delay in (0, 30):
        backend = SlotRelay(1, MODEL, "sim-deepseek-v3", 5)
        async with UnifiedLLMClient(mock_backend=backend) as client:
            result = await VerityProbeEngine(reg, client).verify_live_ab(
                RELAY, DIRECT, focused=True, adaptive=True, split_delay=delay
            )
        assert result.probe_stats["total_calls"] == 606
        assert ("split" in result.layers[0].details) == bool(delay)
        results.append(result.layers[0].details["routing"])
    assert results[0] == results[1] and pauses == [30]


def test_odd_batch_uses_all_fifteen_slots(monkeypatch):
    from verityprobe import routing

    sizes = []

    def capture(a, b):
        sizes.append((a["k"].total_trials, b["k"].total_trials, b["k"].counts.get("middle")))
        return {"sufficient_data": False}

    monkeypatch.setattr(routing, "compare_single_token_profiles", capture)
    series = {"k": ["x"] * 7 + ["middle"] + ["y"] * 7}
    within_scan_drift(series)
    within_scan_drift(series, spaced=True)
    assert sizes == [(7, 7, None), (7, 8, 1)]


@pytest.mark.parametrize(
    ("side", "is_first"), [(RELAY, True), (RELAY, False), (DIRECT, True), (DIRECT, False)]
)
async def test_failed_window_cannot_hide_behind_valid_aggregate(
    reg, pauses, side, is_first, tmp_path
):
    class Partial(MockLLMBackend):
        n = 0

        async def complete(self, endpoint, prompt, **kw):
            r = await super().complete(endpoint, prompt, **kw)
            if kw["probe_kind"] == "single_token" and endpoint == side:
                self.n += 1
                if (self.n <= 90) == is_first and (self.n - 1) % 90 < 54:
                    r.text = ""
            return r

    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=701)) as client:
        await VerityProbeEngine(reg, client).enroll_official(DIRECT, family="openai")
    async with UnifiedLLMClient(mock_backend=Partial(seed=701)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(
            RELAY,
            DIRECT,
            split_delay=30,
            adaptive=True,
            check_bursts=True,
        )
    short = report.layers[0].details
    assert short["sufficient_data"] and short["coverage"] >= 0.60
    w = short["split"]["windows"][0 if is_first else 1]
    # Two surviving replies per prompt do not meet the three-reply pairing gate.
    assert w["target_valid_rate"] == (0.4 if side == RELAY else 1.0)
    assert w["ref_valid_rate"] == (0.4 if side == DIRECT else 1.0)
    assert not w["sufficient_data"] and w["coverage"] == 0 and w["paired_answers"] == 0
    assert report.verdict == "INCONCLUSIVE" and report.similarity_status == "insufficient_windows"
    assert (
        report.identification is None and not report.closest_models and not report.closest_families
    )
    assert report.probe_stats["total_calls"] == 406
    assert report.composite_similarity is None and "时段" in similarity_text(report)
    assert not short["routing"].get("followup")
    hist = HistoryStore(tmp_path / "history.json")
    hist.add_report(report)
    (row,) = hist.list_summaries()
    assert row["split_delay"] == 30 and row["composite_similarity"] is None
    assert hist.get_report(report.report_id).similarity_status == "insufficient_windows"


@pytest.mark.parametrize("delay", [0, 30])
@pytest.mark.parametrize("kind", ["tokenizer", "behavioral", "hard", "single_token"])
async def test_exceptions_leave_no_queued_calls_or_stranded_peer(reg, delay, kind):
    class Failing(MockLLMBackend):
        n = 0

        async def complete(self, endpoint, prompt, **kw):
            if kw["probe_kind"] == kind and endpoint == RELAY:
                self.n += 1
                if self.n == 1:
                    raise RuntimeError("mock interrupted")
                await asyncio.sleep(0.01)
            return await super().complete(endpoint, prompt, **kw)

    backend = Failing(seed=4)
    async with UnifiedLLMClient(mock_backend=backend) as client:
        workers = asyncio.all_tasks()
        with pytest.raises(RuntimeError, match="mock interrupted"):
            async with asyncio.timeout(2):
                await VerityProbeEngine(reg, client, concurrency=1).verify_live_ab(
                    RELAY, DIRECT, split_delay=delay
                )
        at_return = backend.n
        assert not (asyncio.all_tasks() - workers)
        await asyncio.sleep(0.02)
        assert backend.n == at_return


async def test_cancel_during_pause_does_not_start_second_batch(reg):
    event = asyncio.Event()
    events = []

    def progress(evt):
        events.append(evt)
        if evt.get("pause_seconds"):
            event.set()

    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=7)) as client:
        workers = asyncio.all_tasks()
        engine = VerityProbeEngine(reg, client)
        task = asyncio.create_task(
            engine.verify_live_ab(RELAY, DIRECT, split_delay=60, progress_cb=progress)
        )
        await asyncio.wait_for(event.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events[-1]["done"] == 226 and not (asyncio.all_tasks() - workers)


def test_cross_pause_bursts_and_layout_boundaries():
    for width, n in [(18, 10), (12, 15), (24, 20)]:
        starts, ends = _windows(width, n, spaced=True)
        cut = width * (n // 2)
        assert not np.any((starts < cut) & (ends > cut))
        assert cut in starts and cut in ends and 0 in starts and n * width in ends
    direct = {str(k): [str(k)] * 10 for k in range(18)}
    for start in (0, 87, 90):
        relay = {k: v.copy() for k, v in direct.items()}
        for j in range(start, start + 9):
            relay[str(j % 18)][j // 18] = "other"
        scan = burst_test(relay, direct, spaced=True)
        assert scan["target"]["suspect"] == (start != 87)
        if start == 87:
            assert burst_test(relay, direct)["target"]["suspect"]


def test_activity_model_and_equal_budget():
    t = {str(i): ["a"] * 10 for i in range(18)}
    other = {k: ["b"] * 10 for k in t}
    combined = replay.route(t, other, "x", 25, [True, True])
    first = replay.route(t, other, "x", 25, [True, False])
    second = replay.route(t, other, "x", 25, [False, True])
    assert all(first[k][:5] + second[k][5:] == combined[k] for k in t)
    states = {
        k: Counter(trials=1, alerts=int("1" in k or k == "on"))
        for k in ("00", "01", "10", "11", "off", "on")
    }
    assert replay.expected(states, 5, 100)["alerts"] == dict(
        single=0.05, unchanged=0.05, independent=0.0975
    )
    with pytest.raises(ValueError):
        replay.expected(states, 30, 25)
    t["0"] = ["a"]
    with pytest.raises(ValueError):
        replay.route(t, other, "x", 25, [True, True])
    assert schedule.window_quality(t, other) == []


def test_null_controls_are_deduplicated_and_failures_retained():
    missing = {str(k): [""] * 10 for k in range(18)}
    rows = [(n, "shared", "m", "f", {}, missing, missing, missing) for n in ("a", "b")]
    out = replay.evaluate(rows)
    for row in out["stationary"]:
        assert row["trials"] == row["inconclusive"] == (1 if row["rate"] == 0 else 2)
    assert all(row["inconclusive"]["independent"] == 1 for row in out["intermittent"])


@pytest.fixture
def service(reg, monkeypatch, tmp_path):
    import verityprobe.web.app as app
    from verityprobe import cli

    monkeypatch.setitem(
        cli.PROVIDER_PRESETS, "offline-spaced", dict(base_url=DIRECT.base_url, provider="mock")
    )
    monkeypatch.setattr(app, "_JOBS", {})
    monkeypatch.setattr(app, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(app, "_get_registry", lambda: reg)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(reg))
    return app


def test_cli_bounded_wait_and_legacy_default(tmp_path, service, pauses):
    from typer.testing import CliRunner

    from verityprobe import cli

    out = tmp_path / "result.json"
    args = [
        "verify",
        "--base-url",
        RELAY.base_url,
        "--api-key",
        "mock-key",
        "--model",
        MODEL,
        "--provider",
        "mock",
        "--json-out",
        str(out),
    ]
    official = ["--official-provider", "offline-spaced", "--official-key", "mock-direct"]
    runner = CliRunner()
    for bad in ([], [*official, "--depth", "quick"]):
        assert runner.invoke(cli.app, args + bad + ["--split-delay", "1"]).exit_code == 2
    for bad in ("1.5", "-1", "3601"):
        assert runner.invoke(cli.app, args + official + ["--split-delay", bad]).exit_code == 2
    for delay in (0, 60):
        res = runner.invoke(
            cli.app, args + official + (["--split-delay", str(delay)] if delay else [])
        )
        assert res.exit_code == 0, res.output
        data = json.loads(out.read_text())
        assert data["probe_stats"]["total_calls"] == 406
        assert ("split" in data["layers"][0]["details"]) == bool(delay)
        if delay:
            assert "分时采样" in "".join(res.output.split())
    assert pauses == [60]


async def test_web_progress_and_history(service, pauses):
    import httpx

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.app), base_url="http://testserver"
    ) as client:
        for bad in (True, 30.5, "30", -1, 3601):
            assert (
                await client.post("/api/jobs/verify", json={**FORM, "split_delay": bad})
            ).status_code == 422
        assert not service._JOBS
        response = await client.post(
            "/api/jobs/verify",
            json={**FORM, "split_delay": 300, "focused": True, "check_bursts": True},
        )
        path = "/api/jobs/" + response.json()["job_id"]
        events = (await client.get(path + "/events")).text
        assert "completed" in events and events.count('"pause_seconds": 300') == 1
        report = (await client.get(path + "/export?format=json")).json()
        assert report["probe_stats"]["total_calls"] == 406
        short = report["layers"][0]["details"]
        assert short["burst"]["available"] and short["split"]["delay_seconds"] == 300
        assert "分时采样" in (await client.get(path + "/export?format=markdown")).text
        (item,) = (await client.get("/api/history")).json()["items"]
        assert item["split_delay"] == 300 and item["focused"]
        assert "ordered_answers" not in service.HISTORY_FILE.read_text()
        assert "mock-only" not in service.HISTORY_FILE.read_text()
        assert "mock-direct" not in service.HISTORY_FILE.read_text()
    assert pauses == [300]


def test_web_form_countdown_cleanup_and_bilingual_history(service):
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Need Node.js")
    html = (service.STATIC_DIR / "index.html").read_text()
    assert html.count('id="vSplitDelay"') == 1
    assert '<option value="0" selected data-i18n="split_off">' in html
    script = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const els={}, jobs=[], timers=new Map();
let mode="live_ab", boot, es, now=0, id=0;
function el(name){
  return els[name]??={listeners:{},checked:false,value:"",classList:{add(){},remove(){},toggle(){}},
    addEventListener(k,f){this.listeners[k]=f},scrollIntoView(){},querySelectorAll(){return []}};
}
const ctx=vm.createContext({
  document:{getElementById:el,querySelectorAll(){return []},querySelector(){return {value:mode}},addEventListener(n,f){boot=f}},
  fetch:async(url,opt)=>{ if(url==="/api/jobs/verify"){jobs.push(JSON.parse(opt.body)); throw Error("mock");}
      return {ok:true,json:async()=>({})}},
  performance:{now:()=>now},setInterval(fn){timers.set(++id,fn);return id},clearInterval(id){timers.delete(id)},
  EventSource:class {constructor(){es=this}close(){}}
});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
vm.runInContext("setGaugeProgress=startStopwatch=stopStopwatch=loadProfiles=loadHistory=loadPresets=()=>{}",ctx);
const depth=el("vDepth"),pause=el("vSplitDelay");
depth.value="standard";pause.value="0";boot();
async function submit(expected) {
  await el("verifyForm").listeners.submit({preventDefault(){}});
  assert.equal(jobs.at(-1).split_delay,expected);
}
(async()=>{
  await submit(0);
  pause.value="300"; await submit(300);
  mode="registry";await submit(0);
  mode="live_ab";depth.value="quick";depth.listeners.change();
  assert.equal(pause.value,"0"); assert.ok(pause.disabled);await submit(0);
  depth.value="deep";depth.listeners.change();pause.value="900";await submit(900);
  for(const lang of ["zh","en"]){
    ctx.lang=lang;
    vm.runInContext('state.lang=lang;streamJob("job","verify",()=>{})',ctx);
    const send=o=>es.onmessage({data:JSON.stringify({type:"progress",...o})});
    await send({pause_seconds:30});
    assert.equal(timers.size,1);
    assert.ok(el("verifyProgressText").textContent.includes("30"));
    now+=12000;
    timers.forEach(fn=>fn());
    assert.ok(el("verifyProgressText").textContent.includes("18"));
    await send({message:"resumed"});
    assert.equal(timers.size,0);
    assert.equal(el("verifyProgressText").textContent,"resumed");
    await send({pause_seconds:30});es.onerror();
    assert.equal(timers.size,0);
    const label=vm.runInContext('historyModeLabel({mode:"live_ab",focused:true,split_delay:300})',ctx);
    assert.ok(label.includes("300") && label.includes(lang==="zh"?"集中采样":"Focused"));
    assert.ok(!vm.runInContext('historyModeLabel({mode:"live_ab"})',ctx).includes("300"));
  }
})().catch(e=>{console.error(e); process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(service.STATIC_DIR / "app.js")], check=True)


@pytest.mark.parametrize("switched", ["relay", "both"])
async def test_whole_second_window_changes_backend(reg, pauses, switched):
    class Switch(MockLLMBackend):
        async def complete(self, endpoint, prompt, **kw):
            original = endpoint
            if pauses and (switched == "both" or original == RELAY):
                endpoint = endpoint.model_copy(update={"model": "sim-deepseek-v3"})
            r = await super().complete(endpoint, prompt, **kw)
            r.prompt_tokens = r.completion_tokens = r.response_id = r.system_fingerprint = None
            r.echoed_model = original.model
            return r

    async with UnifiedLLMClient(mock_backend=Switch(seed=24)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(
            RELAY, DIRECT, split_delay=60, adaptive=True
        )
    assert report.probe_stats["total_calls"] == 406 and pauses == [60]
    if switched == "relay":
        assert report.verdict in replay.ALERTS
    else:
        assert report.verdict == "INCONCLUSIVE"
        assert report.similarity_status == "unstable_reference"


@pytest.mark.parametrize(
    ("p", "excess", "suspect"),
    [(0.004, 0.1017, True), (0.005, 0.06, True), (0.006, 0.25, False), (0.001, 0.0599, False)],
)
def test_control_guard_is_one_sided_and_does_not_change_original_drift(p, excess, suspect):
    drift = {"available": True, "permutation_p": p, "excess_jsd": excess, "suspect": False}
    updated = schedule.reference_guard(drift)
    assert updated["threshold"] == 0.005 and updated["suspect"] is suspect
    assert not drift["suspect"] and "threshold" not in drift
    assert schedule.reference_guard({"available": False}) == {"available": False}


async def test_joint_change_requires_retesting_with_stable_reference(reg):
    from benchmarks.live_spaced import Switch

    direct = DIRECT.model_copy(update={"model": "sim-doubao-pro"})
    relay = direct.model_copy(update={"base_url": "mock://relay"})
    backend = Switch(287009, "sim-kimi-k2", "both")
    from unittest.mock import patch

    async with UnifiedLLMClient(mock_backend=backend) as client:
        with patch.object(
            schedule, "asyncio", SimpleNamespace(Barrier=asyncio.Barrier, sleep=backend.pause)
        ):
            report = await VerityProbeEngine(reg, client).verify_live_ab(
                relay, direct, split_delay=30
            )
    data = report.layers[0].details
    assert data["reference_window"]["suspect"] and data["within_scan"]["suspect"]
    assert data["reference_window"] == report.probe_stats["official"]["within_scan"]
    assert report.verdict == "INCONCLUSIVE" and report.similarity_status == "unstable_reference"
    assert report.composite_similarity is None


async def test_weak_window_keeps_independent_swap_warning(reg, pauses):
    class PartialSwap(MockLLMBackend):
        n = 0

        async def complete(self, endpoint, prompt, **kwargs):
            response = await super().complete(endpoint, prompt, **kwargs)
            if endpoint.base_url == RELAY.base_url and kwargs["probe_kind"] == "single_token":
                self.n += 1
                if self.n <= 54:
                    response.text = ""
            return response

    other = RELAY.model_copy(update={"model": "sim-deepseek-v3"})
    async with UnifiedLLMClient(mock_backend=PartialSwap(seed=924)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(other, DIRECT, split_delay=60)
    assert report.verdict in replay.ALERTS
    assert not report.layers[0].details["split"]["sufficient_data"]
    assert "目标有效率 40%" in report_to_markdown(report)


def test_expectation_requires_balanced_windows():
    states = {k: Counter(trials=1) for k in ("00", "01", "10", "11", "off", "on")}
    states["01"]["trials"] = 2
    with pytest.raises(ValueError, match="denominators"):
        replay.expected(states, 5, 100)
