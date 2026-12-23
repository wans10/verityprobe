"""Exercise the real enrollment engine and retry loops using only local transports."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from decimal import Decimal

import httpx
import pytest

import verityprobe.enrollment_batch as batch
from verityprobe.config import PROVIDER_PRESETS
from verityprobe.enrollment_batch import BatchError, Busy, EnrollmentBatch
from verityprobe.enrollment_plan import EnrollmentPlan
from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.registry import FingerprintRegistry

KEY = "only-a-synthetic-test-secret"
PROMPTS = {p.prompt: p.probe_id for p in PROBE_BY_ID.values()}


class Service:
    def __init__(self):
        self.seen = []
        self.mode = "ok"
        self.after = None
        self.blocks = None

    async def __call__(self, req):
        self.seen.append((req.method, req.url.host))
        if self.after:
            self.after(len(self.seen))
        if self.blocks:
            await self.blocks.wait()
        if self.mode == "secret":
            raise RuntimeError(KEY)
        if req.method == "GET":
            return httpx.Response(200, json={"data": [], "models": []})
        if self.mode == "retry" and len(self.seen) == 1:
            return httpx.Response(429, headers={"retry-after": "0.01"})
        if self.mode == "fallback" and req.url.path.endswith("/chat/completions"):
            return httpx.Response(404, json={"error": {"message": "Use /v1/responses endpoint"}})
        data = json.loads(req.content)
        if "input" in data:
            prompt = data["input"]
        elif "contents" in data:
            prompt = data["contents"][0]["parts"][0]["text"]
        else:
            prompt = data["messages"][0]["content"]
        pid = PROMPTS.get(prompt)
        text = "7"
        if pid and self.mode != "constant":
            text = next(iter(MOCK_PERSONAS["sim-gpt-flagship"]["single_token"][pid]))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "output_text": text,
            },
        )


def item(model="example-a", provider="qwen", depth="quick", priced=True):
    prices = dict(input_per_million="3", output_per_million="7") if priced else {}
    return dict(provider=provider, model=model, depth=depth, **prices)


@pytest.fixture
def env(tmp_path, monkeypatch):
    service = Service()
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "local")
    monkeypatch.setattr(batch, "resolve_provider_key", lambda provider: KEY)

    def build(*models, **options):
        return EnrollmentBatch(
            EnrollmentPlan(models=list(models) or [item()], **options),
            registry,
            directory=tmp_path / "progress",
            transport=httpx.MockTransport(service),
        )

    return build, service


@pytest.mark.parametrize("provider", list(PROVIDER_PRESETS))
async def test_real_engine_counts_and_reuses_completed_progress(env, provider):
    build, service = env
    row = item(provider=provider)
    run = build(row, budget="10")
    assert run.status()["status"] == "ready" and not run.directory.exists()
    with pytest.raises(BatchError):
        await run.run()
    assert not service.seen
    out = await run.run(confirm=True)
    assert out["status"] == "complete", out
    assert out["requests"] == len(service.seen) == 73
    assert Decimal(out["cost"]) == Decimal(run.preview["scenario_cost"])
    assert out["completed"] == 1 and len(run.registry.list_profiles()) == 1
    assert KEY not in run.path.read_text() and "example-a" not in run.path.read_text()
    assert (await build(row, budget="10").run(confirm=True))["status"] == "complete"
    assert len(service.seen) == 73


async def test_pause_then_resume_across_instances(env):
    build, service = env
    models = [item(), item("example-b", "kimi")]
    first = build(*models)

    def pause(n):
        if n == 15:
            assert build(*models).pause()["pause_requested"]

    service.after = pause
    assert (await first.run(confirm=True))["status"] == "paused"
    assert len(service.seen) == 73 and len(first.registry.list_profiles()) == 1
    second = build(*models)
    assert second.status()["completed"] == 1
    result = await second.run(confirm=True)
    assert result["requests"] == 146 and result["status"] == "complete"
    assert sorted(Counter(host for method, host in service.seen).values()) == [73, 73]


@pytest.mark.parametrize("limit", [0, 1, 72])
async def test_precheck_before_credentials(env, monkeypatch, limit):
    build, service = env
    monkeypatch.setattr(
        batch, "resolve_provider_key", lambda p: pytest.fail("unexpected key lookup")
    )
    assert (await build(request_budget=limit).run(confirm=True))["status"] == "request_limit"
    assert (await build(budget=0).run(confirm=True))["status"] == "cost_limit"
    assert (await build(item(priced=False), budget=100).run(confirm=True))["status"] == "unpriced"
    assert not service.seen


@pytest.mark.parametrize(
    "provider,mode",
    [("deepseek", "retry"), ("anthropic", "retry"), ("gemini", "retry"), ("openai", "fallback")],
)
async def test_each_retry_and_negotiation_is_charged_before_send(env, provider, mode):
    build, service = env
    service.mode = mode
    runner = build(item(provider=provider))
    result = await runner.run(confirm=True)
    assert result["status"] == "request_limit" and result["requests"] == 73
    await asyncio.sleep(0.02)
    assert len(service.seen) == 73 and not runner.registry.list_profiles()


async def test_cost_rechecked_on_retries(env):
    build, service = env
    service.mode = "retry"
    q = build(request_budget=80).preview["scenario_cost"]
    run = build(request_budget=80, budget=q)
    result = await run.run(confirm=True)
    assert result["status"] == "cost_limit" and Decimal(result["cost"]) <= Decimal(q)
    assert result["requests"] == len(service.seen) < 74 and not run.registry.list_profiles()


async def test_increase_limits_without_resetting_progress(env):
    build, service = env
    rows = [item(), item("beta")]
    one = build(*rows, request_budget=145)
    out = await one.run(confirm=True)
    assert (out["status"], out["completed"], out["requests"]) == ("request_limit", 1, 73)
    assert (await one.run(confirm=True))["requests"] == 73
    two = build(*rows, request_budget=146)
    assert two.id == one.id
    assert (await two.run(confirm=True))["completed"] == 2
    assert len(service.seen) == 146


async def test_concurrent_workers_and_cancelled_model(env):
    build, service = env
    service.blocks = asyncio.Event()
    first = build()
    task = asyncio.create_task(first.run(confirm=True))
    await asyncio.sleep(0)
    assert first.status()["status"] == "running"
    for other in (build(), build(item("second"))):
        with pytest.raises(Busy):
            await other.run(confirm=True)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert first.status()["status"] == "interrupted"
    assert not first.registry.list_profiles() and len(service.seen) == 1
    service.blocks.set()
    assert (await build().run(confirm=True))["status"] == "request_limit"
    assert (await build(request_budget=74).run(confirm=True))["status"] == "complete"
    assert len(service.seen) == 74


@pytest.mark.parametrize("problem", ["missing", "secret", "constant"])
async def test_failed_model_stops_without_saving_or_disclosing(env, monkeypatch, problem):
    build, service = env
    service.mode = problem
    if problem == "missing":
        monkeypatch.setattr(batch, "resolve_provider_key", lambda provider: "")
    run = build(item(), item("beta"))
    result = await run.run(confirm=True)
    assert result["status"] == ("missing_key" if problem == "missing" else "failed")
    assert result["completed"] == 0 and not run.registry.list_profiles()
    assert len(service.seen) == {"missing": 0, "secret": 1, "constant": 73}[problem]
    assert KEY not in run.path.read_text() + json.dumps(result)


async def test_changed_or_missing_file_blocks_resume(env):
    build, service = env
    run = build()
    assert (await run.run(confirm=True))["status"] == "complete"
    (fp,) = run.registry.list_profiles()
    fp.notes = "changed after batch"
    run.registry.save_profile(fp)
    assert (await build().run(confirm=True))["status"] == "changed"
    run.registry.destination(fp).unlink()
    assert (await build().run(confirm=True))["status"] == "changed"
    assert len(service.seen) == 73


async def test_resume_after_crash_between_file_and_checkpoint(env, monkeypatch):
    build, service = env
    run = build()
    save = batch._save

    def crash(path, state):
        if state.completed:
            raise OSError("disk full")
        save(path, state)

    with monkeypatch.context() as m:
        m.setattr(batch, "_save", crash)
        with pytest.raises(OSError):
            await run.run(confirm=True)
    assert len(run.registry.list_profiles()) == 1 and run._load().status == "running"
    assert run.status()["status"] == "complete"
    assert (await build().run(confirm=True))["status"] == "complete"
    assert len(service.seen) == 73


async def test_corrupt_checkpoint_and_failed_reservation_do_not_send(env, monkeypatch):
    build, service = env
    run = build()
    real = batch._save

    def fault(path, state):
        if state.requests:
            raise OSError("no space")
        real(path, state)

    with monkeypatch.context() as m:
        m.setattr(batch, "_save", fault)
        with pytest.raises(OSError):
            await run.run(confirm=True)
    assert not service.seen
    altered = json.loads(run.path.read_bytes())
    altered["checkpoint"]["requests"] = 99
    run.path.write_text(json.dumps(altered))
    with pytest.raises(BatchError):
        await build().run(confirm=True)
    assert not service.seen


async def test_controlled_schedule_cannot_get_new_credit_on_restart(env):
    build, service = env
    a, b = item(), item("b")
    first = build(a, b, budget="0.15")
    cost = Decimal(first.preview["rows"][0]["scenario_cost"])
    stopped = await build(a, b, budget=cost).run(confirm=True)
    assert stopped["status"] == "cost_limit" and stopped["completed"] == 1
    second = build({**a, "input_per_million": "3.00"}, b, budget=cost * 2)
    assert second.id == first.id
    assert second.status()["requests"] == 73
    finished = await second.run(confirm=True)
    assert finished["status"] == "complete" and len(service.seen) == 146
    assert Decimal(finished["cost"]) == cost * 2


async def test_queued_requests_stop_if_catalog_hits_hard_limit(env):
    build, service = env

    # Exercise the list-models path, which normally swallows provider errors.
    def limited(n):
        if n == 1:
            runner.limit = 1

    service.after = limited
    runner = build()
    result = await runner.run(confirm=True)
    assert result["status"] == "request_limit" and len(service.seen) == 1


def test_same_id_rejects_changed_prices_and_order_as_resumption(env):
    build, _ = env
    a, b = item(), item("b")
    baseline = build(a, b)
    assert baseline.id == build(a, b, request_budget=999, budget=0).id
    for other in (
        build(b, a),
        build(a, b, currency="USD"),
        build({**a, "output_per_million": 8}, b),
    ):
        assert other.id != baseline.id


@pytest.fixture
def interfaces(env, monkeypatch):
    import verityprobe.web.app as web
    from verityprobe import cli

    build, service = env
    template = build()

    def runner(plan, registry):
        return EnrollmentBatch(
            plan, registry, directory=template.directory, transport=httpx.MockTransport(service)
        )

    monkeypatch.setattr(web, "_get_registry", lambda: template.registry)
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: template.registry)
    monkeypatch.setattr(web, "EnrollmentBatch", runner)
    monkeypatch.setattr(cli, "EnrollmentBatch", runner)
    monkeypatch.setattr(web, "_BATCH_TASKS", set())
    return web, cli, service


def test_cli_requires_explicit_execution_and_supports_zero_call_rechecks(
    interfaces, tmp_path, monkeypatch
):
    from typer.testing import CliRunner

    web, cli, service = interfaces
    file = tmp_path / "plan.json"
    file.write_text(json.dumps({"models": [item()]}))

    def invoke(*args):
        return CliRunner().invoke(cli.app, ["enroll-batch", str(file), "--json", *args])

    with monkeypatch.context() as m:
        m.setattr(batch, "resolve_provider_key", lambda p: pytest.fail("queried credentials"))
        for args in ([], ["--pause"]):
            assert json.loads(invoke(*args).output)["status"] == "ready"
        assert invoke("--pause", "--execute").exit_code == 2
    assert not service.seen
    result = invoke("--execute")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "complete"
    assert json.loads(invoke("--execute").output)["completed"] == 1
    assert len(service.seen) == 73


async def test_asgi_review_only_confirmation_replay_pause_and_resume(interfaces):
    web, cli, service = interfaces
    models = {"models": [item(), item("b")]}
    service.blocks = asyncio.Event()
    url = "/api/enrollment-batch/"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://local"
    ) as c:

        async def review():
            return (await c.post(url + "review", json=models)).raise_for_status().json()

        def headers(data):
            return {"X-VerityProbe-Execute": "paid", "X-VerityProbe-Confirm": data["confirmation"]}

        data = await review()
        assert data["status"] == "ready" and not service.seen
        invalid = await c.post(url + "review", json={**models, "api_key": KEY})
        assert invalid.status_code == 422 and KEY not in invalid.text
        assert (await c.post(url + "start", json=models)).status_code == 400
        changed = await c.post(
            url + "start", json={**models, "request_budget": 300}, headers=headers(data)
        )
        assert changed.status_code == 409 and not service.seen
        r = await c.post(url + "start", json=models, headers=headers(data))
        assert r.status_code == 200 and r.json()["status"] == "running"
        assert (await c.post(url + "start", json=models, headers=headers(data))).status_code == 409
        assert (await c.post(url + "pause", json=models)).status_code == 409
        pause = await c.post(
            url + "pause", json=models, headers={"X-VerityProbe-Pause": data["batch_id"]}
        )
        assert pause.json()["pause_requested"]
        service.blocks.set()
        if web._BATCH_TASKS:
            await asyncio.gather(*tuple(web._BATCH_TASKS))
        paused = await review()
        assert paused["status"] == "paused" and paused["completed"] == 1
        assert (await c.post(url + "start", json=models, headers=headers(data))).status_code == 409
        assert len(service.seen) == 73
        assert (
            await c.post(url + "start", json=models, headers=headers(paused))
        ).status_code == 200
        if web._BATCH_TASKS:
            await asyncio.gather(*tuple(web._BATCH_TASKS))
        done = await review()
        assert done["status"] == "complete" and done["requests"] == 146
        assert KEY not in json.dumps(done)


def test_web_requires_review_and_payment_confirmation_and_can_resume_from_file():
    import shutil
    import subprocess

    from verityprobe.web.app import STATIC_DIR

    if not shutil.which("node"):
        pytest.skip("Need Node.js to test Web controls")
    html = (STATIC_DIR / "index.html").read_text()
    assert html.count('id="batchStart"') == html.count('id="batchPause"') == 1
    assert html.index('id="batchStart"') > html.index("</form>", html.index('id="planForm"'))
    code = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
let accepted=false, phase="ready", timeout, freeze=false, release;
const log=[],els={};
function el(id){
 return els[id]??={listeners:{},value:"",disabled:false,addEventListener(k,v){this.listeners[k]=v}}
}
const input={models:[{provider:"qwen",model:"first",depth:"quick"},{provider:"kimi",model:"second",depth:"quick"}],currency:"CNY"};
const ctx=vm.createContext({
 document:{getElementById:el,addEventListener(){}},
 setTimeout:fn=>{timeout=fn;return 9},clearTimeout:()=>{timeout=null},
 confirm:()=>accepted,
 fetch:async(url,opts)=>{
   const action=url.split("/").at(-1);
   log.push(action);
   assert.deepEqual(JSON.parse(opts.body),input);
   if(action==="start"){
     assert.equal(opts.headers["X-VerityProbe-Execute"],"paid");
     assert.equal(opts.headers["X-VerityProbe-Confirm"],"ticket");
     phase="running";
   } else if(action==="pause"){
     assert.equal(opts.headers["X-VerityProbe-Pause"],"id");
     phase="paused";
   } else {
     assert.equal(action,"review");
     assert.ok(!opts.headers["X-VerityProbe-Execute"]);
   }
   if(freeze) await new Promise(done=>{release=done});
   return {ok:true,json:async()=>({batch_id:"id",confirmation:"ticket",plan:input,status:phase,
      currency:"CNY",cost:null,requests:phase==="paused"?73:0,limit:146,completed:phase==="paused"?1:0,total:2,
      rows:input.models.map(r=>({...r,requests:73,scenario_cost:null}))})};
 }
});
const run=s=>vm.runInContext(s,ctx);
run(fs.readFileSync(process.argv[1],"utf8"));
run("loadProfiles=()=>{};setupEnrollmentPlan();setupBatch()");
const click=id=>el(id).listeners.click();
const start=el("batchStart"),pause=el("batchPause");
(async()=>{
 assert.ok(start.disabled&&pause.disabled);
 assert.equal(log.length,0);
 await el("batchFile").listeners.change({target:{files:[{text:async()=>JSON.stringify(input)}]}});
 assert.deepEqual(log,["review"]);
 assert.equal(run("plan.items.length"),2);
 assert.equal(start.disabled,false);
 await click("batchStart");assert.deepEqual(log,["review"]);
 accepted=true;await click("batchStart");
 assert.deepEqual(log,["review","start","review"]);
 assert.ok(start.disabled&&!pause.disabled&&timeout);
 await click("batchPause");assert.ok(pause.disabled&&!start.disabled);
 assert.equal(el("batchProgress").value,1);
 run('state.lang="en";renderBatch()');
 assert.ok(el("batchStatus").textContent.includes("Paused"));
 freeze=true;
 const late=click("batchReview");run("clearPlanResult()");release();await late;
 assert.ok(start.disabled&&el("batchDetails").hidden);
 assert.equal(log.filter(a=>a==="start").length,1);
})().catch(err=>{console.error(err);process.exitCode=1});
"""
    subprocess.run(["node", "-e", code, str(STATIC_DIR / "app.js")], check=True)


async def test_five_family_documented_request_budget(env):
    from pathlib import Path

    build, service = env
    sample = Path(__file__).resolve().parents[1] / "examples" / "enrollment-plan.json"
    rows = json.loads(sample.read_bytes())["models"]
    for cap, used, n in [(1000, 820, 4), (1000, 820, 4), (1025, 1025, 5), (1025, 1025, 5)]:
        runner = build(*rows, request_budget=cap)
        data = await runner.run(confirm=True)
        assert len(service.seen) == used == data["requests"]
        assert data["completed"] == len(runner.registry.list_profiles()) == n
        assert data["status"] == ("complete" if n == 5 else "request_limit")
    assert sorted(Counter(host for _, host in service.seen).values()) == [205] * 5
