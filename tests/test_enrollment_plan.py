"""Offline planning versus actual HTTP payloads, charging boundaries and persistence."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from verityprobe import cli, config
from verityprobe.config import PROVIDER_PRESETS
from verityprobe.engine import VerityProbeEngine
from verityprobe.enrollment_plan import EnrollmentPlan, parse_plan, plan_enrollment
from verityprobe.models import EndpointConfig, FingerprintProfile
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry, enrollment_id


@pytest.fixture
def reg(tmp_path):
    return FingerprintRegistry(tmp_path / "official", tmp_path / "user")


def item(name="sample", provider="deepseek", depth="standard", **kwargs):
    return dict(model=name, provider=provider, depth=depth, **kwargs)


def quote(reg, *models, **options):
    data = EnrollmentPlan.model_validate(dict(models=list(models), **options))
    return plan_enrollment(data, reg)


@pytest.mark.parametrize("provider", list(PROVIDER_PRESETS))
@pytest.mark.parametrize(("depth", "n"), [("quick", 71), ("standard", 203), ("deep", 504)])
async def test_payloads_match_preview_for_each_protocol_and_depth(reg, provider, depth, n):
    preset = PROVIDER_PRESETS[provider]
    model = {"openai": "gpt-6.2-sol", "anthropic": "claude-opus-5-5"}.get(provider, "sample")
    ep = EndpointConfig(
        provider=preset["provider"], model=model, base_url="https://offline.invalid"
    )
    row = quote(reg, item(model, provider, depth))["rows"][0]
    prompts, limits, lookups = [], [], []

    def transport(request):
        if request.method == "GET":
            lookups.append(request)
            return httpx.Response(200, json={"data": [], "models": []})
        data = json.loads(request.content)
        if provider == "gemini":
            prompts.append(data["contents"][0]["parts"][0]["text"])
            limits.append(data["generationConfig"]["maxOutputTokens"])
            result = {
                "candidates": [{"content": {"parts": [{"text": "7"}]}, "finishReason": "STOP"}]
            }
        elif provider == "openai":
            assert request.url.path == "/v1/responses"
            prompts.append(data["input"])
            limits.append(data["max_output_tokens"])
            result = {"output_text": "7"}
        else:
            prompts.append(data["messages"][0]["content"])
            limits.append(data.get("max_tokens", data.get("max_completion_tokens")))
            result = (
                {"content": [{"type": "text", "text": "7"}], "stop_reason": "end_turn"}
                if provider == "anthropic"
                else {"choices": [{"message": {"content": "7"}, "finish_reason": "stop"}]}
            )
        return httpx.Response(200, json=result)

    async with UnifiedLLMClient(transport=httpx.MockTransport(transport)) as client:
        # Constant replies deliberately fail quality *after* making all calls.
        with pytest.raises(RuntimeError, match="参考样本不足"):
            await VerityProbeEngine(reg, client).enroll_official(
                ep, depth=depth, family=preset["family"]
            )
    assert len(lookups) == row["catalog"] == 1
    assert len(prompts) == n + 1 and row["requests"] == n + 2
    assert row["probes"] == n == sum(row["breakdown"].values())
    assert row["input_bytes"] == sum(len(p.encode()) for p in prompts)
    assert row["output_limit"] == sum(limits)
    assert not reg.user_dir.exists()


@pytest.mark.parametrize(
    ("budget", "prefix", "status"),
    [(0, 0, "over"), (204, 0, "over"), (205, 1, "over"), (1024, 4, "over"), (1025, 5, "within")],
)
def test_request_budget_keeps_requested_order(reg, budget, prefix, status):
    batch = [item(provider=p) for p in ("deepseek", "glm", "doubao", "qwen", "kimi")]
    data = quote(reg, *batch, request_budget=budget)
    assert data["preview_only"] and data["probes"] == 1015 and data["requests"] == 1025
    assert data["unpriced"] == data["families"] == 5
    assert data["scenario_cost"] is None
    assert data["covered_prefix"] == prefix and data["budget_status"] == status
    assert [r["provider"] for r in data["rows"]] == [m["provider"] for m in batch]


def test_decimal_cost_boundaries_missing_rates_and_combined_limits(reg):
    a = item(input_per_million="2.50", output_per_million="6")
    b = item("free", input_per_million=0, output_per_million=0)
    data = quote(reg, a, b, currency="USD", budget="0.11326950")
    assert data["currency"] == "USD" and data["budget_status"] == "within"
    assert data["scenario_cost"] == "0.1132695" and data["rows"][1]["scenario_cost"] == "0"
    assert quote(reg, a, b, budget="0.11326949")["covered_prefix"] == 0
    assert quote(reg, a, b, budget=1, request_budget=408)["covered_prefix"] == 1
    missing = quote(reg, a, item("unknown"), b, budget=1)
    assert missing["scenario_cost"] is None and missing["unpriced"] == 1
    assert missing["budget_status"] == "unknown" and missing["covered_prefix"] == 1
    assert quote(reg, a, item("unknown"), budget=0)["budget_status"] == "over"
    assert quote(reg, b, budget=0)["budget_status"] == "within"
    assert quote(reg, item())["budget_status"] == "not_set"
    assert (
        Decimal(
            quote(reg, item(input_per_million="0.00000001", output_per_million=0))["scenario_cost"]
        )
        > 0
    )


@pytest.mark.parametrize(
    "bad",
    [
        dict(models=[]),
        dict(models=[item()] * 101),
        dict(models=[item(name="   ")]),
        dict(models=[item(provider="unlisted")]),
        dict(models=[item(depth="other")]),
        dict(models=[item(name="https://example.invalid")]),
        dict(models=[item(name="<script>")]),
        dict(models=[item(input_per_million=1)]),
        dict(models=[item(output_per_million=2)]),
        dict(models=[item(api_key="sensitive")]),
        dict(models=[item(name="sk-not-an-id")]),
        dict(budget=-1),
        dict(budget=True),
        dict(budget="1e999"),
        dict(budget="0.000000001"),
        dict(request_budget=True),
        dict(request_budget=0.5),
        dict(request_budget="50"),
        dict(currency="other"),
        dict(extra="sensitive"),
    ],
)
def test_invalid_settings_fail_closed(bad):
    with pytest.raises(ValueError, match="Invalid enrollment plan") as exc:
        parse_plan(json.dumps({"models": [item()], **bad}).encode())
    assert "sensitive" not in str(exc.value)


def test_duplicates_invalid_json_and_destination_collisions(reg):
    for raw in [
        b"{}",
        b"[]",
        b"\xff",
        b'{"models":[],"models":[]}',
        b'{"models":[{"provider":"qwen","model":"one","model":"two"}]}',
    ]:
        with pytest.raises(ValueError):
            parse_plan(raw)
    for x, y in [("a", " a "), ("a/b", "a:b"), ("abc", "ABC"), ("测试", "中文")]:
        with pytest.raises(ValueError, match="Conflicting rows 1, 2"):
            quote(reg, item(x), item(y))
    assert quote(reg, item("a"), item("a", depth="deep"))["requests"] == 711
    assert not reg.user_dir.exists()


def make_profile(model):
    return FingerprintProfile(
        profile_id=enrollment_id("deepseek", model, "standard"),
        family="deepseek",
        provider="openai_compat",
        model_id=model,
        display_name=model,
    )


async def test_collision_rejected_before_preflight_and_on_save(reg, monkeypatch):
    profile = make_profile("a/b")
    initial = reg.save_profile(profile)
    saved = initial.read_bytes()
    assert quote(reg, item("a/b"))["rows"][0]["refresh"]
    assert not quote(reg, item("a/b", depth="deep"))["rows"][0]["refresh"]
    with pytest.raises(ValueError, match="Unavailable destination"):
        quote(reg, item("a:b"))
    engine = VerityProbeEngine(reg)

    def unexpected(*args):
        pytest.fail("unexpected request")

    monkeypatch.setattr(engine.client, "preflight", unexpected)
    with pytest.raises(EnrollmentConflict):
        await engine.enroll_official(
            EndpointConfig(base_url="https://offline.invalid", model="a:b"),
            depth="standard",
            family="deepseek",
        )
    with pytest.raises(EnrollmentConflict):
        reg.save_profile(make_profile("a:b"))
    assert initial.read_bytes() == saved
    profile.notes = "refreshed"
    assert reg.save_profile(profile) == initial
    assert reg.list_profiles()[0].notes == "refreshed"
    assert not list(reg.user_dir.rglob("*.tmp"))


def test_concurrent_conflicting_names_have_one_owner(reg):
    def write(model):
        try:
            reg.save_profile(make_profile(model))
            return model
        except EnrollmentConflict:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, ["a:b", "a/b"] * 20))
    (owner,) = reg.list_profiles()
    assert set(results) == {None, owner.model_id} and results.count(None) == 20
    assert not list(reg.user_dir.rglob("*.tmp"))


@pytest.mark.parametrize("corrupt", [b"bad", b"{}", b'{"model_id":"x"}', None])
def test_invalid_prior_file_preserved(reg, corrupt):
    fp = make_profile("x")
    path = reg.save_profile(fp)
    bad = corrupt or path.read_bytes().replace(b'"notes": ""', b'"notes": "changed"')
    path.write_bytes(bad)
    with pytest.raises(EnrollmentConflict):
        reg.save_profile(fp)
    assert path.read_bytes() == bad


async def test_plan_http_cli_no_key_reads_writes_jobs_or_network(reg, monkeypatch, tmp_path):
    def fail(*a, **kw):
        pytest.fail("unexpected side effect")

    for owner, name in [
        (config, "load_saved_keys"),
        (config, "_read_dotenv"),
        (cli, "resolve_provider_key"),
        (web, "resolve_provider_key"),
        (web, "_create_job"),
        (reg, "save_profile"),
        (UnifiedLLMClient, "__init__"),
    ]:
        monkeypatch.setattr(owner, name, fail)
    monkeypatch.setattr(web, "_get_registry", lambda: reg)
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: reg)
    payload = {"models": [item("sample-v1"), item("second", "qwen", "deep")], "request_budget": 205}
    file = tmp_path / "plan.json"
    file.write_text(json.dumps(payload))
    runner = CliRunner()
    result = runner.invoke(cli.app, ["plan-enrollment", str(file), "--json"])
    assert result.exit_code == 0, result.output
    printed = runner.invoke(cli.app, ["plan-enrollment", str(file)])
    assert printed.exit_code == 0 and "711" in printed.output
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://testserver"
    ) as client:
        response = await client.post("/api/enrollment-plan", json=payload)
        assert response.status_code == 200 and response.json() == json.loads(result.output)
        invalid = {**payload, "api_key": "never-print-this"}
        file.write_text(json.dumps(invalid))
        response = await client.post("/api/enrollment-plan", json=invalid)
        assert response.status_code == 422 and "never-print-this" not in response.text
        output = runner.invoke(cli.app, ["plan-enrollment", str(file)])
        assert output.exit_code == 2 and "never-print-this" not in output.output
    assert set(tmp_path.iterdir()) == {file}


def test_offline_editor_preserves_choices_and_never_submits_paid_form():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node.js is needed for the offline editor test")
    html = (web.STATIC_DIR / "index.html").read_text()
    form = html.split('id="planForm"', 1)[1].split("</form>", 1)[0]
    assert "enrollForm" not in form and "password" not in form
    script = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const nodes={},calls=[],pending=[];
function el(id){return nodes[id]??={listeners:{},value:"",disabled:false,
 addEventListener(k,f){this.listeners[k]=f},classList:{toggle(){},add(){},remove(){}},
 querySelectorAll(){return []}}}
const ctx=vm.createContext({
 document:{getElementById:el,querySelectorAll(){return []},addEventListener(){}},
 fetch:(url,settings)=>{assert.equal(url,"/api/enrollment-plan");calls.push(JSON.parse(settings.body));
   return new Promise(resolve=>pending.push(resolve))}
});
const run=s=>vm.runInContext(s,ctx);
run(fs.readFileSync(process.argv[1],"utf8"));
run('state.presets=[{id:"openai",label_zh:"测试",label_en:"example"}];setupEnrollmentPlan()');
const f=el("planForm").listeners, result=el("planResult"), dl=el("planDownload");
const enter=(i,k,v)=>f.input({target:{value:v,dataset:{planField:k},
    closest(){return {dataset:{planIndex:i}}}}});
const submit=()=>f.submit({preventDefault(){}});
const data={rows:[{provider:"openai",model:"fake<script>",depth:"standard",requests:205,probes:203,
  refresh:true,scenario_cost:"0"}],budget_status:"over",covered_prefix:0,currency:"USD",
  families:1,probes:203,requests:205,scenario_cost:"0"};
const resolve=()=>pending.shift()({ok:true,json:async()=>data});
(async()=>{
 el("key-input-openai").value="not-in-payload";
 el("planCurrency").value="USD";el("planRequests").value="0";el("planBudget").value="0";
 enter(0,"model","old");const slow=submit();
 enter(0,"model","new");enter(0,"input_per_million","0");enter(0,"output_per_million","0");
 resolve();await slow;assert.ok(result.hidden && dl.disabled);
 const current=submit();resolve();await current;
 assert.ok(!dl.disabled && !result.hidden);
 assert.ok(result.innerHTML.includes("更新已有") && result.innerHTML.includes("超出预算"));
 assert.ok(result.innerHTML.includes("fake&lt;script&gt;") && !result.innerHTML.includes("<script>"));
 assert.deepEqual(calls[1],{currency:"USD",budget:"0",request_budget:0,models:[
   {model:"new",provider:"openai",depth:"standard",input_per_million:"0",output_per_million:"0"}]});
 assert.deepEqual(JSON.parse(run("plan.download")),calls[1]);
 run('state.lang="en";renderPlanRows();renderPlanResult()');
 assert.ok(result.innerHTML.includes("Over budget"));
 assert.ok(el("planRows").innerHTML.includes('value="new"'));
 el("planAdd").listeners.click();assert.equal(run("plan.items.length"),2);
 assert.ok(dl.disabled && result.hidden);
 el("planRows").listeners.click({target:{dataset:{removeRow:"1"}}});
 assert.equal(run("plan.items.length"),1);
 const fail=submit();pending.shift()({ok:false,json:async()=>({detail:"Conflicting rows"})});
 await fail;assert.ok(result.textContent.includes("Conflicting rows") && dl.disabled);
 assert.equal(calls.length,3);
})().catch(err=>{console.error(err);process.exitCode=1});
"""
    subprocess.run(["node", "-e", script, str(web.STATIC_DIR / "app.js")], check=True)


def test_mixed_provenance_cannot_overwrite_real_enrollment(reg):
    fp = make_profile("test")
    path = reg.save_profile(fp)
    original = path.read_bytes()
    with pytest.raises(EnrollmentConflict):
        reg.save_profile(fp.model_copy(update={"source": "demo"}))
    assert path.read_bytes() == original


def test_non_linking_filesystem_keeps_collision_protection(reg, monkeypatch):
    import errno
    import os

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "no hard links")

    monkeypatch.setattr(os, "link", unsupported)
    fp = make_profile("group/a")
    path = reg.save_profile(fp)
    fp.notes = "after refresh"
    reg.save_profile(fp)
    with pytest.raises(EnrollmentConflict):
        reg.save_profile(make_profile("group:a"))
    assert reg.list_profiles()[0].notes == "after refresh"
    assert list(path.parent.iterdir()) == [path]


def test_readme_example_is_a_valid_offline_plan(reg):
    from pathlib import Path

    sample = Path(__file__).resolve().parents[1] / "examples" / "enrollment-plan.json"
    result = plan_enrollment(parse_plan(sample.read_bytes()), reg)
    assert result["requests"] == 1025 and result["probes"] == 1015
    assert result["covered_prefix"] == 4 and result["scenario_cost"] is None
