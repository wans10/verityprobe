"""Offline user interfaces, history and exports for preselected alternatives."""

from __future__ import annotations

import json
import shutil
import subprocess

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as service
from benchmarks.panel_simulation import enroll
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.registry import FingerprintRegistry

ALT = "sim-kimi-k2"
MODEL = "sim-claude-flagship"
FORM = dict(
    target_base_url="mock://relay",
    target_api_key="mock-only",
    target_model=MODEL,
    target_provider="mock",
    official_preset="mock-contrast",
    official_api_key="mock-direct",
    contrast_profile=ALT,
)


@pytest.fixture(autouse=True)
def local_registry(monkeypatch, tmp_path):
    reg = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    p = enroll(ALT)
    p.sampling_settings = {
        "api_mode": "mock",
        "supports_temperature": True,
        "reasoning_effort": None,
    }
    p.notes = "private-enrollment-note"
    reg.save_profile(p)
    monkeypatch.setitem(
        cli.PROVIDER_PRESETS, "mock-contrast", dict(base_url="mock://direct", provider="mock")
    )
    monkeypatch.setattr(service, "_JOBS", {})
    monkeypatch.setattr(service, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(service, "_get_registry", lambda: reg)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(reg))
    return reg


def test_cli_rejects_invalid_request_and_exports_the_caveat(tmp_path):
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    args = [
        "verify",
        "--base-url",
        "mock://relay",
        "--model",
        MODEL,
        "--api-key",
        "mock-only",
        "--provider",
        "mock",
        "--json-out",
        str(out),
        "--md-out",
        str(md),
    ]
    official = ["--official-provider", "mock-contrast", "--official-key", "mock-direct"]
    runner = CliRunner()
    for invalid in [[], [*official, "--depth", "quick"]]:
        assert runner.invoke(cli.app, args + invalid + ["--contrast-profile", ALT]).exit_code == 2
    for invalid_id in ("", " ", "missing"):
        assert (
            runner.invoke(cli.app, args + official + ["--contrast-profile", invalid_id]).exit_code
            == 2
        )
    assert not out.exists()
    for enabled in (False, True):
        result = runner.invoke(
            cli.app, args + official + (["--contrast-profile", ALT] if enabled else [])
        )
        assert result.exit_code == 0, result.output
        data = json.loads(out.read_text())
        assert data["probe_stats"]["total_calls"] == 406
        assert ("预选替代指纹" in "".join(result.stdout.split())) == enabled
        assert ("预选替代指纹" in md.read_text()) == enabled
        assert ("contrast" in data["layers"][0]["details"]["routing"]) == enabled
        assert "private-enrollment-note" not in out.read_text()


async def test_asgi_form_validation_and_history(local_registry):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.app), base_url="http://testserver"
    ) as client:
        for invalid in (True, 123, [], [ALT], ""):
            response = await client.post(
                "/api/jobs/verify", json={**FORM, "contrast_profile": invalid}
            )
            assert response.status_code == 422
        for invalid in ({"depth": "quick"}, {"mode": "registry"}, {"contrast_profile": " "}):
            response = await client.post("/api/jobs/verify", json={**FORM, **invalid})
            assert response.status_code == 400
        assert not service._JOBS
        for skipped in (False, True):
            if skipped:
                profile = local_registry.get_profile(ALT)
                profile.sampling_settings["supports_temperature"] = False
                local_registry.save_profile(profile)
            response = await client.post("/api/jobs/verify", json=FORM)
            path = "/api/jobs/" + response.json()["job_id"]
            assert "completed" in (await client.get(path + "/events")).text
            data = (await client.get(path + "/export?format=json")).json()
            assert data["probe_stats"]["total_calls"] == 406
            info = data["layers"][0]["details"]["routing"]["contrast"]
            assert info["profile_id"] == ALT and info["applied"] is not skipped
            md = (await client.get(path + "/export?format=markdown")).text
            assert ("未使用预选替代指纹" if skipped else "已使用预选替代指纹") in md
            recent = (await client.get("/api/history")).json()["items"][0]
            assert recent["contrast_applied"] is not skipped
            saved = service._get_history().get_report(data["report_id"])
            assert saved.layers[0].details["routing"]["contrast"] == info
        for value in ("mock-only", "mock-direct", "private-enrollment-note"):
            assert value not in service.HISTORY_FILE.read_text()


def test_bilingual_selection_refresh_and_submission():
    if not shutil.which("node"):
        pytest.skip("Node.js required")
    html = (service.STATIC_DIR / "index.html").read_text()
    assert html.count('id="vContrast"') == 1
    assert '<option value="" selected data-i18n="contrast_off">' in html
    js = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
let mode="live_ab", boot;
const els={}, jobs=[];
function el(id){
  return els[id]??={listeners:{},checked:false,value:"",classList:{add(){},remove(){},toggle(){}},
    addEventListener(k,f){this.listeners[k]=f},querySelectorAll(){return []}};
}
const ctx=vm.createContext({
  document:{getElementById:el,querySelectorAll(){return []},querySelector(){return {value:mode}},addEventListener(n,f){boot=f}},
  fetch:async(url,opt)=>{if(url==="/api/jobs/verify"){jobs.push(JSON.parse(opt.body)); throw Error("mock");}
      return {ok:true,json:async()=>({})}}
});
const run=code=>vm.runInContext(code,ctx);
run(fs.readFileSync(process.argv[1],"utf8"));
run("loadProfiles=loadHistory=loadPresets=renderProviderDropdowns=renderProviderCards=renderProbeQuality=()=>{}");
const depth=el("vDepth"),pick=el("vContrast");
depth.value="standard";boot();
async function submit(expected){
  await el("verifyForm").listeners.submit({preventDefault(){}});
  assert.equal(jobs.at(-1).contrast_profile,expected);
}
(async()=>{
  assert.ok(pick.disabled);await submit(null);
  run(`state.profiles=[
    {profile_id:'a',model_id:'<test>',depth:'standard',family:'qwen'},
    {profile_id:'b',model_id:'second',depth:'deep',family:'kimi'},
    {profile_id:'c',model_id:'hidden-mock',depth:'deep',provider:'mock'},
    {profile_id:'d',model_id:'hidden-demo',depth:'deep',source:'demo'},
    {profile_id:'e',model_id:'hidden-quick',depth:'quick'}]; renderContrastProfiles()`);
  assert.equal(pick.value,"");
  assert.ok(!pick.disabled && pick.innerHTML.includes("&lt;test&gt;") && !pick.innerHTML.includes("hidden"));
  pick.value="a";await submit("a");
  run("renderContrastProfiles()");assert.equal(pick.value,"a");
  for(const lang of ["en","zh"]){
    ctx.lang=lang;run("state.lang=lang;applyLang()");
    assert.equal(pick.value,"a");
    assert.ok(run("samplingLabel({contrast_applied:false})").includes(lang==="zh"?"未使用":"skipped"));
    assert.ok(run("samplingLabel({contrast_applied:true})").includes(lang==="zh"?"预选":"Preselected"));
    assert.equal(run("samplingLabel({})"),"");
  }
  mode="registry";await submit(null);
  mode="live_ab";depth.value="deep";depth.listeners.change();await submit(null);
  assert.ok(!pick.innerHTML.includes("&lt;test&gt;"));
  pick.value="b";await submit("b");
  depth.value="quick";depth.listeners.change();assert.ok(pick.disabled);await submit(null);
  depth.value="standard";depth.listeners.change();await submit(null);
  pick.value="b";run("state.profiles=[]; renderContrastProfiles()");
  assert.equal(pick.value,"");await submit(null);
})().catch(err=>{ console.error(err); process.exitCode=1; });
"""
    subprocess.run(["node", "-e", js, str(service.STATIC_DIR / "app.js")], check=True)
