"""Check consistent measurement semantics across API, history, CLI and JS."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from rich.console import Console

from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, VerificationReport
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown


def render_cli(report, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=200, force_terminal=False))
    cli._render_report(report)
    return stream.getvalue()


async def test_empty_identification_is_unmeasured_even_in_old_history(tmp_path, monkeypatch):
    engine = VerityProbeEngine(registry=FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    ep = EndpointConfig(base_url="mock://official-glm", model="alias", provider="mock")
    report = await engine.identify(ep, candidate_profiles=[])
    assert report.probe_stats["total_calls"] == 0
    assert json.loads(report_to_json(report))["composite_similarity"] is None
    assert report.similarity_status == "no_reference"
    for text in [render_cli(report, monkeypatch), report_to_markdown(report)]:
        assert "0.0%" not in text
        assert "不适用" in text
    path = tmp_path / "history.json"
    legacy = report.model_dump(exclude={"similarity_status"})
    legacy["composite_similarity"] = 0.0
    path.write_text(json.dumps([legacy]))
    hist = HistoryStore(path)
    assert hist.list_summaries()[0]["composite_similarity"] is None
    assert hist.get_report(report.report_id).similarity_status == "no_reference"
    assert (
        json.loads(report_to_json(hist.get_report(report.report_id)))["composite_similarity"]
        is None
    )
    assert "0.0%" not in report_to_markdown(hist.get_report(report.report_id))


@pytest.mark.parametrize("live", [True, False])
async def test_sampler_mismatch_has_its_own_reason(tmp_path, monkeypatch, live):
    engine = VerityProbeEngine(registry=FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    ep = EndpointConfig(
        base_url="mock://genuine-relay-gpt", model="sim-gpt-flagship", provider="mock"
    )
    ref = ep.model_copy(update={"base_url": "mock://official-gpt"})
    if live:
        settings = engine.client.sampling_settings

        def settings_for(endpoint):
            return {**settings(endpoint), "supports_temperature": endpoint.base_url != ref.base_url}

        monkeypatch.setattr(engine.client, "sampling_settings", settings_for)
        report = await engine.verify_live_ab(ep, ref)
    else:
        fp, _ = await engine.collect_fingerprint(ref, family="openai")
        fp.sampling_settings["reasoning_effort"] = "high"
        report = await engine.verify_against_registry(ep, candidate_profiles=[fp])
    assert report.verdict == "INCONCLUSIVE"
    assert report.layers[0].details["paired_answers"] == 180
    assert report.similarity_status == "sampling_mismatch"
    payload = json.loads(report_to_json(report))
    assert payload["composite_similarity"] is None
    assert payload["similarity_status"] == "sampling_mismatch"
    for text in [render_cli(report, monkeypatch), report_to_markdown(report)]:
        metric = next(line for line in text.splitlines() if "综合相似度" in line)
        assert "不适用" in metric and "采样" in metric
        assert "核心短答证据不足" not in text and "其余可用层" not in text
        assert "%" not in metric


async def test_no_candidates_and_measured_zero_in_history(tmp_path, monkeypatch):
    engine = VerityProbeEngine(registry=FingerprintRegistry(tmp_path / "o", tmp_path / "u"))
    ep = EndpointConfig(base_url="mock://official-glm", model="alias", provider="mock")
    profiles = await engine.build_demo_candidates()
    measured = await engine.identify(ep, candidate_profiles=profiles)
    assert measured.similarity_status == "measured"
    assert measured.composite_similarity > 0
    # A true zero with comparable candidates must not be treated as missing.
    measured.composite_similarity = 0.0
    for candidate in measured.closest_models:
        candidate.composite_similarity = 0.0
    assert measured.similarity_status == "measured"
    for text in [render_cli(measured, monkeypatch), report_to_markdown(measured)]:
        assert "0.0%" in text
    hist = HistoryStore(tmp_path / "h.json")
    hist.add_report(measured)
    assert hist.list_summaries()[0]["composite_similarity"] == 0.0
    assert hist.list_summaries()[0]["similarity_status"] == "measured"
    single = await engine.identify(ep, candidate_profiles=profiles[:1])
    assert single.similarity_status == "no_reference" and single.composite_similarity is None
    assert "0.0%" not in report_to_markdown(single)


def test_preflight_abort_claims_no_measurement(monkeypatch):
    rep = VerificationReport(
        report_id="pf",
        mode="live_ab",
        claimed_model="model",
        target_base_url="mock://x",
        verdict="INCONCLUSIVE",
        confidence=0,
        composite_similarity=0.0,
        reference_info={"type": "preflight_abort"},
    )
    for text in [render_cli(rep, monkeypatch), report_to_markdown(rep)]:
        assert "预检" in text and "0.0%" not in text


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for renderer checks")
def test_history_chart_excludes_unmeasured_but_keeps_measured_zero():
    js = Path(cli.__file__).parent / "web/static/app.js"
    code = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const els = {};
const document = {addEventListener(){}, getElementById(id){
  return els[id] ??= {innerHTML:"",classList:{add(){},remove(){}},querySelectorAll(){return []},scrollIntoView(){}};
}};
const ctx = vm.createContext({document});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
const blank={mode:"identify", verdict:"INCONCLUSIVE", claimed_model:"empty",
  composite_similarity:0, total_calls:0, probe_stats:{total_calls:0}, closest_models:[]};
const zero={...blank,claimed_model:"measured",total_calls:203,similarity_status:"measured",
  probe_stats:{total_calls:203},closest_models:[{model_id:"candidate",composite_similarity:0}]};
const skip={...blank,mode:"registry",claimed_model:"failed",total_calls:71,composite_similarity:1};
for(const lang of ["zh","en"]){
  ctx.lang=lang;
  ctx.samples=[blank,zero,skip];
  vm.runInContext("state.lang=lang;state.history=samples;renderHistoryTable();renderReport(samples[0],'report','job')",ctx);
  const chart=els.historyChart.innerHTML;
  assert.equal((chart.match(/<circle\b/g)||[]).length,1);
  assert.match(chart,/measured.*0\.0%/);
  assert.doesNotMatch(chart,/empty|failed/);
  const rows=els.historyTableWrap.innerHTML.split("</tr>");
  assert.doesNotMatch(rows.find(r=>r.includes("empty")),/0\.0%/);
  assert.match(rows.find(r=>r.includes("measured")),/0\.0%/);
  assert.match(els.report.innerHTML,/metric-val">—/);
  vm.runInContext("state.history=[samples[0]];renderHistoryTable()",ctx);
  assert.equal(els.historyChart.innerHTML,"");
}
"""
    subprocess.run(["node", "-e", code, str(js)], check=True, text=True)
