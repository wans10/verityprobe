"""Offline audit of a registry snapshot with known collisions."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from benchmarks.panel_simulation import draw, wrap
from verityprobe import cli, library_audit
from verityprobe.coded import CodedRow, answer_code
from verityprobe.library_audit import audit_library
from verityprobe.models import FingerprintProfile
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.registry import FingerprintRegistry
from verityprobe.stats import assess_identification, rank_candidate_models
from verityprobe.web.security import AccessGuard


def fixture(model, family, persona, depth="standard"):
    # Simulated counts in the shape of a local file, never saved outside tmp_path.
    prompts, n = get_probes_for_depth(depth)
    return FingerprintProfile(
        profile_id=f"local_{model}_{depth}",
        model_id=model,
        family=family,
        depth=depth,
        display_name="private display",
        notes="private note",
        provider="openai_compat",
        sampling_settings={
            "api_mode": "chat_completions",
            "supports_temperature": True,
            "reasoning_effort": None,
        },
        single_token={
            p.probe_id: wrap(p.probe_id, draw(persona, p.probe_id, 0, n)) for p in prompts
        },
    )


def bank(depth="standard"):
    return [
        fixture("a", "glm", "sim-gpt-flagship", depth),
        fixture("b", "glm", "sim-gpt-flagship", depth),
        fixture("c", "glm", "sim-deepseek-v3", depth),
        fixture("d", "kimi", "sim-kimi-k2", depth),
        fixture("e", "qwen", "sim-qwen-max", depth),
    ]


def test_known_collision_against_independently_reranked_subsets():
    profiles = bank()
    before = [p.model_dump_json() for p in profiles]
    report = audit_library(profiles)
    assert report["without_id"] == dict(
        tested=5,
        insufficient=0,
        wrong_ids=2,
        wrong_families=0,
        id_compared=2,
        family_only=0,
        abstained=3,
    )
    assert report["without_family"]["abstained"] == 5
    assert report["rows"][0]["without_id"]["called_id"] == "b"
    assert report["rows"][1]["without_id"]["called_id"] == "a"
    assert audit_library(profiles[::-1]) == report
    assert [p.model_dump_json() for p in profiles] == before

    # Now hiding a whole family can trigger both a family and an ID error.
    profiles[0].family = "kimi"
    report = audit_library(profiles)
    assert report["without_family"]["wrong_families"] >= 1
    assert report["without_family"]["wrong_ids"] >= 1
    for row in report["rows"]:
        p = next(p for p in profiles if p.model_id == row["model_id"])
        for key in ("without_id", "without_family"):
            remaining = [
                q
                for q in profiles
                if q.model_id != p.model_id and (key == "without_id" or q.family != p.family)
            ]
            decision = assess_identification(rank_candidate_models(p, remaining)[1])
            assert row[key]["called_id"] == decision.model_id
            assert row[key]["called_family"] == decision.family
            assert row[key]["reason"] == decision.reason


def test_hidden_target_never_used_as_its_own_reference(monkeypatch):
    profiles = bank()
    extra = fixture(" A ", "glm", "sim-qwen-max", "quick")
    seen = []

    def check(blind, others):
        assert blind.family == blind.display_name == blind.model_id == "unknown"
        assert not blind.notes and not blind.content_sha256
        source = next(p for p in profiles if p.single_token is blind.single_token)
        assert all(q.model_id.strip().casefold() != source.model_id for q in others)
        seen.append(source.model_id)
        return rank_candidate_models(blind, others)

    monkeypatch.setattr(library_audit, "rank_candidate_models", check)
    result = audit_library([extra, *profiles])
    assert result["models"] == len(seen) == len(set(seen)) == 5
    assert {row["depth"] for row in result["rows"]} == {"standard"}


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4])
def test_small_libraries_do_not_claim_success(size):
    report = audit_library(bank()[:size])
    assert report["without_family"]["tested"] == 0
    assert report["without_family"]["insufficient"] == size
    assert report["without_id"]["tested"] == (3 if size == 4 else 0)
    assert report["without_id"]["insufficient"] == (1 if size == 4 else size)


def test_no_sibling_quick_and_disjoint_data():
    single = audit_library(bank()[2:])
    assert single["without_id"]["tested"] == 3
    assert single["without_id"]["id_compared"] == 0
    quick = audit_library(bank("quick"))
    assert quick["without_id"]["id_compared"] == quick["without_id"]["wrong_ids"] == 0
    sparse = bank()
    sparse[0].single_token = {}
    row = audit_library(sparse)["rows"][0]
    assert row["without_id"]["status"] == row["without_family"]["status"] == "insufficient"


def test_conflicts_and_unusable_sources_are_not_competitors():
    profiles = bank()
    conflict = fixture(" A ", "qwen", "sim-deepseek-v3")
    result = audit_library([*profiles, conflict])
    assert result["models"] == 4 and result["excluded_conflicts"] == 1
    assert all(row["model_id"].strip().lower() != "a" for row in result["rows"])
    for updates in (
        dict(provider="mock"),
        dict(source="demo"),
        dict(family="unknown"),
        dict(probe_pack_version="old"),
        dict(schema_version="obsolete"),
    ):
        assert audit_library([*profiles, conflict.model_copy(update=updates)]) == audit_library(
            profiles
        )
    conflict.protocol_dna.constant_template_suspect = True
    assert audit_library([conflict])["models"] == 0


def test_sampling_records_are_disclosed_and_mismatch_is_not_a_negative_result():
    profiles = bank()
    profiles[0].sampling_settings.clear()
    result = audit_library(profiles)
    assert result["unknown_settings"] == 1
    assert result["without_id"]["wrong_ids"] == 2
    profiles[0].sampling_settings["supports_temperature"] = False
    result = audit_library(profiles)
    assert result["without_id"]["wrong_ids"] == 0
    for row in result["rows"][:2]:
        assert row["without_id"]["reason"] == "sampling_mismatch"
        assert row["without_id"]["status"] == "insufficient"


@pytest.mark.parametrize(
    "label",
    ["https://private.example/abc", "sk-" + "X" * 26, "a\nb", "https%3A%2F%2Fprivate.example"],
)
def test_minimal_output_filters_private_labels_in_both_directions(label):
    profiles = bank()
    profiles[0].model_id = label
    report = json.dumps(audit_library(profiles))
    assert report.count("[REDACTED]") == 2
    assert not any(
        s in report
        for s in ("private", "local_", "single_token", "XXX", "counts", "content_sha256")
    )


async def test_cli_and_web_local_only_guard(tmp_path, monkeypatch):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: registry)
    monkeypatch.setattr(socket.socket, "connect", lambda *a: pytest.fail("network connection"))
    runner = CliRunner()
    assert "暂无可用" in runner.invoke(cli.app, ["audit-library"]).output
    profiles = bank()
    registry.save_profile(profiles[0])
    small = runner.invoke(cli.app, ["audit-library"])
    assert small.exit_code == 0 and "隐藏家族后" in small.output and "证据不足" in small.output
    for p in profiles[1:]:
        registry.save_profile(p)
    bad = fixture("bad", "glm", "sim-gpt-flagship")
    bad.single_token = {}
    registry.save_profile(bad)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    result = runner.invoke(cli.app, ["audit-library", "--json"])
    assert result.exit_code == 0
    plain = runner.invoke(cli.app, ["audit-library"])
    assert plain.exit_code == 0 and "误认 b" in plain.output and "误认 a" in plain.output
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://test"
    ) as client:
        with web._AUDIT_LOCK:
            assert (await client.post("/api/audit-library")).status_code == 409
        response = await client.post("/api/audit-library")
        assert response.status_code == 200
        assert response.json() == json.loads(result.output) == audit_library(bank())
        assert not web._AUDIT_LOCK.locked()
        assert (await client.get("/api/audit-library")).status_code == 405
    assert snapshot() == before


def test_bilingual_render_pending_refresh_failure_and_escaping(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Node needed for offline rendering")
    script = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const report=JSON.parse(fs.readFileSync(0,"utf8"));
report.rows[0].model_id="<img>";
report.rows[0].without_id.called_id="<script>";
const items={};
const el=id=>items[id]??={textContent:"",innerHTML:"",disabled:false};
let resolve, calls=0;
const context=vm.createContext({
  document:{getElementById:el,addEventListener(){}},
  fetch(url,options){
    assert.equal(url,"/api/audit-library");
    assert.equal(options.method,"POST");
    assert.equal(options.headers["Content-Type"],"application/json");
    assert.equal(options.body,"{}");
    calls++;
    return new Promise(r=>resolve=r);
  }
});
const run=s=>vm.runInContext(s,context);
run(fs.readFileSync(process.argv[1],"utf8"));
const box=el("libraryAudit"),button=el("auditLibraryBtn");
(async()=>{
  run("renderLibraryAudit()");
  assert.equal(calls,0);
  const first=run("runLibraryAudit()");
  await run("runLibraryAudit()");
  assert.equal(calls,1);
  assert.ok(button.disabled);
  resolve({ok:true,json:async()=>report});
  await first;
  assert.ok(!button.disabled);
  assert.match(box.innerHTML,/误认 b|误认 a/);
  assert.ok(!box.innerHTML.includes("<img>") && !box.innerHTML.includes("<script>"));
  assert.match(box.innerHTML,/&lt;script&gt;/);
  assert.match(box.innerHTML,/&lt;img&gt;/);
  run('state.lang="en";updateAuditSnapshot([])');
  assert.match(box.innerHTML,/Mistaken for/);
  assert.match(box.innerHTML,/—/);
  run('state.profiles=[{model_id:"a"},{model_id:"b"}];updateAuditSnapshot([...state.profiles].reverse())');
  assert.ok(run("libraryAudit"));
  const stale=run("runLibraryAudit()");
  run("updateAuditSnapshot([{model_id:'added'}])");
  resolve({ok:true,json:async()=>report});
  await stale;
  assert.equal(run("libraryAudit"),null);
  const failed=run("runLibraryAudit()");
  resolve({ok:false});
  await failed;
  assert.ok(!button.disabled && box.textContent.includes("Try again"));
  const empty=run("runLibraryAudit()");
  resolve({ok:true,json:async()=>({models:0})});
  await empty;
  assert.match(box.textContent,/No usable references/);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    subprocess.run(
        ["node", "-e", script, str(web.STATIC_DIR / "app.js")],
        cwd=tmp_path,
        input=json.dumps(audit_library(bank())),
        text=True,
        check=True,
    )

def test_coded_query_keeps_known_collisions_in_a_mixed_library():
    profiles = bank()
    signed = profiles[0]
    for key, row in signed.single_token.items():
        coded_row = CodedRow(
            probe_id=key,
            total_trials=row.total_trials,
            counts={answer_code(key, word): n for word, n in row.counts.items()},
        )
        coded_row._release_version = 3
        signed.single_token[key] = coded_row
    before = signed.model_dump_json()
    report = audit_library(profiles)
    outcome = next(row["without_id"] for row in report["rows"] if row["model_id"] == "a")
    assert outcome["status"] == "wrong_id" and outcome["called_id"] == "b"
    assert signed.model_dump_json() == before
    assert "counts" not in json.dumps(report) and "~" not in json.dumps(report)


async def test_server_audit_requires_json_and_runs_without_a_model_key(tmp_path, monkeypatch):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    monkeypatch.setattr(web, "_get_registry", lambda: registry)
    guard = AccessGuard(web.app, password="test-only")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=guard),
        base_url="http://localhost",
        auth=("admin", "test-only"),
    ) as client:
        assert (await client.post("/api/audit-library")).status_code == 415
        result = await client.post("/api/audit-library", json={})
        assert result.status_code == 200 and result.json()["models"] == 0
