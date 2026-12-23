"""Local-only version history, health checks and irreversible-action guards."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from benchmarks.version_drift import sample
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.probes.single_token import CONSTRAINED_PROBES
from verityprobe.profile_health import compare_revisions, profile_health
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry
from verityprobe.stats import compare_single_token_profiles

NOW = datetime(2026, 12, 23, tzinfo=UTC)


def fixture(seed=0, rate=0, depth="standard"):
    # Synthetic samples with the same shape as files stored by a direct client.
    p = sample(seed, rate, depth)
    p.source = "user"
    p.provider = "openai"
    p.model_id = "example"
    p.profile_id = "openai_example_" + depth
    p.sampling_settings["api_mode"] = "chat_completions"
    p.created_at = (NOW - timedelta(days=seed)).isoformat()
    return p


@pytest.fixture
def reg(tmp_path):
    return FingerprintRegistry(tmp_path / "official", tmp_path / "user")


@pytest.mark.parametrize(("depth", "n"), [("quick", 50), ("standard", 180), ("deep", 480)])
def test_all_depths_age_and_controls(depth, n):
    p = fixture(depth=depth)
    data = profile_health(p, now=NOW)
    assert data["usable"] and data["planned"] == data["valid"] == n
    assert data["age_days"] == 0 and not data["review_due"]
    for key in CONSTRAINED_PROBES & p.single_token.keys():
        p.single_token[key].counts = {}
    assert not profile_health(p)["usable"]


@pytest.mark.parametrize(
    ("days", "due"), [(0, False), (29, False), (30, True), (365, True), (-1, True)]
)
def test_review_is_advisory(days, due, reg):
    p = fixture()
    p.created_at = (NOW - timedelta(days=days)).isoformat()
    q = profile_health(p, now=NOW)
    assert q["review_due"] is due and q["usable"]
    assert q["age_days"] == (days if days >= 0 else None)
    reg.save_profile(p)
    assert len(reg.reference_profiles()) == 1


@pytest.mark.parametrize("created", ["not-a-time", "2025-01-01", "2024-04-12T05:01:02"])
def test_unknown_dates_are_not_treated_as_recent(created):
    p = fixture()
    p.created_at = created
    assert profile_health(p)["age_days"] is None and profile_health(p)["review_due"]


@pytest.mark.parametrize("remaining", [6, 10, 11, 18])
def test_absent_questions_are_missing_not_perfect_coverage(reg, remaining):
    full = fixture()
    p = full.model_copy(update={"single_token": dict(list(full.single_token.items())[:remaining])})
    file = reg.save_profile(p)
    before = file.read_bytes()
    q = profile_health(p)
    assert q["valid_rate"] == round(remaining / 18, 4)
    assert q["usable"] is (remaining >= 11)
    rows = reg.reference_profiles()
    if q["usable"]:
        result = compare_single_token_profiles(full.single_token, rows[0].single_token)
        assert result["ref_valid_rate"] == q["valid_rate"] == result["coverage"]
    else:
        assert not rows
    assert len(reg.list_profiles()[0].single_token) == remaining
    assert file.read_bytes() == before


async def test_bad_reference_prevents_unnecessary_paid_probes(reg, monkeypatch):
    p = fixture()
    p.single_token = dict(list(p.single_token.items())[:6])
    reg.save_profile(p)
    engine = VerityProbeEngine(reg)
    monkeypatch.setattr(engine.client, "preflight", lambda *a: pytest.fail("unexpected call"))
    report = await engine.verify_against_registry(
        EndpointConfig(base_url="https://test.invalid", model="example")
    )
    assert report.verdict == "INCONCLUSIVE" and report.probe_stats["total_calls"] == 0


def test_bad_conflicting_label_cannot_resolve_ambiguity(reg):
    p = fixture()
    reg.save_profile(p)
    other = p.model_copy(update={"family": "kimi", "single_token": {}, "profile_id": "other"})
    reg.save_profile(other)
    assert not reg.reference_profiles()


@pytest.mark.parametrize(
    "bad", ["template", "unstable", "counts", "format", "unsupported", "empty"]
)
def test_malformed_or_obsolete_profiles_excluded_and_unrestorable(reg, bad):
    p = fixture()
    if bad == "counts":
        p.single_token["coin_flip_en"].counts = {"heads": 15}
    if bad == "format":
        p.single_token["coin_flip_en"].counts = {"not-a-face": 10}
    if bad == "template":
        p.protocol_dna.constant_template_suspect = True
    if bad == "unstable":
        p.protocol_dna.mixed_backend_suspect = True
    if bad == "unsupported":
        p.probe_pack_version = "0"
    if bad == "empty":
        p.single_token = {}
    reg.save_profile(p)
    assert not reg.reference_profiles()
    reg.save_profile(fixture(2))
    info = reg.versions(p.profile_id)
    (v,) = info["versions"]
    assert not v["restorable"]
    with pytest.raises(EnrollmentConflict):
        reg.restore(p.profile_id, v["version"], expected_current=info["current"])


def test_drift_requires_comparable_settings_and_returns_no_raw_answers():
    p = fixture()
    second = fixture(1, 100)
    drift = compare_revisions(p, second)
    assert drift["available"] and drift["suspect"] and drift["paired_answers"] == 180
    assert "per_probe" not in drift and "counts" not in drift
    assert not compare_revisions(p, fixture(2))["suspect"]
    for settings in [{}, dict(second.sampling_settings, reasoning_effort="low")]:
        assert (
            compare_revisions(p, second.model_copy(update={"sampling_settings": settings}))[
                "reason"
            ]
            == "settings"
        )
    second.model_id = "other"
    assert compare_revisions(p, second)["reason"] == "different_profile"


def test_refresh_dedup_restore_and_undo_preserve_exact_bytes(reg):
    first, second = fixture(), fixture(1, 100)
    a = reg.save_profile(first)
    original = a.read_bytes()
    reg.save_profile(first)
    assert not reg.versions(first.profile_id)["versions"]
    reg.save_profile(second)
    newer = a.read_bytes()
    info = reg.versions(first.profile_id)
    assert info["drift"]["suspect"]
    (revision,) = info["versions"]
    assert revision["version"] == hashlib.sha256(original).hexdigest()
    assert len(reg.list_profiles()) == len(reg.reference_profiles()) == 1
    reg.restore(first.profile_id, revision["version"], expected_current=info["current"])
    assert a.read_bytes() == original
    undo = reg.versions(first.profile_id)
    assert len(undo["versions"]) == 1
    reg.restore(first.profile_id, info["current"], expected_current=undo["current"])
    assert a.read_bytes() == newer and len(reg.reference_profiles()) == 1
    assert len(reg.versions(first.profile_id)["versions"]) == 1
    assert reg.delete_profile(first.profile_id) and not reg.list_profiles()
    assert not list(reg.user_dir.rglob("*.vp"))


def test_stale_restore_and_tampered_archive_keep_active_version(reg):
    first = fixture()
    path = reg.save_profile(first)
    reg.save_profile(fixture(1))
    old = reg.versions(first.profile_id)
    v = old["versions"][0]["version"]
    reg.save_profile(fixture(2))
    active = path.read_bytes()
    with pytest.raises(EnrollmentConflict):
        reg.restore(first.profile_id, v, expected_current=old["current"])
    (archive,) = reg.user_dir.rglob(v + ".vp")
    archive.write_bytes(b"broken")
    fresh = reg.versions(first.profile_id)
    assert any(not row["valid"] for row in fresh["versions"])
    for invalid in [v, "../invalid", "", fresh["current"]]:
        with pytest.raises(EnrollmentConflict):
            reg.restore(first.profile_id, invalid, expected_current=fresh["current"])
    assert path.read_bytes() == active


def test_older_archive_not_used_as_substitute_for_invalid_latest(reg):
    p = fixture()
    for i in (0, 1, 2):
        reg.save_profile(fixture(i))
    info = reg.versions(p.profile_id)
    latest = info["versions"][0]["version"]
    (path,) = reg.user_dir.rglob(latest + ".vp")
    path.write_bytes(b"{}")
    assert reg.versions(p.profile_id)["drift"] == {"available": False, "reason": "invalid_archive"}


def test_failure_to_archive_aborts_publication(reg, monkeypatch):
    path = reg.save_profile(fixture())
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(reg, "_archive", fail)
    with pytest.raises(OSError):
        reg.save_profile(fixture(1))
    assert path.read_bytes() == before and not list(reg.user_dir.rglob("*.tmp"))


def test_simultaneous_refreshes_keep_each_unique_snapshot(reg):
    def put(seed):
        reg.save_profile(fixture(seed))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(put, range(25)))
    (current,) = reg.list_profiles()
    info = reg.versions(current.profile_id)
    assert len(info["versions"]) == 24 and all(v["valid"] for v in info["versions"])
    assert len({v["version"] for v in info["versions"]} | {info["current"]}) == 25
    assert not list(reg.user_dir.rglob("*.tmp"))


async def test_cli_web_roundtrip_only_with_current_revision_and_no_raw_text(reg, monkeypatch):
    monkeypatch.setattr(web, "_get_registry", lambda: reg)
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: reg)
    a = fixture()
    pid = a.profile_id
    a.notes = "private-test-note"
    a.stylometry.sample_outputs = {"test": "private-sample"}
    file = reg.save_profile(a)
    before = file.read_bytes()
    reg.save_profile(fixture(2, 100))
    runner = CliRunner()
    result = runner.invoke(cli.app, ["fingerprint-versions", pid, "--json"])
    assert result.exit_code == 0, result.output
    info = json.loads(result.output)
    assert all(
        text not in result.output
        for text in ("private-test-note", "private-sample", "single_token")
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://local"
    ) as c:
        base = "/api/profiles/" + pid
        assert (await c.get(base + "/versions")).json() == info
        assert (await c.get("/api/profiles")).json()["profiles"][0]["health"] == info["health"]
        payload = {"version": info["versions"][0]["version"], "expected_current": info["current"]}
        assert (
            await c.post(base + "/restore", json={"version": payload["version"]})
        ).status_code == 422
        assert (await c.post(base + "/restore", json=payload)).status_code == 200
        assert file.read_bytes() == before
        assert (await c.post(base + "/restore", json=payload)).status_code == 409
        undo = runner.invoke(
            cli.app,
            [
                "restore-fingerprint",
                pid,
                "--version",
                info["current"],
                "--current",
                payload["version"],
            ],
        )
        assert undo.exit_code == 0
        assert hashlib.sha256(file.read_bytes()).hexdigest() == info["current"]


def test_official_profiles_are_read_only(reg):
    p = fixture()
    p.source = "official"
    reg.save_profile(p, save_dir=reg.official_dir)
    with pytest.raises(EnrollmentConflict):
        reg.versions(p.profile_id)
    with pytest.raises(EnrollmentConflict):
        reg.restore(p.profile_id, "0" * 64, expected_current="1" * 64)


def test_archives_never_contribute_candidates_even_if_copied_as_json(reg):
    p = fixture()
    reg.save_profile(p)
    old = fixture(1)
    old.profile_id = "should-be-ignored"
    stray = reg.user_dir / ".versions" / "stray.json"
    stray.write_text(old.model_dump_json())
    assert [v.profile_id for v in reg.list_profiles()] == [p.profile_id]
    assert not reg.delete_profile(old.profile_id)


def test_paired_evidence_below_minimum_even_with_good_individual_rates():
    a, b = fixture(), fixture(1)
    keys = list(a.single_token)
    a.single_token = {k: a.single_token[k] for k in keys[:12]}
    b.single_token = {k: b.single_token[k] for k in keys[6:]}
    assert profile_health(a)["usable"] and profile_health(b)["usable"]
    assert compare_revisions(a, b) == {"available": False, "reason": "overlap"}


def test_history_details_require_confirmation_and_escape_untrusted_labels():
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("Node.js is needed for the offline version panel test")
    program = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
let confirmRestore=false,posts=0,refresh=0,restore;
const button={dataset:{restoreIndex:"0"},addEventListener(_,f){restore=f}};
const box={querySelector(){return {addEventListener(){}}},querySelectorAll(){return [button]},scrollIntoView(){}};
const health={usable:true,zh:"短答样本可用",en:"Usable",planned:180,valid:171,age_days:35,review_due:true};
const ctx=vm.createContext({
 document:{getElementById(){return box},addEventListener(){}},
 confirm(){return confirmRestore},
 fetch:async(path,opts)=>{
   if(opts){
     assert.ok(path.endsWith("/restore"));posts++;
     assert.deepEqual(JSON.parse(opts.body),{version:"a".repeat(64),expected_current:"b".repeat(64)});
     return {ok:true};
   }
   return {ok:true,json:async()=>({current:"b".repeat(64),health,created_at:"2026-12-22T00:00:00Z",
     drift:{available:true,suspect:true,permutation_p:.001,paired_answers:170},
     versions:[{version:"a".repeat(64),health,valid:true,restorable:true,created_at:"2026-10-22T00:00:00Z"}]})};
 }
});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
ctx.refresh=()=>refresh++;
vm.runInContext("loadProfiles=refresh",ctx);
(async()=>{
 await vm.runInContext('showVersions("<private>")',ctx);
 assert.ok(box.innerHTML.includes("&lt;private&gt;")&&!box.innerHTML.includes("<private>"));
 assert.ok(box.innerHTML.includes("建议复核")&&box.innerHTML.includes("短答明显偏移"));
 await restore();assert.equal(posts,0);
 confirmRestore=true;await restore();assert.equal(posts,1);assert.equal(refresh,1);
 await vm.runInContext('state.lang="en"; showVersions("sample")',ctx);
 assert.ok(box.innerHTML.includes("Short answers shifted")&&box.innerHTML.includes("171/180"));
})().catch(e=>{console.error(e);process.exitCode=1});
"""
    subprocess.run(["node", "-e", program, str(web.STATIC_DIR / "app.js")], check=True)
