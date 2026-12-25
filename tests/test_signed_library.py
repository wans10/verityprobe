"""Offline release, rollback, registry integration and privacy checks."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from verityprobe import cli, library, updates
from verityprobe.coded import CodedRow, align, answer_code, coded
from verityprobe.engine import VerityProbeEngine
from verityprobe.library import BUNDLED, LibraryError, canonical, decode_release
from verityprobe.models import EndpointConfig, FingerprintProfile, SingleTokenDistribution
from verityprobe.profile_health import profile_health
from verityprobe.registry import FingerprintRegistry
from verityprobe.stats import compare_single_token_profiles, rank_candidate_models
from verityprobe.updates import LibraryStore
from verityprobe.web import app as web


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.delenv("VERITYPROBE_OFFLINE", raising=False)
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())

    def release(version, change=None):
        body = json.loads(BUNDLED.read_bytes())["payload"]
        body["version"] = version
        # Synthetic replacement for the intentionally grandfathered, incomplete v1 Opus row.
        for p in body["profiles"]:
            if p["model"] == "claude-opus-5-6":
                p["checks"] = dict.fromkeys(p["checks"], "unknown")
        if change:
            change(body)
        return canonical({"payload": body, "signature": key.sign(canonical(body)).hex()})

    bundled = tmp_path / "seed.json"
    bundled.write_bytes(release(1))
    return LibraryStore(tmp_path, bundled), release


def test_release_quality_and_no_retained_text():
    release = decode_release(BUNDLED.read_bytes())
    assert len(release.profiles) == 6
    assert {p.family for p in release.profiles} == {"openai", "anthropic", "google"}
    for p in release.profiles:
        assert coded(p) and profile_health(p)["valid"] == 180
        assert p.source == "official" and p.depth == "standard"
        assert not p.notes and not p.stylometry.sample_outputs
        assert all(not h.output_snippet for h in p.hard_probes.results.values())
        assert all(
            isinstance(r, CodedRow) and all(k.startswith("~") and len(k) == 65 for k in r.counts)
            for r in p.single_token.values()
        )
        # An untrusted file cannot grant itself the runtime marker.
        assert not profile_health(FingerprintProfile.model_validate(p.model_dump()))["usable"]
    release.profiles[0].single_token.clear()
    assert len(decode_release(BUNDLED.read_bytes()).profiles[0].single_token) == 18


def test_offline_registry_distinct_from_private_files(tmp_path, monkeypatch):
    monkeypatch.setattr(updates, "DEFAULT_HOME", tmp_path)
    monkeypatch.setattr("verityprobe.registry.USER_FINGERPRINTS_DIR", tmp_path / "private")
    assert len(FingerprintRegistry().reference_profiles()) == 6
    assert not FingerprintRegistry(user_dir=tmp_path).list_profiles()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "kind",
    [
        "signature",
        "corrupt",
        "counts",
        "text",
        "alias",
        "extra",
        "version",
        "duplicate",
        "pack",
        "future",
        "oversize",
        "settings",
        "wire_inconsistent",
        "wire_empty",
    ],
)
def test_bad_updates_keep_selected_release(fake, kind):
    store, make = fake
    store.install(make(2))

    def edit(data):
        p = data["profiles"][0]
        if kind == "counts":
            p["rows"][next(iter(p["rows"]))] = {"1" * 64: 0}
        if kind == "text":
            p["rows"][next(iter(p["rows"]))] = {"raw answer": 10}
        if kind == "extra":
            p["notes"] = "not for distribution"
        if kind == "version":
            data["version"] = True
        if kind == "duplicate":
            data["profiles"].append(p)
        if kind == "pack":
            data["pack"] = "new"
        if kind == "future":
            data["released"] = "2999-12-31"
        if kind == "alias":
            p["model"] = "sim-private"
        if kind == "settings":
            p["settings"]["api_key"] = "unexpected"
        if kind == "wire_inconsistent":
            p["settings"]["token_param"] = "max_tokens"
        if kind == "wire_empty":
            p["settings"]["token_param"] = None

    raw = make(3, edit)
    if kind == "signature":
        raw = raw.replace(b'"version":3', b'"version":4')
    if kind == "corrupt":
        raw = raw[:50]
    if kind == "oversize":
        raw = b"x" * (library.MAX_SIZE + 1)
    with pytest.raises(LibraryError):
        store.install(raw)
    assert store.current().version == 2


def test_version_control_and_recovery(fake):
    store, make = fake
    with pytest.raises(LibraryError, match="no_previous"):
        store.action("rollback")
    store.install(make(2))
    store.install(make(3))
    assert store.status()["previous"] == 2
    assert store.action("rollback")["version"] == 2
    assert store.status()["automatic"] is False
    assert store.install(make(4), automatic=True)["version"] == 2
    with pytest.raises(LibraryError, match="older_version"):
        store.install(make(1))
    with pytest.raises(LibraryError, match="version_conflict"):
        store.install(make(3, lambda data: data["profiles"].reverse()))
    assert store.action("enable")["version"] == 3
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE versions SET raw=? WHERE version=3", (b"invalid",))
    assert store.status()["error"] == "corrupt_cache"
    assert store.current().version == 2
    assert store.install(make(3))["version"] == 3


def test_parallel_update_high_water_mark(fake):
    store, make = fake

    def attempt(raw):
        try:
            store.install(raw)
        except LibraryError as e:
            assert str(e) == "older_version"

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(attempt, [make(i) for i in (2, 3, 5, 4, 6, 8, 7)]))
    assert store.current().version == 8


async def test_automatic_cadence_and_no_credentials(fake, monkeypatch):
    store, make = fake
    calls = []

    def serve(req):
        assert str(req.url) == updates.ORIGIN and req.method == "GET"
        assert not set(req.headers) & {"authorization", "x-api-key", "cookie"}
        calls.append(1)
        return httpx.Response(200, content=make(2))

    t = httpx.MockTransport(serve)
    assert (await store.check(automatic=True, transport=t))["version"] == 2
    await store.check(automatic=True, transport=t)
    assert len(calls) == 1
    stamp = store.status()["last_check"]
    monkeypatch.setattr(updates.time, "time", lambda: stamp + updates.INTERVAL + 1)
    await store.check(automatic=True, transport=t)
    assert len(calls) == 2
    store.action("disable")
    await store.check(automatic=True, transport=t)
    monkeypatch.setenv("VERITYPROBE_OFFLINE", "1")
    with pytest.raises(LibraryError, match="offline"):
        await store.check(transport=t)
    assert len(calls) == 2


@pytest.mark.parametrize("status", [302, 403, 404, 503])
async def test_no_redirect_or_damage(fake, status):
    store, make = fake

    def serve(req):
        assert str(req.url) == updates.ORIGIN
        return httpx.Response(
            status, headers={"Location": "https://elsewhere.example/"}, content=make(2)
        )

    with pytest.raises(LibraryError):
        await store.check(transport=httpx.MockTransport(serve))
    assert store.status()["version"] == 1 and store.status()["error"] == "download_failed"


def test_web_and_cli_management(fake, monkeypatch):
    store, make = fake
    monkeypatch.setattr(web, "LibraryStore", lambda: store)
    monkeypatch.setattr(updates, "LibraryStore", lambda: store)
    store.install(make(2))
    with TestClient(web.app) as client:
        assert client.get("/api/library").json()["version"] == 2
        assert client.post("/api/library/rollback", json={}).json()["version"] == 1
        assert client.post("/api/library/rollback", json={}).status_code == 409
    r = CliRunner().invoke(cli.app, ["library", "enable"])
    assert r.exit_code == 0 and json.loads(r.stdout)["version"] == 2


def test_encoded_matches_use_only_current_query():
    p = decode_release(BUNDLED.read_bytes()).profiles[0]
    k = next(iter(p.single_token))
    first = answer_code(k, "demo")
    other = answer_code(k, "different")
    p.single_token[k].counts = {first: 4, other: 6}
    q = p.model_copy(
        update={
            "single_token": {
                k: SingleTokenDistribution(probe_id=k, counts={"demo": 10}, total_trials=10)
            }
        }
    )
    paired = align(p, q)
    assert paired.single_token[k].counts == {"demo": 4, other: 6}
    assert first in p.single_token[k].counts
    assert answer_code(k, "demo") != answer_code("other", "demo")
    assert "different" not in paired.model_dump_json()


async def test_real_registry_route_needs_only_target_key(monkeypatch, tmp_path):
    monkeypatch.setattr(updates, "DEFAULT_HOME", tmp_path)
    refs = FingerprintRegistry().reference_profiles()
    engine = VerityProbeEngine()
    base = refs[0]
    ep = EndpointConfig(
        provider="anthropic",
        base_url="https://relay.example",
        model=base.model_id,
        api_key="temporary-test-key",
    )

    # Mechanical self-consistency only, not an accuracy example.
    async def probe(endpoint):
        assert endpoint == ep
        return {"ok": True}

    async def sample(endpoint, **kw):
        assert endpoint == ep
        return base.model_copy(deep=True), {
            "total_calls": 203,
            "usable_answers": 180,
            "rejected_answers": 0,
            "sampling_settings": base.sampling_settings,
            "sample_errors": [],
            "error_count": 0,
            "empty_count": 0,
        }

    monkeypatch.setattr(engine.client, "preflight", probe)
    monkeypatch.setattr(engine, "collect_fingerprint", sample)
    r = await engine.verify_against_registry(ep)
    assert r.reference_info["profile_id"] == base.profile_id and r.similarity_status == "measured"
    assert r.reference_info["library_version"] == 1
    assert r.layers[0].details["n_permutations"] == 9999
    assert rank_candidate_models(base, refs)[1][0].model_id == base.model_id
    assert compare_single_token_profiles(base.single_token, base.single_token)["permutation_p"] == 1


def test_damaged_rollback_does_not_reactivate_rejected_version(fake):
    store, make = fake
    store.install(make(2))
    store.install(make(3))
    store.action("rollback")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE versions SET raw = 'malformed' WHERE version = 2")
    info = store.status()
    assert info["version"] == 1 and info["highest"] == 3
    assert info["pinned"] and not info["automatic"] and info["error"] == "corrupt_cache"
    assert store.action("enable")["version"] == 3


async def test_corrupt_settings_fail_closed(fake):
    store, make = fake
    store.install(make(2))
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE settings SET error='untrusted', auto=8")
    info = await store.check(automatic=True, transport=httpx.MockTransport(lambda _: pytest.fail()))
    assert info["error"] == "invalid_store" and not info["automatic"]
    assert info["version"] == 1
    assert "untrusted" not in json.dumps(info)


async def test_download_limit_and_signature_before_install(fake):
    store, make = fake
    store.install(make(2))
    for bad, reason in (
        (b"x" * (library.MAX_SIZE + 1), "invalid_size"),
        (make(3).replace(b'"version":3', b'"version":4'), "invalid_signature"),
    ):
        transport = httpx.MockTransport(lambda req, data=bad: httpx.Response(200, content=data))
        with pytest.raises(LibraryError, match=reason):
            await store.check(transport=transport)
        info = store.status()
        assert info["version"] == 2 and info["error"] == reason
        assert not info["pinned"]


async def test_update_failure_does_not_clear_rollback(fake):
    store, make = fake
    store.install(make(2))
    store.action("rollback")
    with pytest.raises(LibraryError, match="older_version"):
        await store.check(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=make(1)))
        )
    assert store.status()["pinned"] and store.current().version == 1
    updated = await store.check(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=make(2)))
    )
    assert not updated["pinned"] and updated["version"] == 2 and not updated["automatic"]


async def test_background_download_discarded_if_user_pauses(fake):
    store, make = fake

    def respond(req):
        store.action("disable")
        return httpx.Response(200, content=make(2))

    info = await store.check(automatic=True, transport=httpx.MockTransport(respond))
    assert info["version"] == 1 and not info["automatic"]


def test_web_lifetime_has_one_background_task(monkeypatch):
    import asyncio
    import threading

    events = []
    started = threading.Event()

    async def poll():
        events.append("start")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("stop")

    def fake_run(application, **kwargs):
        with TestClient(application, base_url="http://localhost") as tc:
            assert started.wait(2)
            assert tc.get("/api/health").status_code == 200
            assert events == ["start"]

    monkeypatch.setattr(web, "periodic_updates", poll)
    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    assert CliRunner().invoke(cli.app, ["web", "--no-browser"]).exit_code == 0
    assert events == ["start", "stop"]
    with TestClient(web.app) as tc:
        assert tc.get("/api/health").status_code == 200
    assert events == ["start", "stop"]


def test_default_registry_shows_read_only_signed_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(updates, "DEFAULT_HOME", tmp_path)
    monkeypatch.setattr("verityprobe.registry.USER_FINGERPRINTS_DIR", tmp_path / "private")
    with TestClient(web.app) as client:
        rows = client.get("/api/profiles").json()["profiles"]
        assert len([r for r in rows if r["distributed"] and r["health"]["usable"]]) == 6
        pid = next(r["profile_id"] for r in rows if r["distributed"])
        assert client.delete(f"/api/profiles/{pid}").status_code == 404
        assert client.get(f"/api/profiles/{pid}/public").status_code == 404
        assert client.get(f"/api/profiles/{pid}/download").json()["source"] == "official"
        assert len(client.get("/api/profiles").json()["profiles"]) == len(rows)
