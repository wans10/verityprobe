"""Run the remote boundary in-process. No network access or user secrets."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import verityprobe.config as config
import verityprobe.egress as egress
import verityprobe.web.app as service
from verityprobe.cli import app as cli
from verityprobe.providers import UnifiedLLMClient
from verityprobe.web.security import AccessGuard, server_password

KEY = "test-credential-that-is-never-saved"
ORIGIN = "http://127.0.0.1:8765"
ADMIN = ("admin", "synthetic-password-only")
VERIFY = {
    "target_base_url": "https://relay.example/v1",
    "target_api_key": KEY,
    "target_model": "test-model",
    "mode": "registry",
}


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setenv("VERITYPROBE_SERVER", "1")
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "relay.example")
    monkeypatch.setattr(config, "KEYS_FILE", tmp_path / "keys.json")
    monkeypatch.setattr(service, "SERVER", True)
    monkeypatch.setattr(service, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(service, "_JOBS", {})
    monkeypatch.setattr(service, "_SERVER_SLOTS", asyncio.Semaphore(4))
    monkeypatch.setattr(
        egress, "resolve_public", AsyncMock(side_effect=AssertionError("unexpected DNS"))
    )
    with TestClient(AccessGuard(service.app, password=ADMIN[1]), base_url=ORIGIN) as tc:
        yield tc


def test_non_loopback_needs_password(monkeypatch):
    monkeypatch.delenv("VERITYPROBE_SERVER", raising=False)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("unexpected server"))
    r = CliRunner().invoke(cli, ["web", "--host", "0.0.0.0", "--no-browser"])
    assert r.exit_code == 2


def test_password_creation_permissions_and_strict_override(tmp_path, monkeypatch):
    monkeypatch.delenv("VERITYPROBE_PASSWORD_FILE", raising=False)
    first = server_password(tmp_path)
    assert server_password(tmp_path) == first and len(first) >= 32
    path = tmp_path / "web-password"
    assert path.stat().st_mode & 0o777 == 0o600
    path.chmod(0o644)
    with pytest.raises(RuntimeError):
        server_password(tmp_path)
    external = tmp_path / "file"
    monkeypatch.setenv("VERITYPROBE_PASSWORD_FILE", str(external))
    with pytest.raises(FileNotFoundError):
        server_password(tmp_path)
    external.write_text("too short")
    with pytest.raises(RuntimeError):
        server_password(tmp_path)
    external.write_text(ADMIN[1] + "\n")
    assert server_password(tmp_path) == ADMIN[1]


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/static/app.js",
        "/api/presets",
        "/api/history",
        "/api/profiles",
        "/api/jobs/not-found/events",
        "/openapi.json",
    ],
)
def test_login_required(owner, path):
    res = owner.get(path)
    assert res.status_code == 401
    assert res.headers["www-authenticate"].startswith("Basic")
    assert owner.get(path, auth=("admin", "wrong")).status_code == 401


def test_protected_ui_health_and_rate_limit(owner):
    assert owner.get("/api/health").json()["status"] == "ok"
    for _ in range(30):
        assert owner.get("/").status_code == 401
    assert owner.get("/").status_code == 429
    res = owner.get("/", auth=ADMIN)
    assert res.status_code == 200 and "VerityProbe" in res.text
    assert res.headers["cache-control"] == "no-store"
    assert "frame-ancestors 'none'" in res.headers["content-security-policy"]
    assert owner.get("/api/presets", auth=ADMIN).json()["server"] is True
    for _ in range(60):
        assert owner.post("/api/keys", auth=ADMIN, json={"keys": {}}).status_code == 403
    assert owner.post("/api/keys", auth=ADMIN, json={"keys": {}}).status_code == 429


def test_unauthorized_post_and_untrusted_origin(owner):
    path = "/api/jobs/verify"
    assert owner.post(path, json=VERIFY).status_code == 401
    for headers in (
        {"Host": "other.example"},
        {"Origin": "null"},
        {"Origin": "http://localhost:1234"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert owner.post(path, json=VERIFY, headers=headers, auth=ADMIN).status_code in (400, 403)
    assert owner.post(path, auth=ADMIN, content="{}").status_code == 415
    res = owner.post(path, auth=ADMIN, json={**VERIFY, "depth": KEY}, headers={"Origin": ORIGIN})
    assert res.status_code == 422 and KEY not in res.text and not service._JOBS


def test_ui_keys_and_config_are_separate(owner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_FILE", raising=False)
    res = owner.post("/api/keys", auth=ADMIN, json={"keys": {"openai": KEY}})
    assert res.status_code == 403 and KEY not in res.text and not config.KEYS_FILE.exists()
    Path(".env").write_text("OPENAI_API_KEY=" + KEY)
    config.save_keys({"openai": KEY})
    assert config.resolve_provider_key("openai") == ""
    p = tmp_path / "provider"
    p.write_text(KEY)
    monkeypatch.setenv("OPENAI_API_KEY_FILE", str(p))
    assert config.resolve_provider_key("openai") == KEY
    res = owner.get("/api/presets", auth=ADMIN)
    assert KEY not in res.text and config.mask_key(KEY) not in res.text
    assert next(r for r in res.json()["providers"] if r["id"] == "openai")["configured"]


def test_demo_and_history_stay_available(owner):
    res = owner.post("/api/demo", json={"scenario": "genuine_gpt", "depth": "quick"}, auth=ADMIN)
    assert res.status_code == 200
    jid = res.json()["job_id"]
    assert owner.get(f"/api/jobs/{jid}/export", auth=ADMIN).status_code == 200
    assert owner.get(f"/api/jobs/{jid}/export").status_code == 401
    assert len(owner.get("/api/history", auth=ADMIN).json()["items"]) == 1


@pytest.mark.parametrize(
    "address",
    [
        "http://relay.example/v1",
        "https://relay.example:8765",
        "https://notrelay.example",
        "https://child.relay.example",
        "https://relay.example?query=x",
        "https://127.0.0.1",
        "https://user@relay.example",
        "https://[::1]",
        "mock://local",
        "https://relay.example/#extra",
    ],
)
def test_restricted_destinations_before_scheduling(owner, address):
    bad = {**VERIFY, "target_base_url": address}
    for path in ("/api/jobs/verify", "/api/jobs/identify"):
        res = owner.post(path, auth=ADMIN, json=bad)
        assert res.status_code == 400 and KEY not in res.text
    res = owner.post(
        "/api/jobs/verify-batch", auth=ADMIN, json={"layout": "endpoints", "items": [VERIFY, bad]}
    )
    assert res.status_code == 400 and not service._JOBS


def test_service_capacity_is_checked_before_batch(owner):
    service._JOBS.update({str(i): {"status": "queued"} for i in range(19)})
    items = [VERIFY, {**VERIFY, "target_model": "second"}]
    r = owner.post("/api/jobs/verify-batch", auth=ADMIN, json={"layout": "models", "items": items})
    assert r.status_code == 429 and len(service._JOBS) == 19


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "192.168.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "224.0.0.1",
        "::1",
        "fd00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
    ],
)
async def test_mixed_dns_answers_fail_closed(monkeypatch, ip):
    lookup = AsyncMock(return_value=[(0, 0, 0, 0, (a, 443)) for a in ("1.1.1.1", ip)])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    with pytest.raises(ValueError):
        await egress.resolve_public("relay.example")


async def test_pinned_connections_retain_domain_and_isolate_hosts(monkeypatch):
    monkeypatch.setenv("VERITYPROBE_SERVER", "1")
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "a.example,b.example")
    resolve = AsyncMock(return_value="1.1.1.1")
    monkeypatch.setattr(egress, "resolve_public", resolve)
    sent = []

    async def capture(self, request):
        sent.append(
            (self, request.url.host, request.headers["Host"], request.extensions["sni_hostname"])
        )
        return httpx.Response(302, headers={"Location": "https://unapproved.example/"}, content=b"")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", capture)
    async with UnifiedLLMClient() as llm:
        client = llm._get_client()
        for host in ("a.example", "b.example", "a.example"):
            res = await client.post("https://" + host + "/v1", json={"test": 1})
            assert res.status_code == 302 and res.request.url.host == host
            assert sent[-1][1:] == ("1.1.1.1", host, host)
        with pytest.raises(httpx.ConnectError):
            await client.get("https://unapproved.example/")
    assert resolve.await_count == 2 and len(sent) == 3
    assert sent[0][0] is sent[2][0] and sent[0][0] is not sent[1][0]


async def test_capacity_shared_across_independently_queued_jobs(monkeypatch):
    monkeypatch.setattr(service, "SERVER", True)
    monkeypatch.setattr(service, "_JOBS", {})
    monkeypatch.setattr(service, "_VERIFY_TASKS", set())
    monkeypatch.setattr(service, "_SERVER_SLOTS", asyncio.Semaphore(4))
    active = maximum = 0
    gate = asyncio.Event()

    async def wait():
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await gate.wait()
        active -= 1

    ids = []
    for kind in ("verify", "identify", "enroll") * 3:
        job_id, _ = service._create_job(kind)
        service._schedule(job_id, wait)
        ids.append(job_id)
    await asyncio.sleep(0)
    assert [service._JOBS[k]["status"] for k in ids] == ["running"] * 4 + ["queued"] * 5
    gate.set()
    await asyncio.gather(*service._VERIFY_TASKS)
    assert maximum == 4 and not active


@pytest.mark.parametrize(
    "hosts",
    ["*", "https://relay.example", "localhost", "127.0.0.1", "*.example", "relay.example:443"],
)
def test_no_ambiguous_relay_config(monkeypatch, hosts):
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", hosts)
    with pytest.raises(ValueError):
        egress.relay_hosts()


def test_mode_guard_and_official_routing(monkeypatch):
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "a.example,b.example")
    for url in (
        "https://a.example/v1",
        "https://b.example/v1",
        "https://api.openai.com/v1",
        "https://api.anthropic.com",
    ):
        egress.check_base_url(url)
    monkeypatch.setenv("VERITYPROBE_SERVER", "invalid")
    with pytest.raises(ValueError):
        config.server_enabled()


def test_cli_local_launch_does_not_request_remote_access(monkeypatch):
    monkeypatch.delenv("VERITYPROBE_SERVER", raising=False)
    seen = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.append((app, kw)))
    res = CliRunner().invoke(cli, ["web", "--no-browser"])
    assert res.exit_code == 0 and len(seen) == 1
    local, kwargs = seen[0]
    assert kwargs["host"] == "127.0.0.1" and kwargs["proxy_headers"] is False
    with TestClient(local, base_url=ORIGIN) as tc:
        assert tc.get("/").status_code == 200
        assert tc.get("/", headers={"Host": "untrusted.example"}).status_code == 400
        assert (
            tc.delete("/api/history", headers={"Origin": "https://other.example"}).status_code
            == 403
        )
