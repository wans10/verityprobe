import json
import socket
from datetime import timedelta
from types import SimpleNamespace

import httpx
import portal
import pytest
import relay
import samples
from summary import overview
from test_portal import GOOD, HEAD, client, wire


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("VP_SITE_DOMAIN", "check.example.org")
    monkeypatch.setenv("VP_SITE_IPS", "192.0.2.3,8.8.4.4")
    monkeypatch.setenv("VP_SAMPLE_DIR", str(tmp_path))
    monkeypatch.delenv("VERITYPROBE_RELAY_HOSTS", raising=False)
    monkeypatch.setenv("VERITYPROBE_SERVER", "1")
    monkeypatch.setenv("VERITYPROBE_OFFLINE", "1")

    def deny(*args, **kwargs):
        pytest.fail("real network")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.mark.parametrize(
    "name",
    [
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "check.example.org",
        "127.0.0.1",
        "internal",
        "a.local",
        "x.localhost",
        "y.internal",
        "192.0.2.8",
        "key@api.example.org",
        "api.example.org/path",
        "foo.example.org:443",
        "foo.example.org.",
        "a-+.com",
        "x.a",
        "😀.org",
        None,
        {},
        "xn--aaa.test.org",
    ],
)
def test_not_relay(name):
    assert not relay.supported(name)


@pytest.mark.parametrize("name", ["api.llmhub.com.cn", "llmhub.com.cn", "api.omninodetech.com", "omninodetech.com"])
def test_preset_relays_are_allowed(name):
    assert relay.supported(name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "addr",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "100.64.0.1",
        "169.254.1.1",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:10.0.0.1",
        "ff02::1",
        "2002::1",
        "64:ff9b::1",
        "192.0.0.9",
        "8.8.4.4",
        "224.0.0.1",
    ],
)
async def test_mixed_rejected(monkeypatch, addr):
    async def resolve(*args, **kwargs):
        return [
            (socket.AF_INET, 0, 0, "", ("8.8.8.8", 443)),
            (socket.AF_INET6 if ":" in addr else socket.AF_INET, 0, 0, "", (addr, 443)),
        ]

    monkeypatch.setattr(
        relay.asyncio, "get_running_loop", lambda: SimpleNamespace(getaddrinfo=resolve)
    )
    with pytest.raises(ValueError):
        await relay.resolve("api.example.org")


@pytest.mark.asyncio
async def test_pinned_once(monkeypatch):
    seen = []

    async def lookup(host, *args, **kwargs):
        seen.append(host)
        return [(socket.AF_INET, 0, 0, "", ("8.8.8.8", 443))]

    async def fake(self, req):
        assert req.url.host == "8.8.8.8"
        assert req.headers["Host"] == req.extensions["sni_hostname"] == "relay.thirdparty.org"
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(relay.asyncio.get_running_loop(), "getaddrinfo", lookup)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fake)
    url = "https://relay.thirdparty.org/v1/responses"
    async with portal.Bounded(url) as t:
        for _ in range(3):
            await t.handle_async_request(httpx.Request("POST", url))
    assert seen == ["relay.thirdparty.org."]


@pytest.mark.asyncio
@pytest.mark.parametrize("consent", [True, False, 1, "yes", None])
async def test_private_consent(consent, monkeypatch, tmp_path):
    async def scan(*args):
        return {
            "verdict": "建议复测",
            "requests": 204,
            "answers": 179,
            "errors": 1,
            "library": 3,
            "version": portal.__version__,
        }

    monkeypatch.setattr(portal, "scan", scan)
    async with client() as c:
        data = {**GOOD, "host": "relay.thirdparty.org", "contribute": consent}
        sealed = await wire(c, data)
        assert not any(
            word in json.dumps(sealed)
            for word in (data["host"], GOOD["model"], GOOD["key"], "contribute")
        )
        r = await c.post("/check", json=sealed, headers=HEAD)
        assert r.status_code == (200 if type(consent) is bool else 400)
        for path in ("/api/history", "/summary", "/records", "/api/samples", "/admin"):
            assert (await c.get(path)).status_code == 404
    if consent is True:
        [f] = list(tmp_path.iterdir())
        assert f.stat().st_mode & 0o777 == 0o600
        assert json.loads(f.read_text()) == {
            "date": samples.today().isoformat(),
            "domain": data["host"],
            "model": GOOD["model"],
            "verdict": "建议复测",
            "requests": 204,
            "answers": 179,
            "rejected": None,
            "errors": 1,
        }
        assert overview(tmp_path)[0]["outcomes"] == {"建议复测": 1}
    else:
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_error_not_stored(monkeypatch, tmp_path):
    async def scan(*args):
        return {"error": "preflight", "requests": 1}

    monkeypatch.setattr(portal, "scan", scan)
    async with client() as c:
        r = await c.post("/check", json=await wire(c, {**GOOD, "contribute": True}), headers=HEAD)
        assert "preflight" in r.text
    assert not list(tmp_path.iterdir())


def test_purge(tmp_path):
    store = samples.Samples(tmp_path)
    for age in [89, 90, 95]:
        (tmp_path / str((samples.today() - timedelta(days=age)).isoformat() + ".jsonl")).touch()
    store.purge()
    assert [x.stem for x in tmp_path.iterdir()] == [
        (samples.today() - timedelta(days=89)).isoformat()
    ]
