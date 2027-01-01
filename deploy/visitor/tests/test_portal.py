import asyncio
import json
import socket
from contextlib import asynccontextmanager

import httpx
import portal
import pytest
from envelope_test_helper import sealed

from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.providers import MOCK_PERSONAS


async def wire(c, data):
    r = await c.get("/ticket", headers=HEAD)
    assert r.status_code == 200
    return sealed(r.json(), data)


HEAD = {
    "Origin": "https://check.example.org",
    "X-Forwarded-Proto": "https",
    "X-Site-Client": "192.0.2.21",
}
GOOD = {
    "host": "api.example.org",
    "model": "gpt-6-luna",
    "key": "test-key-never-log",
    "confirm": True,
}
WORDS = MOCK_PERSONAS["sim-gpt-flagship"]["single_token"]
TEXT = {v.prompt: next(iter(WORDS[k])) for k, v in PROBE_BY_ID.items() if k in WORDS}
pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def conf(monkeypatch, tmp_path):
    monkeypatch.setenv("VP_SITE_DOMAIN", "check.example.org")
    monkeypatch.delenv("VERITYPROBE_RELAY_HOSTS", raising=False)
    monkeypatch.setenv("VP_SAMPLE_DIR", str(tmp_path))
    monkeypatch.setenv("VP_SITE_IPS", "192.0.2.3")
    monkeypatch.setenv("VERITYPROBE_SERVER", "1")
    monkeypatch.setenv("VERITYPROBE_OFFLINE", "1")
    monkeypatch.delenv("VERITYPROBE_REVIEW_PANEL", raising=False)

    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@asynccontextmanager
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=portal.create_app()), base_url=HEAD["Origin"]
    ) as c:
        yield c


def records(response):
    assert response.headers["cache-control"].startswith("no-store")
    assert GOOD["key"] not in response.text and GOOD["host"] not in response.text
    return [json.loads(x) for x in response.text.splitlines()]


async def test_no_owner_surface_or_persistence():
    async with client() as c:
        for k in (
            "/api/keys",
            "/api/history",
            "/api/jobs",
            "/api/jobs/x/export",
            "/docs",
            "/openapi.json",
            "/check",
        ):
            assert (await c.get(k)).status_code in (404, 405)
        for k in ("/", "/site.js", "/site.css", "/favicon.svg", "/health", "/options"):
            r = await c.get(k)
            assert r.status_code == 200 and "set-cookie" not in r.headers
            assert (
                r.headers["x-frame-options"] == "DENY"
                and "connect-src 'self'" in r.headers["content-security-policy"]
            )
        cfg = (await c.get("/options")).json()
        assert len(cfg["models"]) == 12 and cfg["limit"] == 204


@pytest.mark.parametrize(
    "patch",
    [
        {"host": "api.llmhub.com.cn"},
        {"host": "http://api.example.org"},
        {"host": "api.example.org:443"},
        {"host": "api.example.org/path"},
        {"model": "other"},
        {"key": ""},
        {"key": "a\nb"},
        {"confirm": False},
        {"confirm": 1},
        {"key": 123},
        {"key": "a" * 1100},
        {"key": "a" * 5000},
        {"job_id": "x"},
    ],
)
async def test_bad_input(patch):
    async with client() as c:
        r = await c.post("/check", json=await wire(c, {**GOOD, **patch}), headers=HEAD)
    assert r.status_code in (400, 413)
    assert records(r)[0]["error"] in ("format", "input")


async def test_headers_and_duplicate():
    async with client() as c:
        for patch in [
            {"origin": "https://outside.example.org"},
            {"x-site-client": "bad"},
            {"x-forwarded-proto": "http"},
            {"sec-fetch-site": "cross-site"},
        ]:
            assert (await c.post("/check", headers={**HEAD, **patch}, json=GOOD)).status_code == 403
        assert (await c.post("/check", json=GOOD)).status_code == 403
        assert (await c.post("/check?raw=no", headers=HEAD, json=GOOD)).status_code == 403
        assert (await c.post("/check", headers=HEAD, content="{}")).status_code == 415
        r = await c.post(
            "/check",
            headers={**HEAD, "Content-Type": "application/json"},
            content=json.dumps(GOOD)[:-1] + ',"key":"b"}',
        )
        assert r.status_code == 400


@pytest.mark.parametrize("model", portal.ORDER)
async def test_full_signed_scan(monkeypatch, model, caplog):
    seen = []
    provider = portal.MODELS[model]

    async def serve(self, req):
        body = json.loads(req.content)
        seen.append(req.url.path)
        assert req.url.host == GOOD["host"] and req.headers.get("accept-encoding") == "identity"
        if provider == "openai":
            assert req.headers["authorization"] == "Bearer " + GOOD["key"]
            assert body["reasoning"]["effort"] == "low" and body["store"] is False
            prompt = body["input"]
        elif provider == "anthropic":
            assert req.headers["x-api-key"] == GOOD["key"]
            prompt = body["messages"][0]["content"]
        else:
            assert req.headers["x-goog-api-key"] == GOOD["key"]
            prompt = body["contents"][0]["parts"][0]["text"]
        text = TEXT.get(prompt, "7")
        raw = {
            "status": "completed",
            "output_text": text,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usage": {"input_tokens": len(prompt), "output_tokens": 2},
            "usageMetadata": {
                "promptTokenCount": len(prompt),
                "candidatesTokenCount": 2,
            },
        }
        return httpx.Response(200, json=raw, headers={"set-cookie": "s=discard"}, request=req)

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", serve)
    async with client() as c:
        r = await c.post("/check", headers=HEAD, json=await wire(c, {**GOOD, "model": model}))
    result = records(r)[-1]
    assert result.get("answers") == 180, result
    assert result["requests"] == len(seen) == 204
    assert set(seen) == {portal.ROUTES[provider].format(model)}
    assert result["library"] == 3 and result["verdict"] in portal.LABELS.values()
    assert GOOD["key"] not in caplog.text and "s=discard" not in r.text


@pytest.mark.parametrize("status", [302, 400, 401, 403, 404, 429, 500, 502])
async def test_one_request_no_echo(monkeypatch, status):
    seen = []

    async def fail(self, req):
        seen.append(1)
        return httpx.Response(
            status,
            text=GOOD["key"],
            headers={"Location": "https://other.example.org"},
            request=req,
        )

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", fail)
    async with client() as c:
        r = await c.post("/check", headers=HEAD, json=await wire(c, GOOD))
    assert len(seen) == 1 and "error" in records(r)[-1]


async def test_independent_visitors_and_gate(monkeypatch):
    trials = []

    async def fake(host, model, key, on_progress, protocol):
        trials.append((host, key))
        await asyncio.sleep(0.05)
        return {"requests": 1 if host == GOOD["host"] else 2}

    monkeypatch.setattr(portal, "scan", fake)
    async with client() as c:
        a, b, busy = await asyncio.gather(
            c.post("/check", headers=HEAD, json=await wire(c, GOOD)),
            c.post(
                "/check",
                headers={**HEAD, "X-Site-Client": "192.0.2.22"},
                json=await wire(c, {**GOOD, "host": "relay.example.org", "key": "key2"}),
            ),
            c.post("/check", headers=HEAD, json=await wire(c, GOOD)),
        )
        assert sorted(trials) == [
            (GOOD["host"], GOOD["key"]),
            ("relay.example.org", "key2"),
        ]
        assert records(a)[-1]["requests"] == 1 and records(b)[-1]["requests"] == 2
        assert records(busy)[-1] == {"error": "busy"}
        for _ in range(5):
            assert (
                records(await c.post("/check", headers=HEAD, json=await wire(c, GOOD)))[-1][
                    "requests"
                ]
                == 1
            )
        assert records(await c.post("/check", headers=HEAD, json=await wire(c, GOOD)))[-1] == {
            "error": "busy"
        }


async def test_stop_on_disconnect(monkeypatch):
    began = asyncio.Event()
    finished = asyncio.Event()

    async def pending(*args):
        began.set()
        try:
            await asyncio.sleep(99)
        finally:
            finished.set()

    monkeypatch.setattr(portal, "scan", pending)
    app = portal.create_app()
    headers = {**HEAD, "content-type": "application/json", "host": "check.example.org"}
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/check",
        "scheme": "https",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=HEAD["Origin"]
    ) as c:
        body = await wire(c, GOOD)
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {
                "type": "http.request",
                "body": json.dumps(body).encode(),
                "more_body": False,
            }
        await began.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        pass

    await asyncio.wait_for(app(scope, receive, send), 2)
    assert finished.is_set()


async def test_budget_never_sends_205th_request(monkeypatch):
    calls = []

    async def serve(self, request):
        calls.append(1)
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", serve)
    url = "https://api.example.org/v1/responses"
    async with portal.Bounded(url) as t:
        for _ in range(204):
            await t.handle_async_request(httpx.Request("POST", url))
        with pytest.raises(portal.RequestStopped):
            await t.handle_async_request(httpx.Request("POST", url))
    assert len(calls) == 204


async def test_oversize_and_unexpected_route(monkeypatch):
    calls = []

    async def serve(self, request):
        calls.append(1)
        return httpx.Response(200, content=b"X" * (portal.MAX_REPLY + 1))

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", serve)
    url = "https://api.example.org/v1/responses"
    async with portal.Bounded(url) as tx:
        for candidate in ("https://relay.example.org/v1/responses", url + "?diff", url):
            with pytest.raises(portal.RequestStopped):
                await tx.handle_async_request(httpx.Request("POST", candidate))
    assert len(calls) == 1


async def test_public_origin_has_no_access_to_user_library(monkeypatch):
    monkeypatch.setenv("VERITYPROBE_REVIEW_PANEL", "not-available")
    with pytest.raises(RuntimeError):
        portal.create_app()
    monkeypatch.delenv("VERITYPROBE_REVIEW_PANEL")
    monkeypatch.setenv("VP_SITE_DOMAIN", "127.0.0.1")
    with pytest.raises(RuntimeError):
        portal.create_app()
    monkeypatch.setenv("VP_SITE_DOMAIN", "check.example.org")
    monkeypatch.delenv("VP_SITE_IPS")
    with pytest.raises(RuntimeError):
        portal.create_app()


@pytest.mark.parametrize(
    "case",
    [
        "plaintext",
        "invalid",
        "switched",
        "model",
        "expired",
        "no-ticket",
        "prior",
        "used",
        "wrong-type",
    ],
)
async def test_envelopes(monkeypatch, case):
    seen = []

    async def mock(host, model, key, progress, protocol):
        seen.append(key)
        return {"requests": 1}

    monkeypatch.setattr(portal, "scan", mock)
    async with client() as c:
        body = await wire(c, GOOD)
        assert GOOD["key"] not in json.dumps(body)
        if case == "plaintext":
            body = GOOD
        elif case == "invalid":
            body["credential"] = body["credential"][:-4] + "_XXX"
        elif case == "switched":
            body["host"] = "relay.example.org"
        elif case == "model":
            body["model"] = "gemini-4-carbon"
        elif case == "expired":
            from types import SimpleNamespace

            import credential

            monkeypatch.setattr(credential, "time", SimpleNamespace(monotonic=lambda: float("inf")))
        elif case == "no-ticket":
            body.pop("ticket")
        elif case == "wrong-type":
            body["ticket"] = []
        elif case == "prior":
            async with client() as fresh:
                body = await wire(fresh, GOOD)
        elif case == "used":
            assert (await c.post("/check", json=body, headers=HEAD)).status_code == 200
            assert seen == [GOOD["key"]]
            seen.clear()
        r = await c.post("/check", json=body, headers=HEAD)
        assert r.status_code == 400 and not seen
        assert r.json() == {"error": "input"}


async def test_ticket_requires_https():
    async with client() as c:
        assert (await c.get("/ticket")).status_code == 403
        assert (await c.get("/ticket?test=1", headers=HEAD)).status_code == 403
        one = await c.get("/ticket", headers=HEAD)
        two = await c.get("/ticket", headers=HEAD)
        assert (
            "no-store" in one.headers["cache-control"]
            and one.json()["ticket"] != two.json()["ticket"]
        )


@pytest.mark.parametrize("model", portal.ORDER)
@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "anthropic", "gemini"])
async def test_every_protocol(model, protocol, monkeypatch, tmp_path):
    seen = []

    async def fake(self, req):
        body = json.loads(req.content)
        assert req.url.host == GOOD["host"]
        assert req.url.path == portal.PROTOCOLS[protocol].format(model)
        if protocol == "gemini":
            assert req.headers["x-goog-api-key"] == GOOD["key"]
            prompt = body["contents"][0]["parts"][0]["text"]
        else:
            assert body["model"] == model
            if protocol == "anthropic":
                assert req.headers["x-api-key"] == GOOD["key"]
            else:
                assert req.headers["authorization"] == "Bearer " + GOOD["key"]
            prompt = body["input"] if protocol == "responses" else body["messages"][0]["content"]
        seen.append(req.url.path)
        text = TEXT.get(prompt, "7")
        raw = {
            "status": "completed",
            "output_text": text,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "choices": [
                {
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": 2,
                "input_tokens": len(prompt),
                "output_tokens": 2,
            },
            "usageMetadata": {
                "promptTokenCount": len(prompt),
                "candidatesTokenCount": 2,
            },
        }
        return httpx.Response(200, json=raw, request=req)

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", fake)
    async with client() as c:
        body = await wire(c, {**GOOD, "model": model, "protocol": protocol, "contribute": True})
        assert "protocol" not in body
        r = await c.post("/check", headers=HEAD, json=body)
    assert r.status_code == 200, r.text
    last = records(r)[-1]
    assert len(seen) == 204 and last["answers"] == 180 and last["protocol"] == protocol, last
    if protocol != portal.NATIVE[model]:
        assert last["verdict"].startswith("跨协议") and "疑似换模" not in last["verdict"]
    assert last["contributed"] is True
    assert "protocol" not in json.loads(next(tmp_path.iterdir()).read_text())


@pytest.mark.parametrize("bad", ["/custom", "http://example.org", None, 42, {}, False])
async def test_bad_protocol(bad):
    async with client() as c:
        r = await c.post("/check", json=await wire(c, {**GOOD, "protocol": bad}), headers=HEAD)
        assert r.status_code == 400


@pytest.mark.parametrize("model", ["gpt-6-luna", "gemini-4-carbon"])
async def test_window_retest_is_visible_but_does_not_expand_consent(model, monkeypatch, tmp_path):
    from benchmarks.relay_lab import Script, simulated

    script = Script("sim-kimi-k2", 701)
    calls = 0

    async def serve(self, req):
        nonlocal calls
        calls += 1
        assert req.url.path == "/v1/chat/completions" and req.url.host == GOOD["host"]
        text, count = script.draw(json.loads(req.content)["messages"][0]["content"])
        return httpx.Response(200, json=simulated(text, count, calls), request=req)

    monkeypatch.setattr(portal.PublicTransport, "handle_async_request", serve)
    async with client() as c:
        payload = await wire(
            c, {**GOOD, "model": model, "protocol": "chat_completions", "contribute": True}
        )
        result = records(await c.post("/check", headers=HEAD, json=payload))[-1]
    assert result["verdict"] == "跨协议 · 建议复测"
    assert result["window_review"] is True and result["answers"] == 180
    assert calls == result["requests"] == 204 and result["contributed"]
    [path] = list(tmp_path.iterdir())
    assert set(json.loads(path.read_text())) == {
        "domain",
        "date",
        "model",
        "verdict",
        "requests",
        "answers",
        "errors",
        "rejected",
    }
