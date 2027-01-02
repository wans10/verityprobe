"""Stateless, same-origin self-service checks. Does not import the operator console."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import os
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from credential import Tickets
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI, Request
from relay import PublicTransport, excluded_ips, supported
from samples import Samples
from starlette.responses import FileResponse, JSONResponse, StreamingResponse

from verityprobe import __version__
from verityprobe.cross_provider import V3
from verityprobe.engine import VerityProbeEngine
from verityprobe.library import decode_release
from verityprobe.models import EndpointConfig
from verityprobe.providers import RequestStopped, UnifiedLLMClient, initial_capabilities

ASSETS = Path(__file__).resolve().parent / "assets"
HOST = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}")
CAP = 204
BODY_LIMIT = 4096
MAX_REPLY = 256 * 1024
POLICY = {
    "Cache-Control": "no-store, private",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
    "Content-Security-Policy": "default-src 'none'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'; object-src 'none'",
}
LABELS = {
    "VERIFIED_GENUINE": "未见明显差异",
    "SUSPICIOUS_MODIFIED": "建议复测",
    "INCONCLUSIVE": "证据不足",
    "FAKE_SPOOFED": "疑似换模",
}
ROUTES = {
    "openai": "/v1/responses",
    "anthropic": "/v1/messages",
    "gemini": "/v1beta/models/{}:generateContent",
}
ORDER = [
    "gpt-6.3-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
    "claude-fable-5-2",
    "claude-opus-5-6",
    "claude-sonnet-5-6",
    "claude-haiku-5-5",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-hydrogen",
]
RELEASE = decode_release(V3.read_bytes())
if (
    __version__ != "0.6.4"
    or RELEASE.version != 3
    or set(ORDER) != {r.model_id for r in RELEASE.profiles}
):
    raise RuntimeError("Release mismatch")
MODELS = {r.model_id: r.provider for r in RELEASE.profiles}


PROTOCOLS = {
    "responses": ROUTES["openai"],
    "chat_completions": "/v1/chat/completions",
    "anthropic": ROUTES["anthropic"],
    "gemini": ROUTES["gemini"],
}
NATIVE = {m: ("responses" if p == "openai" else p) for m, p in MODELS.items()}
OUTCOMES = set(LABELS.values()) | {"跨协议 · " + v for v in LABELS.values() if v != "疑似换模"}


def reply(code, reason):
    return JSONResponse({"error": reason}, status_code=code, headers=POLICY)


class Bounded(PublicTransport):
    """One transport per submission. Fix its route and cap every HTTP attempt."""

    def __init__(self, url):
        super().__init__()
        self.expected = httpx.URL(url)
        if self.expected.path not in {
            path.format(m) for path in PROTOCOLS.values() for m in MODELS
        } or not supported(self.expected.raw_host.decode("ascii")):
            raise ValueError("unapproved relay route")
        self.count = 0
        self.status = 0

    async def handle_async_request(self, request):
        if self.count >= CAP or request.method != "POST" or request.url != self.expected:
            raise RequestStopped("request_limit")
        self.count += 1
        request.headers["Accept-Encoding"] = "identity"
        try:
            res = await super().handle_async_request(request)
        except (ValueError, OSError, httpx.TransportError) as exc:
            raise RequestStopped("failed") from exc
        try:
            self.status = res.status_code
            if (
                self.status != 200
                or res.headers.get("content-encoding", "identity").lower() != "identity"
            ):
                raise RequestStopped("failed")
            if res.is_stream_consumed:
                buf = res.content
            else:
                buf = bytearray()
                async for chunk in res.aiter_raw():
                    if len(buf) + len(chunk) > MAX_REPLY:
                        raise RequestStopped("failed")
                    buf.extend(chunk)
            if len(buf) > MAX_REPLY:
                raise RequestStopped("failed")
            # Do not accept response cookies or retain upstream headers.
            return httpx.Response(200, content=bytes(buf), request=request)
        finally:
            await res.aclose()


def summarize(report, requests):
    stats = report.probe_stats

    def safe(n):
        return n if type(n) is int and 0 <= n <= 100000000 else None

    label = LABELS.get(report.verdict, "证据不足")
    if report.reference_info.get("type") == "preflight_abort":
        return {"error": "preflight", "requests": requests}
    return {
        "verdict": label,
        **({"window_review": True} if (
            report.verdict == "SUSPICIOUS_MODIFIED"
            and report.reference_info.get("single_pass", {}).get("action") == "retest"
        ) else {}),
        "requests": requests,
        "answers": safe(stats.get("usable_answers")),
        "rejected": safe(stats.get("rejected_answers")),
        "errors": safe(stats.get("error_count")),
        "library": 3,
        "version": __version__,
    }


async def scan(host, model, key, on_progress, protocol="auto"):
    protocol = NATIVE[model] if protocol == "auto" else protocol
    native = protocol == NATIVE[model]
    provider = "openai_compat" if protocol in ("chat_completions", "responses") else protocol
    if native:
        provider = MODELS[model]
    base = "https://" + host
    route = PROTOCOLS[protocol].format(model)
    tx = Bounded(base + route)
    endpoint = EndpointConfig(
        provider=provider,
        model=model,
        base_url=base,
        api_key=key,
        api_mode=protocol if protocol in ("chat_completions", "responses") else "auto",
        timeout_s=40,
    )
    try:
        async with asyncio.timeout(900), UnifiedLLMClient(transport=tx) as client:
            engine = VerityProbeEngine(client=client, concurrency=1)
            client._get_caps(endpoint).min_request_interval_s = max(
                client._get_caps(endpoint).min_request_interval_s, 1.1
            )

            def progress(_):
                on_progress(tx.count)

            # A translated protocol cannot inherit the native signature's request settings.
            scope = contextlib.nullcontext(endpoint)
            if not native:
                caps = initial_capabilities(endpoint)
                caps.supports_temperature = False
                caps.min_tokens_single = caps.min_tokens_tok = 256
                caps.min_tokens_beh = caps.min_tokens_hard = 1024
                caps.fixed_long_limits = True
                caps.gemini_disable_thinking = False
                caps.single_attempt = True
                caps.pinned = True
                caps.min_request_interval_s = 1.1
                if MODELS[model] != "openai" or provider != "openai_compat":
                    caps.reasoning_effort = None
                scope = client.use_capabilities(endpoint, caps)
            with scope as selected:
                report = await engine.verify_against_registry(
                    selected,
                    claimed_model=model,
                    depth="standard",
                    direct_check=native,
                    candidate_profiles=[r.model_copy(deep=True) for r in RELEASE.profiles],
                    progress_cb=progress,
                )
            result = summarize(report, tx.count)
            result["protocol"] = protocol
            if not native and "verdict" in result:
                label = result["verdict"]
                if label == "疑似换模":
                    label = "建议复测"
                result["verdict"] = "跨协议 · " + label
            return result
    except RequestStopped:
        reason = {401: "key", 403: "key", 429: "rate", 404: "route"}.get(tx.status, "stopped")
        return {"error": reason, "requests": tx.count}
    except TimeoutError:
        return {"error": "timeout", "requests": tx.count}
    except Exception:  # noqa: BLE001 - never expose a provider exception to a visitor
        return {"error": "failed", "requests": tx.count}
    finally:
        endpoint.api_key = ""


class Gate:
    """Per-process limits. The deployment runs exactly one worker."""

    def __init__(self):
        self.active = set()
        self.recent = deque()

    def occupy(self, ip):
        who = hashlib.sha256(ip.packed).digest()
        t = time.monotonic()
        while self.recent and self.recent[0][0] <= t - 3600:
            self.recent.popleft()
        if (
            len(self.active) >= 4
            or who in self.active
            or len(self.recent) >= 48
            or sum(x == who for _, x in self.recent) >= 6
        ):
            return None
        self.active.add(who)
        self.recent.append((t, who))
        return who


class Live(StreamingResponse):
    async def __call__(self, scope, receive, send):
        # A disconnect must cancel the scan even when no response bytes have been sent recently.
        async def stop_on_disconnect():
            while True:
                if (await receive())["type"] == "http.disconnect":
                    return

        send_task = asyncio.create_task(self.stream_response(send))
        stop_task = asyncio.create_task(stop_on_disconnect())
        try:
            await asyncio.wait([send_task, stop_task], return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (send_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(send_task, stop_task, return_exceptions=True)
            await self.body_iterator.aclose()


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError()
    return dict(pairs)


def create_app():
    domain = os.environ.get("VP_SITE_DOMAIN", "")

    if (
        not HOST.fullmatch(domain)
        or not excluded_ips()
        or os.environ.get("VERITYPROBE_RELAY_HOSTS")
    ):
        raise RuntimeError("Set the visitor domain and exclude the public addresses of this site")
    store = Samples(os.environ["VP_SAMPLE_DIR"])

    @asynccontextmanager
    async def lifespan(_app):
        store.purge()
        cleanup = asyncio.create_task(store.maintain())
        try:
            yield
        finally:
            cleanup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cleanup

    if (
        os.getenv("VERITYPROBE_REVIEW_PANEL")
        or os.getenv("VERITYPROBE_SERVER") != "1"
        or os.getenv("VERITYPROBE_OFFLINE") != "1"
    ):
        raise RuntimeError("Require an isolated offline reference library")
    app = FastAPI(
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
        redirect_slashes=False,
        lifespan=lifespan,
    )
    gate = Gate()
    tickets = Tickets()

    @app.get("/ticket")
    async def issue(request: Request):
        if (
            request.url.query
            or request.headers.getlist("host") != [domain]
            or request.headers.getlist("x-forwarded-proto") != ["https"]
        ):
            return reply(403, "origin")
        try:
            return JSONResponse(tickets.offer(), headers=POLICY)
        except ValueError:
            return reply(429, "busy")

    @app.get("/health")
    async def health():
        return JSONResponse({"status": "ok", "version": __version__}, headers=POLICY)

    @app.get("/")
    async def index():
        return FileResponse(ASSETS / "index.html", headers=POLICY)

    @app.get("/favicon.svg")
    async def icon():
        return FileResponse(ASSETS / "favicon.svg", headers=POLICY)

    @app.get("/site.css")
    async def css():
        return FileResponse(ASSETS / "site.css", headers=POLICY)

    @app.get("/site.js")
    async def js():
        return FileResponse(ASSETS / "site.js", headers=POLICY)

    @app.get("/options")
    async def options():
        rows = [
            {"id": k, "provider": MODELS[k], "path": ROUTES[MODELS[k]].format(k)} for k in ORDER
        ]
        return JSONResponse(
            {
                "models": rows,
                "custom_https": True,
                "protocols": PROTOCOLS,
                "retention_days": 90,
                "max_batch": 6,
                "limit": CAP,
                "version": __version__,
            },
            headers=POLICY,
        )

    @app.post("/check")
    async def check(request: Request):
        h = request.headers
        if (
            h.getlist("host") != [domain]
            or h.getlist("origin") != ["https://" + domain]
            or h.getlist("x-forwarded-proto") != ["https"]
            or request.url.query
            or h.get("sec-fetch-site", "same-origin") != "same-origin"
        ):
            return reply(403, "origin")
        # The supplied reverse proxy overwrites both forwarded fields. Never expose this port.
        try:
            (client_ip,) = h.getlist("x-site-client")
            ip = ipaddress.ip_address(client_ip)
            if isinstance(ip, ipaddress.IPv6Address):
                ip = ipaddress.ip_network((ip, 64), strict=False).network_address
        except ValueError:
            return reply(403, "origin")
        if h.get("content-type", "").split(";")[0].strip().lower() != "application/json" or h.get(
            "content-encoding"
        ):
            return reply(415, "format")
        try:
            buf = bytearray()
            async with asyncio.timeout(8):
                async for chunk in request.stream():
                    if len(buf) + len(chunk) > BODY_LIMIT:
                        return reply(413, "format")
                    buf.extend(chunk)
            data = json.loads(buf, object_pairs_hook=unique)
            try:
                data = tickets.consume(data)
            except (
                InvalidTag,
                AttributeError,
                ValueError,
                TypeError,
                RecursionError,
                OverflowError,
            ):
                return reply(400, "input")
            if (
                type(data) is not dict
                or set(data) != {"host", "key", "model", "confirm", "contribute", "protocol"}
                or data["confirm"] is not True
                or type(data["contribute"]) is not bool
                or type(data["protocol"]) is not str
                or data["protocol"] not in ("auto", *PROTOCOLS)
                or type(data["host"]) is not str
                or not supported(data["host"])
                or type(data["model"]) is not str
                or data["model"] not in MODELS
                or type(data["key"]) is not str
                or not re.fullmatch(r"[!-~]{1,1024}", data["key"])
            ):
                return reply(400, "input")
        except (ValueError, TypeError, TimeoutError, RecursionError, OverflowError):
            return reply(400, "format")
        contribute = data["contribute"]
        host, model, key = data["host"], data["model"], data.pop("key")
        buf.clear()

        async def stream():
            who = gate.occupy(ip)
            if who is None:
                yield b'{"error":"busy"}\n'
                return

            def frame(v):
                return json.dumps(v, ensure_ascii=False).encode() + b"\n"

            count = 0

            def progress(n):
                nonlocal count
                count = n

            task = asyncio.create_task(scan(host, model, key, progress, data["protocol"]))
            try:
                yield frame({"progress": 0})
                while not task.done():
                    done, _ = await asyncio.wait([task], timeout=2)
                    if not done:
                        yield frame({"progress": count})
                result = task.result()
                if contribute and "verdict" in result:
                    result["contributed"] = False
                    if key.lower() not in host:
                        try:
                            result["contributed"] = store.append(
                                host, model, result, MODELS, OUTCOMES
                            )
                        except (OSError, ValueError):
                            result["contributed"] = False
                yield frame(result)
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                gate.active.discard(who)

        return Live(
            stream(),
            headers={**POLICY, "X-Accel-Buffering": "no"},
            media_type="application/x-ndjson",
        )

    return app
