"""Single-owner web boundary. Do not trust proxy-supplied identity headers."""

from __future__ import annotations

import base64
import os
import re
import secrets
import time
from collections import deque
from pathlib import Path

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from verityprobe.config import DEFAULT_HOME

LOCAL_HOST = re.compile(r"(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?", re.I)


def server_password(directory: Path = DEFAULT_HOME) -> str:
    """Create a persistent credential only on first use, never print it to logs."""
    override = os.environ.get("VERITYPROBE_PASSWORD_FILE")
    if override:
        path = Path(override)
    else:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory / "web-password"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
                raise RuntimeError("Expected a private web-password file (0600)") from None
        else:
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(secrets.token_urlsafe(32) + "\n")
    password = path.read_text(encoding="ascii").rstrip("\r\n")
    if not re.fullmatch(r"[!-~]{20,256}", password):
        raise RuntimeError("Use a 20–256 character ASCII web password without spaces")
    return password


class AccessGuard:
    """Pure ASGI middleware keeps progress streams unbuffered."""

    def __init__(self, app: ASGIApp, *, password: str | None):
        self.app = app
        self.credential = (
            (b"Basic " + base64.b64encode(("admin:" + password).encode())) if password else None
        )
        self.attempts: deque[float] = deque()
        self.writes: deque[float] = deque()

    @staticmethod
    def _full(bucket: deque[float], limit: int) -> bool:
        now = time.monotonic()
        while bucket and bucket[0] <= now - 60:
            bucket.popleft()
        if len(bucket) >= limit:
            return True
        bucket.append(now)
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        method = scope["method"]
        health = scope["path"] == "/api/health" and method == "GET"

        async def reply(status: int, msg: str, extra: dict[str, str] | None = None) -> None:
            response = JSONResponse(
                {"detail": msg}, status, headers={"Cache-Control": "no-store", **(extra or {})}
            )
            await response(scope, receive, send)

        if len(headers.getlist("host")) != 1 or not LOCAL_HOST.fullmatch(host):
            await reply(400, "Use localhost or 127.0.0.1")
            return
        if self.credential and not health:
            supplied = headers.get("authorization", "").encode("latin-1")
            if not secrets.compare_digest(supplied, self.credential):
                if self._full(self.attempts, 30):
                    await reply(429, "Too many login attempts", {"Retry-After": "60"})
                else:
                    await reply(
                        401,
                        "Authentication required",
                        {"WWW-Authenticate": 'Basic realm="VerityProbe"'},
                    )
                return
        if method not in {"GET", "HEAD"}:
            origin = headers.get("origin")
            if headers.get("sec-fetch-site") in ("cross-site", "same-site") or (
                origin is not None and origin != f"{scope['scheme']}://{host}"
            ):
                await reply(403, "Cross-origin operation refused")
                return
            if self.credential:
                if (
                    method == "POST"
                    and headers.get("content-type", "").split(";")[0].strip().lower()
                    != "application/json"
                ):
                    await reply(415, "JSON required")
                    return
                if self._full(self.writes, 60):
                    await reply(429, "Too many operations", {"Retry-After": "60"})
                    return

        async def respond(message: Message) -> None:
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                h["Cache-Control"] = "no-store"
                h["Referrer-Policy"] = "no-referrer"
                h["X-Content-Type-Options"] = "nosniff"
                h["X-Frame-Options"] = "DENY"
                h["Content-Security-Policy"] = (
                    "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
                    "style-src 'self' 'unsafe-inline'; object-src 'none'; "
                    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
                )
            await send(message)

        await self.app(scope, receive, respond)
