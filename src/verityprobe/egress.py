"""Restrict server-side model traffic to approved HTTPS origins and public IPs."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from urllib.parse import urlsplit

import httpx

from verityprobe.config import PROVIDER_PRESETS

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_OFFICIAL = frozenset(urlsplit(p["base_url"]).hostname for p in PROVIDER_PRESETS.values())


def relay_hosts() -> frozenset[str]:
    hosts = frozenset(
        h.strip().lower()
        for h in os.environ.get("VERITYPROBE_RELAY_HOSTS", "").split(",")
        if h.strip()
    )
    for host in hosts:
        if (
            len(host) > 253
            or "." not in host
            or host.rsplit(".", 1)[1].isdigit()
            or not all(_LABEL.fullmatch(label) for label in host.split("."))
        ):
            raise ValueError("VERITYPROBE_RELAY_HOSTS expects comma-separated DNS names")
    return hosts


def approved_host(url: httpx.URL) -> str:
    host = url.raw_host.decode("ascii")
    if (
        url.scheme != "https"
        or url.port not in (443, None)
        or url.userinfo
        or url.fragment
        or host not in (_OFFICIAL | relay_hosts())
    ):
        raise ValueError("服务器仅允许已配置域名的 HTTPS 接口（443 端口）")
    return host


def check_base_url(value: str) -> None:
    try:
        url = httpx.URL(value)
        if any(x in value for x in ("?", "#", "\\", "@")) or any(c.isspace() for c in value):
            raise ValueError
        approved_host(url)
    except (ValueError, httpx.InvalidURL, UnicodeError):
        raise ValueError(
            "请使用已允许的 HTTPS 域名，密钥请单独填写。检查 VERITYPROBE_RELAY_HOSTS。"
        ) from None


async def resolve_public(host: str) -> str:
    addresses = await asyncio.wait_for(
        asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM), timeout=10
    )
    valid = []
    for _, _, _, _, sockaddr in addresses:
        address = ipaddress.ip_address(sockaddr[0])
        if (
            not address.is_global
            or address.is_multicast
            or address.is_reserved
            or isinstance(address, ipaddress.IPv6Address)
            and (
                address.ipv4_mapped or address.sixtofour or address.teredo or address.is_site_local
            )
        ):
            raise ValueError("Non-public DNS result")
        valid.append(address)
    if not valid:
        raise ValueError("Empty DNS result")
    return str(min(valid, key=lambda ip: ip.version))


class PublicTransport(httpx.AsyncBaseTransport):
    """Pin each host for the job. Keep TLS verification and pools separate by hostname."""

    def __init__(self) -> None:
        self._pools: dict[str, tuple[str, httpx.AsyncHTTPTransport]] = {}
        self._lock = asyncio.Lock()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            host = approved_host(request.url)
            async with self._lock:
                if host not in self._pools:
                    address = await resolve_public(host)
                    self._pools[host] = (address, httpx.AsyncHTTPTransport(trust_env=False))
                address, pool = self._pools[host]
        except (OSError, ValueError) as exc:
            raise httpx.ConnectError(
                "Server policy or DNS prevented connection", request=request
            ) from exc
        # Connect to the checked numeric address without a second DNS lookup.
        # Host and TLS SNI still name the original domain.
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=address),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": host},
        )
        pinned.headers["Host"] = host
        return await pool.handle_async_request(pinned)

    async def aclose(self) -> None:
        for _, pool in self._pools.values():
            await pool.aclose()
        self._pools.clear()
