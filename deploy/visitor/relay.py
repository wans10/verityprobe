"""Portal-only relay policy. Single public HTTPS origin per transport."""

import asyncio
import ipaddress
import os
import re
import socket

import httpx

DOMAIN = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
BLOCKED = (
    "llmhub.com.cn",
    "omninodetech.com",
    "openai.com",
    "anthropic.com",
    "googleapis.com",
    "google.com",
    "localhost",
    "local",
    "internal",
    "invalid",
    "arpa",
    "test",
    "example",
    "onion",
    "home",
    "lan",
    "localdomain",
    "corp",
)
# Also reject special-purpose ranges classified differently across Python releases.
EXCLUDED = tuple(
    ipaddress.ip_network(s)
    for s in (
        "0.0.0.0/8",
        "100.64.0.0/10",
        "192.0.0.0/24",
        "192.88.99.0/24",
        "198.18.0.0/15",
        "224.0.0.0/3",
        "2001::/23",
        "2001:db8::/32",
        "2002::/16",
        "3fff::/20",
    )
)
UNICAST = ipaddress.ip_network("2000::/3")


def supported(host):
    if type(host) is not str or DOMAIN.fullmatch(host) is None:
        return False
    if any(label.startswith("xn--") for label in host.split(".")):
        return False
    return all(
        host != x and not host.endswith("." + x)
        for x in (*BLOCKED, os.environ.get("VP_SITE_DOMAIN", ""))
    )


def excluded_ips():
    return frozenset(
        ipaddress.ip_address(x.strip())
        for x in os.environ.get("VP_SITE_IPS", "").split(",")
        if x.strip()
    )


async def resolve(host):
    if not supported(host):
        raise ValueError("unsupported origin")
    rows = await asyncio.wait_for(
        asyncio.get_running_loop().getaddrinfo(
            host + ".", 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        ),
        timeout=8,
    )
    blocked = excluded_ips()
    addresses = []
    for family, _, _, _, addr in rows:
        ip = ipaddress.ip_address(addr[0])
        if (
            family not in (socket.AF_INET, socket.AF_INET6)
            or addr[1] != 443
            or not ip.is_global
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_unspecified
            or ip in blocked
            or any(ip in net for net in EXCLUDED)
            or (
                ip.version == 6
                and (
                    ip not in UNICAST
                    or ip.ipv4_mapped
                    or ip.sixtofour
                    or ip.teredo
                    or ip.is_site_local
                )
            )
        ):
            raise ValueError("unsafe DNS result")
        addresses.append(ip)
    if not addresses:
        raise ValueError("empty DNS result")
    return str(min(addresses, key=lambda x: x.version))


class PublicTransport(httpx.AsyncBaseTransport):
    """One TLS pool pinned at first use. No outbound proxy, redirects or extra retries."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.host = None
        self.pool = None

    async def handle_async_request(self, request):
        host = request.url.raw_host.decode("ascii")
        if (
            not supported(host)
            or request.url.scheme != "https"
            or request.url.port not in (443, None)
            or request.url.userinfo
            or request.url.query
            or request.url.fragment
            or request.method != "POST"
        ):
            raise ValueError("blocked origin")
        async with self.lock:
            if self.pool is None:
                self.address = await resolve(host)
                self.host = host
                self.pool = httpx.AsyncHTTPTransport(verify=True, trust_env=False, retries=0)
            if self.host != host:
                raise ValueError("origin changed")
        pinned = httpx.Request(
            "POST",
            request.url.copy_with(host=self.address),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": host},
        )
        pinned.headers["Host"] = host
        return await self.pool.handle_async_request(pinned)

    async def aclose(self):
        if self.pool is not None:
            await self.pool.aclose()
