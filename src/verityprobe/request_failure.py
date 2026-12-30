"""Classify request failures without storing messages, URLs, headers or response bodies."""

from __future__ import annotations

import httpx

FAILURES = {
    "connect_timeout": ("连接超时", "Connection timed out"),
    "read_timeout": ("读取响应超时", "Read timed out"),
    "write_timeout": ("发送请求超时", "Write timed out"),
    "pool_timeout": ("等待可用连接超时", "Connection pool timed out"),
    "timeout": ("请求超时，阶段未知", "Timeout at an unknown stage"),
    "connect_error": ("连接失败", "Connection failed"),
    "read_error": ("读取响应失败", "Read failed"),
    "write_error": ("发送请求失败", "Write failed"),
    "close_error": ("关闭连接失败", "Closing the connection failed"),
    "remote_protocol": ("远端协议错误", "Remote protocol error"),
    "local_protocol": ("本地协议错误", "Local protocol error"),
    "proxy": ("代理连接失败", "Proxy connection failed"),
    "decoding": ("响应解码失败", "Response decoding failed"),
    "oversize": ("响应超过大小限制", "Response too large"),
    "http": ("服务返回异常状态", "Unexpected HTTP status"),
    "transport": ("其他传输错误", "Other transport failure"),
    "request": ("请求失败，原因未确定", "Unspecified request failure"),
}


class ResponseTooLarge(httpx.HTTPError):
    """Stop before buffering an oversized response."""


_ERRORS = (
    (httpx.ConnectTimeout, "connect_timeout"),
    (httpx.ReadTimeout, "read_timeout"),
    (httpx.WriteTimeout, "write_timeout"),
    (httpx.PoolTimeout, "pool_timeout"),
    ((httpx.TimeoutException, TimeoutError), "timeout"),
    (httpx.ConnectError, "connect_error"),
    (httpx.ReadError, "read_error"),
    (httpx.WriteError, "write_error"),
    (httpx.CloseError, "close_error"),
    (httpx.RemoteProtocolError, "remote_protocol"),
    (httpx.LocalProtocolError, "local_protocol"),
    (httpx.ProxyError, "proxy"),
    (httpx.DecodingError, "decoding"),
    (ResponseTooLarge, "oversize"),
    (httpx.TransportError, "transport"),
)


def classify_failure(exc: Exception) -> tuple[str, int | None]:
    """Only copy an allowlisted category and a valid HTTP status when available."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return "http", code if type(code) is int and 100 <= code <= 599 else None
    for error, category in _ERRORS:
        if isinstance(exc, error):
            return category, None
    return "request", None


def describe_failure(category: str, status: int | None, *, english: bool = False) -> str:
    label = FAILURES.get(category, FAILURES["request"])[int(english)]
    if category == "http" and type(status) is int and 100 <= status <= 599:
        return f"{label} (HTTP {status})"
    return label
