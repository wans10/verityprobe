"""Provider and optional panel diagnostics with synthetic, non-network responses."""

import json

import httpx
import pytest
from test_pair_id import fixtures
from test_reasoning import response

from verityprobe import reasoning
from verityprobe.models import EndpointConfig
from verityprobe.providers import UnifiedLLMClient
from verityprobe.request_failure import ResponseTooLarge, classify_failure, describe_failure


@pytest.mark.parametrize(
    ("error", "category"),
    [
        (httpx.ReadTimeout, "read_timeout"),
        (httpx.ConnectTimeout, "connect_timeout"),
        (httpx.WriteTimeout, "write_timeout"),
        (httpx.PoolTimeout, "pool_timeout"),
        (httpx.ReadError, "read_error"),
        (httpx.WriteError, "write_error"),
        (httpx.CloseError, "close_error"),
        (httpx.ConnectError, "connect_error"),
        (httpx.ProxyError, "proxy"),
        (httpx.LocalProtocolError, "local_protocol"),
        (httpx.RemoteProtocolError, "remote_protocol"),
        (httpx.DecodingError, "decoding"),
        (httpx.TransportError, "transport"),
        (httpx.TimeoutException, "timeout"),
        (TimeoutError, "timeout"),
        (ResponseTooLarge, "oversize"),
        (OSError, "request"),
        (ValueError, "request"),
    ],
)
def test_classification_never_relies_on_exception_text(error, category):
    detail = classify_failure(error("private-message https://example.invalid ReadTimeout"))
    assert detail == (category, None)
    assert all("private" not in describe_failure(*detail, english=en) for en in (True, False))


@pytest.mark.parametrize(
    ("provider", "api_mode"),
    [
        ("openai", "responses"),
        ("openai_compat", "chat_completions"),
        ("anthropic", "auto"),
        ("gemini", "auto"),
    ],
)
@pytest.mark.parametrize(
    ("error", "expected"), [(httpx.ReadTimeout, "读取响应超时"), (httpx.ConnectError, "连接失败")]
)
async def test_provider_diagnostics(provider, api_mode, error, expected):
    calls = []

    def respond(req):
        calls.append(req)
        raise error("private-message " + str(req.url))

    ep = EndpointConfig(
        provider=provider,
        api_mode=api_mode,
        base_url="https://example.invalid",
        api_key="test-only",
        model="other",
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(respond)) as client:
        item = await client.complete(ep, "Example", max_tokens=16)
    assert len(calls) == 1 and item.raw_error == expected
    assert not item.text and "private-message" not in str(item)


@pytest.mark.parametrize(
    ("defect", "category", "code"),
    [
        ("timeout", "read_timeout", None),
        ("rate", "http", 429),
        ("redirect", "http", 302),
        ("internal", "http", 503),
        ("large", "oversize", None),
    ],
)
async def test_partial_costs_and_failure_position(defect, category, code):
    seen = []
    refs, _, ep = fixtures()

    def respond(req):
        i = len(seen)
        seen.append(req)
        if i < 6:
            return httpx.Response(200, json=response(i))
        if defect == "timeout":
            raise httpx.ReadTimeout("private-message")
        if defect == "large":
            return httpx.Response(200, content=b"A" * 2000001)
        return httpx.Response(
            code, headers={"Location": "https://other.invalid"}, text="private-message"
        )

    ranges = {
        k: reasoning.Range(80 + i, (600, 700), (80, 90)) for i, k in enumerate(reasoning.NAMES)
    }
    async with UnifiedLLMClient(transport=httpx.MockTransport(respond)) as client:
        with client.use_reference(ep, refs[0], pair=True) as pinned:
            info = await reasoning.check(
                client, pinned, reasoning.MODELS[0], ranges, lambda _: None
            )
    assert info["status"] == "limited" and info["reason"] == "request"
    assert len(seen) == info["requests"] == 7 and info["metered"] == 6
    assert info["output_tokens"] == sum(604 + i for i in range(6))
    assert info["failure"] == {
        "task": "grid",
        "question": 2,
        "attempt": 7,
        "http_status": code,
        "category": category,
    }
    assert info["reasoning_tokens"] is None and "review" not in info
    cn = reasoning.describe(info)
    en = reasoning.describe(info, english=True)
    assert "网格路径第 2 题" in cn and "1 次请求用量未知" in cn and "可能计费" in cn
    assert "Grid paths question 2" in en and "Charges may apply" in en
    if code:
        assert f"HTTP {code}" in cn and f"HTTP {code}" in en
    assert all(
        token not in json.dumps(info) + cn + en
        for token in ["private-message", "example.invalid", "other.invalid", ep.api_key]
    )


async def test_failure_survives_export_and_history_without_overriding_candidate(
    tmp_path, monkeypatch
):
    from test_pair_id import offline

    from verityprobe.history import HistoryStore
    from verityprobe.report import report_to_json, report_to_markdown

    refs, q, ep = fixtures()
    engine = offline(monkeypatch, q)
    original = await engine.identify(ep, signed_pair=True, candidate_profiles=refs)
    bounds = {
        k: reasoning.Range(80 + i, (600, 700), (80, 90)) for i, k in enumerate(reasoning.NAMES)
    }
    monkeypatch.setattr(reasoning, "require_ranges", lambda _: bounds)
    replies = []

    async def fail(endpoint, prompt):
        i = len(replies)
        replies.append(i)
        if i == 10:
            raise httpx.ReadError("private-message " + ep.api_key)
        return json.dumps(response(i)).encode()

    monkeypatch.setattr(engine.client, "reasoning_probe", fail)
    report = await engine.identify(
        ep, signed_pair=True, candidate_profiles=refs, reasoning_check=True
    )
    assert len(replies) == 11 and report.probe_stats["total_calls"] == 214
    assert report.identification == original.identification and report.verdict == original.verdict
    assert report.reference_info["signed_pair"] == original.reference_info["signed_pair"]
    assert "pair_review" not in report.reference_info
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    data = report_to_json(saved)
    info = json.loads(data)["reference_info"]["reasoning_check"]
    assert info["failure"]["category"] == "read_error"
    assert info["reason"] == "request" and info["metered"] == 10 and info["status"] == "limited"
    md = report_to_markdown(saved)
    assert "网格路径第 3 题" in md and "Read failed" in md and "可能计费" in md
    assert all(k not in data + md for k in ("private-message", ep.api_key, "private-response"))
