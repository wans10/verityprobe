"""Tests for provider auto-negotiation, /v1/responses fallback, starvation recovery, and fail-fast preflight."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry


async def test_openai_reasoning_model_negotiates_and_caches():
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        calls.append({"url": str(request.url), "body": body})
        # Reject temperature on this simulated reasoning endpoint
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature is not supported with this model"}})
        # Verify default smart init already sent max_completion_tokens & reasoning_effort="none"
        assert "max_completion_tokens" in body
        assert "max_tokens" not in body
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test-1",
                "model": "gpt-6-luna",
                "choices": [{"message": {"content": "7"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(base_url="https://api.openai.com/v1", api_key="sk-test", model="gpt-6-luna", provider="openai", api_mode="chat_completions")

    async with UnifiedLLMClient(transport=transport) as client:
        pf = await client.preflight(ep)
        assert pf["ok"] is True
        assert pf["sample_text"] == "7"
        assert pf["token_param"] == "max_completion_tokens"
        assert pf["supports_temperature"] is False
        # First call rejected temperature, retry succeeded
        assert len(calls) == 2

        # Second call should use cached capabilities and succeed on attempt #1!
        resp = await client.complete(ep, "Pick a number", max_tokens=16, temperature=1.0)
        assert resp.text == "7"
        assert len(calls) == 3
        assert "temperature" not in calls[-1]["body"]


async def test_openai_responses_api_fallback():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                404,
                json={"error": {"message": "This model is only supported in v1/responses endpoint"}},
            )
        assert request.url.path.endswith("/responses")
        body = json.loads(request.content.decode())
        assert body["max_output_tokens"] >= 16
        return httpx.Response(
            200,
            json={
                "id": "resp_001",
                "model": "gpt-6-luna",
                "output_text": "42",
                "usage": {"input_tokens": 15, "output_tokens": 2},
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(base_url="https://relay.invalid/v1", api_key="sk-test", model="alias", provider="openai_compat")

    async with UnifiedLLMClient(transport=transport) as client:
        pf = await client.preflight(ep)
        assert pf["ok"] is True
        assert pf["api_mode"] == "responses"
        assert pf["prompt_tokens"] == 15
        assert seen_urls == [
            "https://relay.invalid/v1/chat/completions",
            "https://relay.invalid/v1/responses",
        ]

        # Subsequent call goes directly to /responses
        resp = await client.complete(ep, "Reply 42", max_tokens=16)
        assert resp.text == "42"
        assert seen_urls[-1].endswith("/responses")


async def test_reasoning_token_starvation_recovers_by_bumping_tokens():
    limits_seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        lim = body.get("max_completion_tokens", body.get("max_tokens", 0))
        limits_seen.append(lim)
        if lim < 100:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-starved",
                    "model": "o3-mini",
                    "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": lim},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ok",
                "model": "o3-mini",
                "choices": [{"message": {"content": "7"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 80},
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(base_url="https://api.openai.com/v1", api_key="sk-test", model="o3-mini", provider="openai", api_mode="chat_completions")

    async with UnifiedLLMClient(transport=transport) as client:
        pf = await client.preflight(ep)
        assert pf["ok"] is True
        assert pf["sample_text"] == "7"
        assert any(lim >= 256 for lim in limits_seen)


async def test_fail_fast_preflight_in_live_ab(tmp_path: Path):
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-6-luna"}]})
        if "relay.invalid" in str(request.url):
            return httpx.Response(401, json={"error": {"message": "Invalid relay API key"}})
        return httpx.Response(
            200,
            json={
                "id": "resp_off",
                "model": "gpt-6-luna",
                "output_text": "7",
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    reg = FingerprintRegistry(official_dir=tmp_path / "off", user_dir=tmp_path / "usr")
    async with UnifiedLLMClient(transport=transport) as client:
        engine = VerityProbeEngine(registry=reg, client=client)
        target_ep = EndpointConfig(
            base_url="https://relay.invalid/v1", api_key="sk-bad", model="gpt-6-luna", provider="openai_compat"
        )
        off_ep = EndpointConfig(
            base_url="https://api.openai.com/v1", api_key="sk-good", model="gpt-6-luna", provider="openai"
        )
        report = await engine.verify_live_ab(target_ep, off_ep, depth="standard")

    assert report.verdict == "INCONCLUSIVE"
    assert request_count <= 5  # Aborted immediately, did NOT send 398 requests!
    diag = report.probe_stats["diagnostics"]
    assert diag["target"]["ok"] is False
    assert "Invalid relay API key" in diag["target"]["error"]
    assert diag["official"]["ok"] is True
    assert any("中转站预检失败" in f for f in report.red_flags)


async def test_gemini_thinking_config_fallback():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if "thinkingConfig" in body.get("generationConfig", {}):
            return httpx.Response(400, json={"error": {"message": "thinkingConfig is not supported for this model"}})
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "7"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 1},
                "modelVersion": "gemini-2.5-pro",
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(
        base_url="https://generativelanguage.googleapis.com",
        api_key="AIza-test",
        model="gemini-2.5-pro",
        provider="gemini",
    )
    async with UnifiedLLMClient(transport=transport) as client:
        pf = await client.preflight(ep)
        assert pf["ok"] is True
        assert pf["sample_text"] == "7"
        assert len(seen_payloads) == 2
        assert "thinkingConfig" in seen_payloads[0]["generationConfig"]
        assert "thinkingConfig" not in seen_payloads[1]["generationConfig"]


async def test_rate_limit_429_adapts_pacing_and_recovers():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return httpx.Response(
                429,
                json={"error": {"message": "您已达到请求数限制：1分钟内最多请求60次", "type": "llm_hub_error"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-paced",
                "model": "gpt-6-luna",
                "choices": [{"message": {"content": "7"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(
        base_url="https://api.example-relay.com/v1",
        api_key="sk-test",
        model="gpt-6-luna",
        provider="openai_compat",
        api_mode="chat_completions",
    )
    async with UnifiedLLMClient(transport=transport) as client:
        pf = await client.preflight(ep)
        assert pf["ok"] is True
        assert pf["sample_text"] == "7"
        assert attempts == 3
        caps = client._get_caps(ep)
        assert caps.rate_limit_hits == 2
        assert caps.min_request_interval_s >= 1.0


async def test_concurrent_400_temperature_rejection_all_recover():
    import asyncio

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if "temperature" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Parameter 'temperature'=0.3 is not supported for kimi-k3 model."}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-kimi",
                "model": "kimi-k3",
                "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 1},
            },
        )

    transport = httpx.MockTransport(handler)
    ep = EndpointConfig(
        base_url="https://api.relay-kimi.test/v1",
        api_key="sk-test",
        model="gpt-6-luna",
        provider="openai_compat",
        api_mode="chat_completions",
    )
    async with UnifiedLLMClient(transport=transport) as client:
        # Force chat_completions + temperature enabled to simulate the exact concurrent burst
        caps = client._get_caps(ep)
        caps.supports_temperature = True
        responses = await asyncio.gather(
            *[client.complete(ep, f"prompt-{i}", max_tokens=64, temperature=0.3, probe_kind="behavioral") for i in range(6)]
        )
        assert all(r.raw_error is None for r in responses)
        assert all(r.text == "OK" for r in responses)


def test_openai_endpoint_url_normalizes_full_resource_paths():
    from verityprobe.providers import _openai_endpoint_url

    assert (
        _openai_endpoint_url("https://api.openai.com/v1/chat/completions", "chat/completions")
        == "https://api.openai.com/v1/chat/completions"
    )
    assert (
        _openai_endpoint_url("https://api.openai.com/v1/chat/completions", "responses")
        == "https://api.openai.com/v1/responses"
    )
    assert (
        _openai_endpoint_url("https://api.openai.com/v1/responses", "chat/completions")
        == "https://api.openai.com/v1/chat/completions"
    )
    assert (
        _openai_endpoint_url("https://api.openai.com/v1/chat/completions", "models")
        == "https://api.openai.com/v1/models"
    )
    assert (
        _openai_endpoint_url("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", "chat/completions")
        == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    assert (
        _openai_endpoint_url("https://api.openai.com", "chat/completions")
        == "https://api.openai.com/v1/chat/completions"
    )


def test_openai_gateway_mount_paths_are_not_reversioned():
    from verityprobe.providers import _openai_endpoint_url

    for mount in ("/edge/v3", "/v4", "/compatible-mode/v1", "/compatible-mode/custom", "/compatible-mode/custom/v1"):
        base = "https://example.invalid:8443" + mount
        assert _openai_endpoint_url(base + "/chat/completions", "responses") == base + "/responses"
