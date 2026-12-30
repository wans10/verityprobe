"""Signed short-answer controls in real transports, off by default. No provider access."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.library import BUNDLED, LEGACY_BUNDLE, decode_release
from verityprobe.models import EndpointConfig, FingerprintProfile
from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.providers import (
    MOCK_PERSONAS,
    ReferenceSettingsError,
    UnifiedLLMClient,
    reference_controls,
)
from verityprobe.report import report_to_markdown
from verityprobe.web import app as web

PROMPTS = {p.prompt: p.probe_id for p in PROBE_BY_ID.values()}
SECRET = "vp-dummy-not-a-real-key"


def profiles():
    return list(decode_release(BUNDLED.read_bytes()).profiles)


def endpoint(ref, alias=False):
    return EndpointConfig(
        base_url="https://relay.example",
        api_key=SECRET,
        model="opaque" if alias else ref.model_id,
        provider="openai_compat" if ref.provider == "openai" else ref.provider,
    )


def response(req, provider):
    data = json.loads(req.content)
    if provider == "openai":
        prompt = data["input"]
    elif provider == "anthropic":
        prompt = data["messages"][0]["content"]
    else:
        prompt = data["contents"][0]["parts"][0]["text"]
    key = PROMPTS.get(prompt)
    text = "7" if not key else next(iter(MOCK_PERSONAS["sim-gpt-flagship"]["single_token"][key]))
    return httpx.Response(
        200,
        json={
            "output_text": text,
            "status": "completed",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": len(prompt), "output_tokens": 1},
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": len(prompt), "candidatesTokenCount": 1},
        },
    )


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("alias", [False, True])
async def test_all_signed_controls_on_wire(index, alias):
    ref = profiles()[index]
    target = endpoint(ref, alias)
    requests = []

    def receive(req):
        requests.append(req)
        return response(req, ref.provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        before = client.sampling_settings(target)
        with client.use_reference(target, ref) as ep:
            assert ep is not target
            assert client.sampling_settings(ep) == ref.sampling_settings
            assert (await client.preflight(ep))["ok"]
            for kind in ("tokenizer", "single_token"):
                await client.complete(ep, "test", probe_kind=kind)
            assert client.sampling_settings(ep) == ref.sampling_settings
        assert client.sampling_settings(target) == before
        assert not client._scoped_caps
    assert len(requests) == 3
    for req in requests:
        body = json.loads(req.content)
        assert req.url.host == "relay.example"
        if ref.provider == "openai":
            assert req.url.path.endswith("/responses") and body["model"] == target.model
            assert body["reasoning"] == {"effort": ref.sampling_settings["reasoning_effort"]}
            assert body["store"] is False and body["max_output_tokens"] == 256
            assert ("temperature" in body) == ref.sampling_settings["supports_temperature"]
        elif ref.provider == "gemini":
            assert req.url.path.endswith(f"/{target.model}:generateContent")
            assert body["generationConfig"] == {
                "maxOutputTokens": 256,
                "thinkingConfig": {"thinkingLevel": "low"},
            }
        else:
            assert req.url.path.endswith("/v1/messages") and body["model"] == target.model
            assert body["max_tokens"] == 256 and "temperature" not in body


@pytest.mark.parametrize("index", [0, 1, 2, 4])
async def test_no_renegotiation_or_route_fallback(index):
    ref = profiles()[index]
    calls = []

    def reject(req):
        calls.append(1)
        return httpx.Response(400, text="temperature reasoning thinking unsupported " + SECRET)

    async with UnifiedLLMClient(transport=httpx.MockTransport(reject)) as client:
        report = await VerityProbeEngine(client=client).verify_against_registry(
            endpoint(ref), candidate_profiles=profiles(), match_settings=True
        )
        assert not client._scoped_caps
    assert len(calls) == 1 and report.verdict == "INCONCLUSIVE"
    assert report.similarity_status == "preflight_failed" and SECRET not in report.model_dump_json()


@pytest.mark.parametrize("index", [0, 1, 2, 4])
@pytest.mark.parametrize("kind", ["tokenizer", "single_token"])
async def test_truncation_cannot_change_short_budget(index, kind):
    ref = profiles()[index]
    calls = []

    def truncate(req):
        calls.append(1)
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "stop_reason": "max_tokens",
                "candidates": [{"finishReason": "MAX_TOKENS"}],
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(truncate)) as client:
        with client.use_reference(endpoint(ref), ref) as ep:
            res = await client.complete(ep, "test", probe_kind=kind)
            assert (
                res.truncated
                and res.raw_error
                and client.sampling_settings(ep) == ref.sampling_settings
            )
    assert len(calls) == 1


@pytest.mark.parametrize("index", [0, 2, 3, 4])
async def test_standard_collection_never_calls_an_official_host(index):
    refs = profiles()
    ref = refs[index]
    seen = []

    def receive(req):
        seen.append(req.url.host)
        return response(req, ref.provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        rep = await VerityProbeEngine(client=client).verify_against_registry(
            endpoint(ref, True),
            claimed_model=ref.model_id,
            candidate_profiles=refs,
            match_settings=True,
        )
    assert rep.reference_info["matched_settings"]
    assert rep.probe_stats["sampling_settings"] == ref.sampling_settings
    assert rep.probe_stats["total_calls"] == 203
    assert seen == ["relay.example"] * 204
    assert "已按签名基准设置请求参数" in report_to_markdown(rep)
    assert SECRET not in rep.model_dump_json()


async def test_same_alias_concurrent_bindings_are_isolated():
    a, b = decode_release(LEGACY_BUNDLE.read_bytes()).profiles[:2]
    assert a.sampling_settings != b.sampling_settings
    ep = endpoint(a, True)
    client = UnifiedLLMClient()

    async def task(ref):
        with client.use_reference(ep, ref) as bound:
            await asyncio.sleep(0)
            return client.sampling_settings(bound)

    assert await asyncio.gather(task(a), task(b)) == [a.sampling_settings, b.sampling_settings]
    with pytest.raises(asyncio.CancelledError), client.use_reference(ep, a):
        raise asyncio.CancelledError()
    assert not client._scoped_caps
    assert client.sampling_settings(ep)["min_tokens_single"] == 16


@pytest.mark.parametrize(
    "kind",
    [
        "unsigned",
        "missing",
        "bad_limit",
        "wrong_protocol",
        "chat",
        "path",
        "wrong_depth",
        "force_reasoning",
    ],
)
def test_unknown_or_unsupported_authority_is_rejected(kind):
    p = profiles()[0]
    ep = endpoint(p)
    if kind == "unsigned":
        p = FingerprintProfile.model_validate(p.model_dump())
    if kind == "missing":
        p = None
    if kind == "bad_limit":
        p.sampling_settings["min_tokens_single"] = 100000
    if kind == "wrong_protocol":
        ep.provider = "anthropic"
    if kind == "chat":
        ep.api_mode = "chat_completions"
    if kind == "path":
        ep.base_url += "/v1/chat/completions"
    if kind == "wrong_depth":
        p.depth = "deep"
    if kind == "force_reasoning":
        p.sampling_settings["reasoning_effort"] = "xhigh"
    with pytest.raises(ReferenceSettingsError):
        reference_controls(ep, p)


def request(model):
    return {
        "target_api_key": SECRET,
        "target_base_url": "https://relay.example",
        "target_model": model,
        "mode": "registry",
        "match_settings": True,
    }


def test_batch_validates_every_reference_and_freezes_one_snapshot(monkeypatch):
    refs = profiles()
    reads = []

    def snapshot():
        reads.append(1)
        return refs

    monkeypatch.setattr(web, "_signed_profiles", snapshot)
    good = [request(p.model_id) for p in refs[:2]]
    jobs = []

    def queue(req, slots):
        jobs.append(req)
        return "example"

    monkeypatch.setattr(web, "_enqueue_verification", queue)
    with TestClient(web.app) as tc:
        for bad in (
            {"mode": "live_ab"},
            {"target_model": "unknown"},
            {"target_api_mode": "chat_completions"},
            {"depth": "deep"},
            {"match_settings": "false"},
            {"match_settings": False},
        ):
            r = tc.post(
                "/api/jobs/verify-batch",
                json={"layout": "models", "items": [good[0], {**good[1], **bad}]},
            )
            assert r.status_code in (400, 422) and not jobs and SECRET not in r.text
        reads.clear()
        assert tc.post(
            "/api/jobs/verify-batch", json={"layout": "models", "items": good}
        ).is_success
        assert len(jobs) == 2 and len(reads) == 1
        assert all(j._signed_snapshot is refs for j in jobs)
        assert "_signed_snapshot" not in jobs[0].model_dump()


def test_cli_rejects_incompatible_options_before_billing():
    runner = CliRunner()
    for flags in (
        ["--depth", "quick"],
        ["--official-provider", "openai"],
        ["--api-mode", "chat_completions"],
    ):
        result = runner.invoke(
            cli.app,
            [
                "verify",
                "--base-url",
                "https://relay.example",
                "--model",
                "gpt-6-luna",
                "--api-key",
                SECRET,
                "--match-settings",
                *flags,
            ],
        )
        assert result.exit_code == 2 and SECRET not in result.output


@pytest.mark.parametrize("index", range(12))
async def test_v3_ordinary_alias_matches_canonical_preflight(index):
    from test_release_three import expanded

    refs = expanded()
    ref = refs[index]
    seen = []

    def receive(req):
        assert req.url.host == "relay.example"
        payload = json.loads(req.content)
        if ref.provider == "gemini":
            name = req.url.path.split("/models/")[-1].split(":")[0]
            route = req.url.path.replace(f"/models/{name}:", "/models/*:")
        else:
            name = payload.pop("model")
            route = req.url.path
        seen.append((name, route, payload))
        return httpx.Response(401, text="Cannot use this endpoint")

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        engine = VerityProbeEngine(client=client)
        for hidden in (False, True):
            ep = endpoint(ref, alias=hidden)
            before = client.sampling_settings(ep)
            r = await engine.verify_against_registry(
                ep, candidate_profiles=refs, claimed_model=ref.model_id
            )
            assert r.verdict == "INCONCLUSIVE" and r.similarity_status == "preflight_failed"
            assert client.sampling_settings(ep) == before and not client._scoped_caps
    assert [x[0] for x in seen] == [ref.model_id, "opaque"]
    assert seen[0][1:] == seen[1][1:]
    if ref.provider == "gemini":
        assert seen[1][2]["generationConfig"] == {
            "thinkingConfig": {"thinkingLevel": "low"},
            "maxOutputTokens": 256,
        }
    if ref.provider == "openai":
        assert seen[1][1].endswith("/responses")


@pytest.mark.parametrize(
    "path,mode", [("/v1", "chat_completions"), ("/v1/chat/completions", "auto")]
)
async def test_v3_ordinary_alias_keeps_explicit_chat_and_concurrent_defaults(path, mode):
    from test_release_three import expanded

    rows = []
    refs = expanded()
    ep = EndpointConfig(
        model="opaque",
        api_mode=mode,
        provider="openai_compat",
        base_url="https://relay.example" + path,
    )

    async def receive(req):
        await asyncio.sleep(0)
        body = json.loads(req.content)
        assert req.url.path == "/v1/chat/completions" and body["model"] == "opaque"
        rows.append(
            (body["reasoning_effort"], body["max_completion_tokens"], "temperature" in body)
        )
        return httpx.Response(401, text="not available")

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        engine = VerityProbeEngine(client=client)
        initial = client.sampling_settings(ep)
        await asyncio.gather(
            *[
                engine.verify_against_registry(ep, claimed_model=name, candidate_profiles=refs)
                for name in ("gpt-6-luna", "gpt-6.3-astra")
            ]
        )
        assert not client._scoped_caps and client.sampling_settings(ep) == initial
    assert sorted(rows) == [("low", 256, False), ("none", 16, True)]


@pytest.mark.parametrize("alias", [True, False])
async def test_rejected_gemini_thinking_does_not_double_adequate_token_limit(alias):
    from test_release_three import expanded

    refs = expanded()
    ref = next(x for x in refs if x.model_id == "gemini-4-hydrogen")
    ep = endpoint(ref, alias=alias)
    requests = []

    def handler(req):
        assert req.url.path.endswith(f"/{ep.model}:generateContent")
        cfg = json.loads(req.content)["generationConfig"]
        requests.append(cfg)
        if "thinkingConfig" in cfg:
            return httpx.Response(400, text="unsupported thinkingConfig")
        return httpx.Response(401, text="stop")

    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        r = await VerityProbeEngine(client=client).verify_against_registry(
            ep, claimed_model=ref.model_id, candidate_profiles=refs
        )
        assert not client._scoped_caps and r.similarity_status == "preflight_failed"
    assert requests == [
        {"thinkingConfig": {"thinkingLevel": "low"}, "maxOutputTokens": 256},
        {"maxOutputTokens": 256},
    ]
