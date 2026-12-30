"""Exercise explicit OpenAI endpoint selection without any remote requests."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.enrollment_batch import EnrollmentBatch
from verityprobe.enrollment_plan import EnrollmentPlan
from verityprobe.models import EndpointConfig, FingerprintProfile
from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.providers import MOCK_PERSONAS, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry


def output(text="7"):
    return {
        "id": "resp_example",
        "status": "completed",
        "model": "test",
        "output": [
            {"type": "reasoning", "content": [{"type": "text", "text": "hidden"}]},
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": text},
                ],
            },
        ],
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }


@pytest.mark.parametrize(
    "url,mode",
    [
        ("https://test.invalid", "responses"),
        ("https://test.invalid/v1/", "responses"),
        ("https://test.invalid/v1/responses", "auto"),
        ("https://test.invalid/v1/responses/", "auto"),
        ("https://test.invalid/v1/responses?variant=beta", "auto"),
        ("https://test.invalid/v1/chat/completions", "responses"),
    ],
)
@pytest.mark.parametrize("provider", ["openai", "openai_compat"])
async def test_direct_preflight_and_probes_never_try_chat(url, mode, provider):
    paths = []

    def serve(request):
        paths.append(request.url.path)
        assert request.url.query == (b"variant=beta" if "?" in url else b"")
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test"}]})
        body = json.loads(request.content)
        assert body["input"] and body["max_output_tokens"] >= 16
        assert body["store"] is False
        assert not {
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "reasoning_effort",
        }.intersection(body)
        return httpx.Response(200, json=output())

    ep = EndpointConfig(base_url=url, model="test", provider=provider, api_mode=mode)
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        pf = await client.preflight(ep)
        assert (
            pf["ok"] and pf["api_mode"] == "responses" and pf["token_param"] == "max_output_tokens"
        )
        assert await client.list_models(ep) == {"test"}
        for kind in ["single_token", "tokenizer", "behavioral", "hard"]:
            response = await client.complete(ep, "hello", probe_kind=kind)
            assert response.text == "7"
            assert (response.prompt_tokens, response.completion_tokens) == (12, 3)
    assert paths == ["/v1/responses", "/v1/models"] + ["/v1/responses"] * 4


async def test_mode_isolation_and_strict_routes():
    paths = []

    def serve(request):
        paths.append(request.url.path)
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json=output())
        return httpx.Response(404, json={"detail": "Not Found"})

    ep = EndpointConfig(base_url="https://relay.invalid/v1", model="test")
    strict = ep.model_copy(update={"api_mode": "chat_completions"})
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert (await client.preflight(ep))["ok"]
        assert (await client.preflight(ep))["ok"]
        assert not (await client.preflight(strict))["ok"]
        assert client.sampling_settings(strict)["api_mode"] == "chat_completions"
    assert paths == [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/responses",
        "/v1/chat/completions",
    ]


@pytest.mark.parametrize(
    "mode,status,message",
    [
        ("auto", 404, "model_not_found"),
        ("auto", 403, "access denied"),
        ("responses", 404, "not found"),
        ("chat_completions", 400, "use v1/responses"),
    ],
)
async def test_no_wrong_model_or_auth_fallback(mode, status, message):
    seen = []

    def serve(request):
        seen.append(request.url.path)
        return httpx.Response(status, json={"error": {"message": message}})

    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert not (
            await client.preflight(
                EndpointConfig(base_url="https://relay.invalid", model="m", api_mode=mode)
            )
        )["ok"]
    assert seen == ["/v1/responses" if mode == "responses" else "/v1/chat/completions"]


@pytest.mark.parametrize(
    "body",
    [
        {"status": "failed"},
        {"error": {"message": "oops"}},
        {"status": "queued"},
        {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
        {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]},
        {
            "output": [
                {
                    "type": "message",
                    "status": "incomplete",
                    "content": [{"type": "output_text", "text": "7"}],
                }
            ]
        },
    ],
)
async def test_failed_or_filtered_response_never_counts(body):
    def serve(request):
        return httpx.Response(200, json={**output(), **body})

    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        answer = await client.complete(
            EndpointConfig(base_url="https://test.invalid/v1/responses", model="test"), "7"
        )
    assert answer.raw_error and not answer.text


async def test_explicit_model_error_does_not_trigger_route_fallback():
    paths = []

    def serve(request):
        paths.append(request.url.path)
        return httpx.Response(
            404, json={"error": {"code": "model_not_found", "message": "Not Found"}}
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert not (
            await client.preflight(
                EndpointConfig(base_url="https://relay.invalid", model="unknown")
            )
        )["ok"]
    assert paths == ["/v1/chat/completions"]


async def test_short_truncation_retries_same_route_and_keeps_alias_settings():
    calls = []

    def serve(request):
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        calls.append(body["max_output_tokens"])
        assert body["reasoning"] == {"effort": "low"} and "temperature" not in body
        return httpx.Response(
            200,
            json={
                **output(),
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        )

    alias = EndpointConfig(
        base_url="https://test.invalid", model="relay-alias", api_mode="responses"
    )
    ref = EndpointConfig(
        provider="openai",
        base_url="https://test.invalid",
        model="gpt-6.3-astra",
        api_mode="responses",
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        client.configure_alias(alias, ref)
        assert client.sampling_settings(alias)["token_param"] == "max_output_tokens"
        result = await client.complete(alias, "test")
        assert result.raw_error and result.truncated and not result.text
    assert calls == [256, 512]


async def test_enrollment_and_legacy_batch_identity(tmp_path, monkeypatch):
    reg = FingerprintRegistry(tmp_path / "off", tmp_path / "usr")
    prompts = {p.prompt: k for k, p in PROBE_BY_ID.items()}
    calls = []

    def serve(req):
        calls.append(req.url.path)
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "test"}]})
        prompt = json.loads(req.content)["input"]
        answers = MOCK_PERSONAS["sim-gpt-flagship"]["single_token"]
        return httpx.Response(
            200, json=output(next(iter(answers[prompts[prompt]])) if prompt in prompts else "7")
        )

    def batch(**kwargs):
        plan = EnrollmentPlan(
            models=[dict(model="test", provider="openai", depth="quick", **kwargs)]
        )
        return EnrollmentBatch(
            plan, reg, directory=tmp_path / "progress", transport=httpx.MockTransport(serve)
        )

    monkeypatch.setattr(
        "verityprobe.enrollment_batch.resolve_provider_key", lambda _: "synthetic-test-key"
    )
    old = batch().plan.model_dump(mode="json", exclude={"request_budget", "budget"})
    del old["models"][0]["api_mode"]
    assert (
        batch().id
        == batch(api_mode="auto").id
        == hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    )
    live = batch(api_mode="responses")
    assert len({live.id, batch().id, batch(api_mode="chat_completions").id}) == 3
    assert live.preview["rows"][0]["api_mode"] == "responses"
    result = await live.run(confirm=True)
    assert result["status"] == "complete" and result["requests"] == 73
    assert calls.count("/v1/responses") == 72 and calls.count("/v1/models") == 1
    assert reg.list_profiles()[0].sampling_settings["api_mode"] == "responses"
    assert (await batch(api_mode="responses").run(confirm=True))["status"] == "complete"
    assert len(calls) == 73


@pytest.fixture
def captures(monkeypatch, tmp_path):
    seen = []

    async def record(self, *eps, **kwargs):
        seen.append(tuple(ep.api_mode for ep in eps))
        if "family" in kwargs:
            return FingerprintProfile(
                provider="openai",
                profile_id="p",
                family="openai",
                model_id="test",
                display_name="test",
            ), tmp_path / "fp.json"
        return SimpleNamespace(model_dump=lambda: {})

    for name in ["verify_live_ab", "identify", "enroll_official"]:
        monkeypatch.setattr(VerityProbeEngine, name, record)
    monkeypatch.setattr(cli, "_render_report", lambda r: None)
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    return seen


def test_cli_explicit_modes(captures):
    runner = CliRunner()
    base = ["--api-mode", "responses", "--model", "test", "--api-key", "fake"]
    args = base + ["--base-url", "https://relay.invalid"]
    for cmd in [
        [
            "verify",
            *args,
            "--official-provider",
            "openai",
            "--official-key",
            "fake",
            "--official-api-mode",
            "chat_completions",
        ],
        ["identify", *args],
        ["enroll", *base, "--provider", "openai"],
    ]:
        result = runner.invoke(cli.app, cmd)
        assert result.exit_code == 0, (result.output, result.exception)
    assert captures == [("responses", "chat_completions"), ("responses",), ("responses",)]
    assert runner.invoke(cli.app, ["identify", *args, "--provider", "gemini"]).exit_code == 2


async def test_web_explicit_modes(captures):
    base = dict(
        target_model="test",
        target_base_url="https://relay.invalid",
        target_api_key="fake",
        target_api_mode="responses",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://test"
    ) as client:
        for action, payload in [
            (
                "verify",
                dict(
                    **base,
                    official_preset="openai",
                    official_api_key="fake",
                    official_api_mode="chat_completions",
                ),
            ),
            ("identify", base),
            (
                "enroll",
                dict(preset_id="openai", model="test", api_mode="responses", api_key="fake"),
            ),
        ]:
            res = await client.post("/api/jobs/" + action, json=payload)
            assert res.status_code == 200
            await asyncio.sleep(0)
            assert web._JOBS[res.json()["job_id"]]["status"] == "completed"
        assert captures == [("responses", "chat_completions"), ("responses",), ("responses",)]
        invalid = await client.post(
            "/api/jobs/identify", json=dict(**base, target_provider="gemini")
        )
        assert invalid.status_code == 400


def test_browser_protocol_and_batch_choices():
    if not shutil.which("node"):
        pytest.skip("Node is required for browser controls")
    html = (web.STATIC_DIR / "index.html").read_text()
    for selector in ["vProvider", "iProvider", "vOffApiMode", "eApiMode"]:
        assert 'value="responses"' in html.split('id="' + selector + '"')[1].split("</select>")[0]
    js = r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const nodes={},el=id=>nodes[id]??={value:'',listeners:{},addEventListener(k,f){this.listeners[k]=f},classList:{toggle(){}}};
const ctx=vm.createContext({document:{addEventListener(){},getElementById:el}});
const run=code=>vm.runInContext(code,ctx);
run(fs.readFileSync(process.argv[1],'utf8'));
assert.equal(run('targetProtocol("responses").target_api_mode'),"responses");
assert.equal(run('targetProtocol("chat_completions").target_provider'),"openai_compat");
assert.equal(run('targetProtocol("anthropic").target_provider'),"anthropic");
el('vOffPreset').value='openai';el('vOffApiMode').value='responses';
run("syncOfficialModes()");
assert.equal(run('officialMode("openai","vOffApiMode")'),"responses");
el('vOffPreset').value='gemini';run("syncOfficialModes()");
assert.equal(el('vOffApiMode').disabled,true);
assert.equal(run('officialMode("gemini","vOffApiMode")'),"auto");
run('renderBatch=()=>{};state.presets=[{id:"openai"}];setupEnrollmentPlan()');
const choose=value=>el("planForm").listeners.input({target:{value,dataset:{planField:"provider"},closest:()=>({dataset:{planIndex:0}})}});
choose("openai/responses");
assert.equal(run("planPayload().models[0].api_mode"),"responses");
run('state.lang="en";renderPlanRows()');
assert.match(el("planRows").innerHTML,/value="openai\/responses" selected/);
choose("kimi");
assert.equal(run("planPayload().models[0].api_mode"),undefined);
"""
    subprocess.run(["node", "-e", js, str(web.STATIC_DIR / "app.js")], check=True)


@pytest.mark.parametrize(
    "provider,name,path,first",
    [
        ("openai", "deployment", "/v1", "responses"),
        ("openai_compat", "gpt-6-luna", "/v1", "responses"),
        ("openai_compat", "openai/gpt-6-luna", "/v1", "responses"),
        ("openai_compat", "O3-mini", "/v1", "responses"),
        ("openai_compat", "alias", "/v1/responses", "responses"),
        ("openai_compat", "gpt-6-luna", "/v1/chat/completions", "chat/completions"),
        ("openai", "gpt-6-luna", "/v1/chat/completions/", "chat/completions"),
        ("openai_compat", "qwen", "/v1", "chat/completions"),
    ],
)
async def test_openai_defaults(provider, name, path, first):
    routes = []

    def serve(req):
        routes.append(req.url.path)
        if first == "responses":
            return httpx.Response(200, json=output())
        return httpx.Response(200, json={"choices": [{"message": {"content": "7"}}]})

    ep = EndpointConfig(base_url="https://example.invalid" + path, provider=provider, model=name)
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert (await client.preflight(ep))["ok"]
    assert routes == ["/v1/" + first]


@pytest.mark.parametrize("unsupported", [True, False])
async def test_responses_first_legacy_relay_negotiates_at_most_once(unsupported):
    routes = []

    def serve(req):
        routes.append(req.url.path)
        if req.url.path.endswith("/responses") or unsupported:
            return httpx.Response(404, json={"detail": "Not Found"})
        assert json.loads(req.content)["max_completion_tokens"] == 16
        return httpx.Response(200, json={"choices": [{"message": {"content": "7"}}]})

    ep = EndpointConfig(base_url="https://example.invalid/v1", model="gpt-6-luna")
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert (await client.preflight(ep))["ok"] is not unsupported
        assert routes == ["/v1/responses", "/v1/chat/completions"]
        if not unsupported:
            assert (await client.preflight(ep))["ok"]
            assert routes[2:] == ["/v1/chat/completions"]


@pytest.mark.parametrize("model", ["gemini-4-hydrogen", "gemini-4-carbon"])
async def test_gemini_native_paths_and_usage(model):
    requests = []

    def serve(req):
        requests.append(req.url.path)
        config = json.loads(req.content)["generationConfig"]
        assert "temperature" not in config and config["thinkingConfig"] == {"thinkingLevel": "low"}
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"thought": True, "text": "hidden"}, {"text": "7"}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "thoughtsTokenCount": 5,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 16,
                },
            },
        )

    ep = EndpointConfig(base_url="https://example.invalid/v1beta", model=model, provider="gemini")
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        res = await client.complete(ep, "test")
        assert res.text == "7" and res.completion_tokens == 6 and res.prompt_tokens == 10
    assert requests == [f"/v1beta/models/{model}:generateContent"]


def test_starter_preview(tmp_path):
    from pathlib import Path

    from verityprobe.enrollment_plan import parse_plan, plan_enrollment

    data = parse_plan((Path(__file__).resolve().parents[1] / "examples/starter.json").read_bytes())
    preview = plan_enrollment(data, FingerprintRegistry(tmp_path / "off", tmp_path / "usr"))
    assert preview["families"] == preview["covered_prefix"] == 3
    assert (
        preview["preview_only"]
        and preview["requests"] == 615
        and preview["budget_status"] == "within"
    )
    assert preview["rows"][0]["api_mode"] == "responses"
