"""Rejected provider replies must not contribute answers or task coverage."""

from __future__ import annotations

import json

import httpx
import pytest
from test_reference_controls import endpoint, response
from test_release_three import expanded

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.probes.behavior_checks import exclusion_reason
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.probes.single_token import PROBE_BY_ID
from verityprobe.providers import UnifiedLLMClient
from verityprobe.task_coverage import task_coverage

MODES = ("responses", "chat", "messages", "gemini")
MARKER = "hidden-sample-placeholder"


def target(mode):
    p, api = {
        "responses": ("openai", "responses"),
        "chat": ("openai_compat", "chat_completions"),
        "messages": ("anthropic", "auto"),
        "gemini": ("gemini", "auto"),
    }[mode]
    return EndpointConfig(
        provider=p, api_mode=api, model="opaque", base_url="https://tests.invalid"
    )


def body(mode, text="cat"):
    if mode == "chat":
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 3},
        }
    if mode == "gemini":
        return {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": 30,
                "candidatesTokenCount": 1,
                "thoughtsTokenCount": 2,
            },
        }
    usage = {"input_tokens": 30, "output_tokens": 3}
    if mode == "messages":
        return {
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": usage,
        }
    return {"status": "completed", "output_text": text, "usage": usage}


def fail(mode, kind):
    data = body(mode, None if kind == "null" else "cat")
    if kind == "error":
        data["error"] = {"message": MARKER}
    elif kind in ("filtered", "interrupted"):
        blocked = kind == "filtered"
        if mode == "messages":
            data["stop_reason"] = "refusal" if blocked else "pause_turn"
        elif mode == "gemini":
            data["candidates"][0]["finishReason"] = (
                "SAFETY" if blocked else "MALFORMED_FUNCTION_CALL"
            )
        elif mode == "chat":
            data["choices"][0]["finish_reason"] = "content_filter" if blocked else "tool_calls"
        else:
            data["status"] = "incomplete" if blocked else "in_progress"
    return data


async def observe(mode, data, kind):
    requests = []

    def handler(req):
        requests.append(req)
        return httpx.Response(200, json=data)

    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.complete(target(mode), "sample", probe_kind=kind)
    assert len(requests) == 1
    assert MARKER not in result.model_dump_json()
    return result


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["single_token", "behavioral", "hard", "tokenizer"])
@pytest.mark.parametrize("issue", ["error", "filtered", "interrupted", "null", "valid"])
async def test_native_status_and_typed_answer(mode, kind, issue):
    result = await observe(mode, fail(mode, issue), kind)
    assert (result.prompt_tokens, result.completion_tokens) == (30, 3)
    if issue == "valid":
        assert result.text == "cat" and not result.raw_error and exclusion_reason(result) is None
    else:
        assert not result.text and result.raw_error and exclusion_reason(result) == "error"
        assert result._measured_tokenizer_input is None


@pytest.mark.parametrize(
    "mode,data",
    [
        ("gemini", {"promptFeedback": {"blockReason": "SAFETY"}}),
        (
            "gemini",
            {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": "cat"}]},
                        "safetyRatings": [{"blocked": True}],
                    }
                ]
            },
        ),
        (
            "gemini",
            {"candidates": [{"content": {"parts": [{"text": "cat"}, {"functionCall": {}}]}}]},
        ),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "cat"}, {"text": 123}]}}]}),
        ("messages", {"content": [{"type": "text", "text": "cat"}, {"type": "tool_use"}]}),
        ("messages", {"stop_reason": "model_context_window_exceeded"}),
        ("messages", {"type": "error"}),
        ("messages", {"role": "user"}),
        ("chat", {"choices": [{"message": {"content": "cat", "refusal": MARKER}}]}),
        ("chat", {"choices": [{"message": {"content": [{"type": "refusal", "text": "cat"}]}}]}),
        ("chat", {"choices": [{"message": {"content": "cat", "tool_calls": [{}]}}]}),
        (
            "responses",
            {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "text", "text": "cat"},
                            {"type": "output_text", "text": None},
                        ],
                    }
                ]
            },
        ),
        ("responses", {"output": [{"type": "refusal", "refusal": MARKER}]}),
        ("responses", {"refusal": MARKER}),
    ],
)
async def test_mixed_blocked_or_invalid_content(mode, data):
    result = await observe(mode, {**body(mode), **data}, "single_token")
    assert result.raw_error and not result.text
    assert (result.prompt_tokens, result.completion_tokens) == (30, 3)


@pytest.mark.parametrize(
    "mode,data",
    [
        (
            "gemini",
            {
                "candidates": [
                    {"content": {"parts": [{"thought": True, "text": MARKER}, {"text": "cat"}]}}
                ]
            },
        ),
        (
            "messages",
            {
                "stop_reason": "stop_sequence",
                "content": [
                    {"type": "thinking", "thinking": MARKER},
                    {"type": "text", "text": "cat"},
                ],
            },
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "reasoning", "text": MARKER},
                                {"type": "text", "text": "cat"},
                            ]
                        }
                    }
                ]
            },
        ),
        (
            "responses",
            {
                "output": [
                    {"type": "reasoning", "text": MARKER},
                    {"type": "message", "content": [{"type": "output_text", "text": "cat"}]},
                ]
            },
        ),
    ],
)
async def test_ignore_invisible_text_when_a_valid_answer_exists(mode, data):
    result = await observe(mode, {**body(mode), **data}, "single_token")
    assert not result.raw_error and result.text == "cat"


@pytest.mark.parametrize("mode", MODES)
async def test_one_rejected_preflight_no_probe_fanout(mode):
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=fail(mode, "filtered"))

    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        preflight = await client.preflight(target(mode))
    assert not preflight["ok"] and not preflight["sample_text"] and len(seen) == 1


@pytest.mark.parametrize(
    "provider,mode", [("anthropic", "messages"), ("gemini", "gemini"), ("openai", "responses")]
)
async def test_exclude_blocked_long_and_short_answers_from_signed_scan(provider, mode):
    refs = expanded()
    ref = next(p for p in refs if p.provider == provider)
    seen = []
    long = {p.prompt for p in [*BEHAVIORAL_PROBES, *get_hard_probes_for_depth("standard")]}
    short = PROBE_BY_ID["animal_en"].prompt

    def handler(req):
        sent = json.loads(req.content)
        prompt = (
            sent["messages"][0]["content"]
            if mode == "messages"
            else sent["contents"][0]["parts"][0]["text"]
            if mode == "gemini"
            else sent["input"]
        )
        seen.append(prompt)
        if prompt == short or prompt in long:
            return httpx.Response(200, json=fail(mode, "filtered"))
        return response(req, provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        with client.use_reference(endpoint(ref, alias=True), ref, direct_check=True) as ep:
            q, stats = await VerityProbeEngine(client=client).collect_fingerprint(
                ep, depth="standard"
            )
    assert stats["total_calls"] == len(seen) == 203
    assert stats["usable_answers"] == 170 and stats["rejected_answers"] == 10
    assert not q.single_token["animal_en"].counts
    assert len(stats["excluded_outputs"]) == 10 and stats["error_count"] == 20
    assert not q.hard_probes.results and not q.stylometry.sample_outputs
    assert not task_coverage(q)["sufficient"]


@pytest.mark.parametrize("mode", MODES)
async def test_explicit_incomplete_without_token_limit_is_unusable(mode):
    result = await observe(mode, {**body(mode), "status": "incomplete"}, "hard")
    assert result.raw_error and not result.text and not result.truncated
    assert (result.prompt_tokens, result.completion_tokens) == (30, 3)


@pytest.mark.parametrize("mode", MODES)
async def test_bad_usage_on_filtered_output_is_never_a_measurement(mode):
    data = fail(mode, "filtered")
    data["usage"] = dict(
        input_tokens=True, output_tokens="4", prompt_tokens=-2, completion_tokens=3.4
    )
    data["usageMetadata"] = dict(
        promptTokenCount="21", candidatesTokenCount=3, thoughtsTokenCount=-1
    )
    result = await observe(mode, data, "tokenizer")
    assert not result.text and result.raw_error
    assert result.prompt_tokens is None and result.completion_tokens is None
    assert result._measured_tokenizer_input is None
