"""Explicit, bounded repeat checks. Every request is served in memory."""

import asyncio
import json
from collections import Counter

import httpx
import pytest
from test_answer_review import ANSWERS
from test_reference_controls import PROMPTS
from test_release_three import expanded
from test_settings_review import metered

from verityprobe import engine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig
from verityprobe.probes.tokenizer import build_tokenizer_prompt
from verityprobe.providers import ReferenceSettingsError, RequestStopped, UnifiedLLMClient
from verityprobe.report import report_to_json, report_to_markdown


async def run(fault="", *, provider="responses", enabled=True, extra=None):
    calls = []
    freq = Counter()
    ep = EndpointConfig(
        model="gpt-6-luna" if provider != "gemini" else "gateway-alias",
        api_key="dummy-key-in-memory",
        provider="gemini" if provider == "gemini" else "openai_compat",
        api_mode="auto" if provider == "gemini" else provider,
        base_url="https://relay.invalid",
    )
    claim = "gemini-4-hydrogen" if provider == "gemini" else "gpt-6-luna"
    meters = next(iter(metered()["deltas"].values()))
    if fault == "normal":
        meters = expanded()[0].tokenizer.deltas
    deltas = {build_tokenizer_prompt(k): v for k, v in meters.items()}

    def reply(req):
        assert req.url.host == "relay.invalid"
        body = json.loads(req.content)
        if provider == "gemini":
            prompt = body["contents"][0]["parts"][0]["text"]
        elif provider == "responses":
            prompt = body["input"]
        else:
            prompt = body["messages"][0]["content"]
        calls.append(prompt)
        n = len(calls)
        if n == 205:
            if fault == "cancel":
                raise asyncio.CancelledError
            if fault == "stop":
                raise RequestStopped("cost_limit")
            if fault in ("400", "429", "502"):
                return httpx.Response(int(fault), text="max_tokens temperature")
            if fault == "timeout":
                raise httpx.ReadTimeout("fixture", request=req)
        k = PROMPTS.get(prompt)
        freq[k] += 1
        answer = "7"
        if k:
            cnt = (freq[k] - 1) * (1 if fault == "unstable" else 3) % 10
            pivot = 5 if n <= 204 or fault == "replay" else 3 if sorted(ANSWERS).index(k) % 2 else 6
            answer = ANSWERS[k][int(cnt >= pivot)]
            if n > 204 and fault == "invalid":
                answer = "Please wait"
        x = 19 + deltas.get(prompt, 0)
        if fault == "meter" and n == 206:
            x += 1
        ident = "id" + str(
            2 if (n == 205 and fault == "dup") or (n == 3 and fault == "early") else n
        )
        body = {
            "id": ident,
            "responseId": ident,
            "status": "completed",
            "output_text": answer,
            "usage": {
                "input_tokens": x,
                "output_tokens": 1,
                "prompt_tokens": x,
                "completion_tokens": 1,
            },
            "choices": [{"finish_reason": "stop", "message": {"content": answer}}],
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": answer}]}}],
            "usageMetadata": {"promptTokenCount": x, "candidatesTokenCount": 1},
        }
        if fault == "cut" and n == 205:
            body.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
            body["choices"][0]["finish_reason"] = "length"
            body["candidates"][0]["finishReason"] = "MAX_TOKENS"
        return httpx.Response(200, json=body)

    events = []
    async with UnifiedLLMClient(transport=httpx.MockTransport(reply)) as client:
        try:
            r = await engine.VerityProbeEngine(
                client=client, concurrency=1
            ).verify_against_registry(
                ep,
                claimed_model=claim,
                candidate_profiles=expanded(),
                repeat_check=enabled,
                progress_cb=events.append,
                **(extra or {}),
            )
        finally:
            assert not client._scoped_caps
    assert len(calls) == r.probe_stats["total_calls"] + 1
    return r, calls, events


@pytest.mark.parametrize("protocol", ["responses", "gemini", "chat_completions"])
async def test_fresh_repeat_can_warn_without_public_identity(protocol, tmp_path, monkeypatch):
    for k in ("VERITYPROBE_REVIEW_PANEL", "VERITYPROBE_REVIEW_SHA256"):
        monkeypatch.delenv(k, raising=False)
    r, calls, events = await run(provider=protocol)
    assert r.verdict == "FAKE_SPOOFED" and len(calls) == 397, (
        r.reference_info.get("repeat_check"),
        len(calls),
    )
    assert (
        r.composite_similarity is None
        and r.confidence == 0
        and r.similarity_status == "sampling_mismatch"
    )
    assert r.identification.level == "unknown" and r.identification.model_id is None
    assert r.reference_info["repeat_check"]["triggered"]
    assert r.probe_stats["repeat_usage"]["total_calls"] == 193
    assert r.probe_stats["completion_tokens"] == 396
    assert all(calls.count(key) == 20 for key, k in PROMPTS.items() if k in ANSWERS)
    assert events[-1]["done"] == events[-1]["total"] == 396
    h = HistoryStore(tmp_path / "history.json")
    h.add_report(r)
    again = h.get_report(r.report_id)
    assert again.reference_info == r.reference_info
    text = report_to_json(again) + report_to_markdown(again)
    assert "本次追加 193" in text and "本次没有追加请求" not in text and "dummy-key" not in text
    assert "id205" not in text


async def test_initial_evidence_preserved_if_off():
    r, calls, _ = await run(enabled=False)
    assert len(calls) == 204 and r.verdict == "INCONCLUSIVE"
    assert "repeat_check" not in r.reference_info


@pytest.mark.parametrize(
    ("fault", "count"),
    [
        ("normal", 0),
        ("early", 0),
        ("unstable", 0),
        ("dup", 1),
        ("invalid", 14),
        ("replay", 193),
        ("meter", 2),
        ("timeout", 1),
        ("400", 1),
        ("429", 1),
        ("502", 1),
        ("cut", 1),
    ],
)
async def test_refuse_false_confirmation(fault, count):
    r, calls, _ = await run(fault)
    assert r.verdict == "INCONCLUSIVE" and r.composite_similarity is None
    assert len(calls) == 204 + count
    assert r.reference_info["repeat_check"]["extra_calls"] == count
    assert not r.reference_info["repeat_check"]["triggered"]
    if count:
        assert "本次没有追加请求" not in report_to_markdown(r)


@pytest.mark.parametrize("fault", ["cancel", "stop"])
async def test_extra_stop_is_not_swallowed(fault):
    with pytest.raises(asyncio.CancelledError if fault == "cancel" else RequestStopped):
        await run(fault)


@pytest.mark.parametrize(
    "options",
    [
        {"depth": "quick"},
        {"depth": "deep"},
        {"mode_label": "identify"},
        {"direct_check": True},
        {"match_settings": True},
    ],
)
async def test_incompatible_modes(options):
    with pytest.raises(ReferenceSettingsError):
        await run(extra=options)


@pytest.mark.parametrize("protocol", ["gemini", "chat_completions"])
@pytest.mark.parametrize("failure", ["cut", "429", "400", "502"])
async def test_pinned_repeat_does_not_retry(protocol, failure):
    r, calls, _ = await run(failure, provider=protocol)
    assert r.verdict == "INCONCLUSIVE"
    assert r.reference_info["repeat_check"]["extra_calls"] == 1 and len(calls) == 205
    assert r.probe_stats["error_count"] == 1
    assert r.reference_info["repeat_check"]["reason"] == "quality"


def test_repeat_is_an_explicit_cli_option(monkeypatch):
    from typer.testing import CliRunner

    from verityprobe import cli

    calls = []

    async def verify(self, ep, **kwargs):
        calls.append(kwargs)
        raise ReferenceSettingsError("mock")

    monkeypatch.setattr(engine.VerityProbeEngine, "verify_against_registry", verify)
    opts = [
        "verify",
        "--base-url",
        "https://relay.invalid",
        "--api-key",
        "key-example",
        "--model",
        "gpt-6-luna",
        "--repeat-check",
    ]
    for flags in (
        ["--depth", "deep"],
        ["--match-settings"],
        ["--direct-check"],
        ["--official-provider", "openai"],
        [],
    ):
        r = CliRunner().invoke(cli.app, opts + flags)
        assert r.exit_code == 2 and "key-example" not in r.output
    assert len(calls) == 1 and calls[0]["repeat_check"] is True


def test_web_repeat_prevalidates_all_rows_and_uses_one_snapshot(monkeypatch):
    from fastapi.testclient import TestClient
    from test_reference_controls import request

    from verityprobe.web import app as web

    refs = expanded()
    jobs = []
    snapshots = []

    def snapshot():
        snapshots.append(1)
        return refs

    monkeypatch.setattr(web, "_signed_profiles", snapshot)
    monkeypatch.setattr(
        web, "_enqueue_verification", lambda req, slots: jobs.append(req) or "example"
    )
    a, b = (
        {**request(r.model_id), "repeat_check": True, "match_settings": False} for r in refs[:2]
    )
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "relay.example")
    with TestClient(web.app, base_url="http://127.0.0.1:8765") as client:
        if web.SERVER:
            client.auth = ("admin", web.server_password())

        def submit(other):
            return client.post(
                "/api/jobs/verify-batch", json={"layout": "models", "items": [a, other]}
            )

        for change in [
            {"repeat_check": "yes"},
            {"repeat_check": False},
            {"mode": "live_ab"},
            {"direct_check": True},
            {"match_settings": True},
            {"depth": "quick"},
            {"official_model": "claude-haiku-5-5"},
            {"official_model": "unknown"},
        ]:
            assert submit({**b, **change}).status_code in (400, 422)
            assert not jobs
        snapshots.clear()
        assert submit(b).is_success and len(jobs) == 2 and len(snapshots) == 1
        assert all(j.repeat_check and j._signed_snapshot is refs for j in jobs)
        refs.pop()
        assert submit(b).status_code == 400 and len(jobs) == 2


@pytest.mark.parametrize("defect", ["tamper", "unknown", "claude", "partial", "not_bool", "mock"])
async def test_repeat_rejected_before_preflight(defect):
    refs = expanded()
    ep = EndpointConfig(
        model="gpt-6-luna", provider="openai_compat", base_url="https://relay.invalid"
    )
    if defect == "tamper":
        refs[-1].display_name = "changed"
    if defect == "partial":
        refs.pop()
    if defect == "mock":
        ep.provider = "mock"
    if defect in ("unknown", "claude"):
        ep.model = "unknown" if defect == "unknown" else "claude-haiku-5-5"
    calls = []
    async with UnifiedLLMClient(
        transport=httpx.MockTransport(lambda req: calls.append(req))
    ) as client:
        with pytest.raises(ReferenceSettingsError):
            await engine.VerityProbeEngine(client=client).verify_against_registry(
                ep, candidate_profiles=refs, repeat_check="yes" if defect == "not_bool" else True
            )
    assert not calls


async def test_web_worker_forwards_repeat_only(monkeypatch, tmp_path):
    from test_reference_controls import request

    from verityprobe.web import app as web

    watched = []
    refs = expanded()
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "relay.example")
    item = web.VerifyJobRequest(
        **{**request("gpt-6-luna"), "repeat_check": True, "match_settings": False}
    )
    web._validate_verification(item, refs)

    async def worker(self, ep, **kw):
        watched.append(kw)
        raise ReferenceSettingsError("stopped for test")

    errors = []
    monkeypatch.setattr(engine.VerityProbeEngine, "verify_against_registry", worker)
    monkeypatch.setattr(web, "_get_history", lambda: HistoryStore(tmp_path / "history.json"))
    monkeypatch.setattr(web, "_fail_job", lambda _, e: errors.append(e))
    await web._verify("test_repeat", item)
    assert len(watched) == 1 and len(errors) == 1
    assert watched[0]["candidate_profiles"] is refs
    assert (
        watched[0]["repeat_check"]
        and not watched[0].get("match_settings")
        and not watched[0].get("direct_check")
    )


async def test_settings_drift_before_repeat_is_a_veto(monkeypatch):
    from verityprobe import repeat_run

    original = repeat_run.run

    async def change(*args):
        args[0].client._get_caps(args[1]).supports_temperature = False
        return await original(*args)

    monkeypatch.setattr(repeat_run, "run", change)
    r, calls, _ = await run()
    assert r.verdict == "INCONCLUSIVE" and len(calls) == 204
    assert r.reference_info["repeat_check"]["reason"] == "settings"


def test_untrusted_effects_cannot_render_as_repeated_evidence():
    from verityprobe.models import VerificationReport
    from verityprobe.report import repeat_note

    item = {
        "limit": 193,
        "reason": "replicated",
        "extra_calls": 193,
        "triggered": True,
        "original_verdict": "INCONCLUSIVE",
    }
    r = VerificationReport(
        report_id="example",
        mode="registry",
        claimed_model="label",
        target_base_url="https://x.invalid",
        verdict="FAKE_SPOOFED",
        confidence=0.0,
        reference_info={"sampling_mismatch": True, "repeat_check": item},
    )
    assert repeat_note(r)
    for k, v in [
        ("reason", "other"),
        ("extra_calls", 192),
        ("triggered", 1),
        ("original_verdict", "VERIFIED_GENUINE"),
        ("limit", 195),
    ]:
        field = r.reference_info["repeat_check"]
        original = field[k]
        field[k] = v
        assert not repeat_note(r)
        field[k] = original
    r.verdict = "INCONCLUSIVE"
    assert not repeat_note(r)
