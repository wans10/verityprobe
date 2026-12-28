"""Verify signed direct checks against synthetic HTTP responses, never a real model."""

import json
from collections import Counter

import httpx
import pytest
from fastapi.testclient import TestClient
from test_reference_controls import SECRET, endpoint, request, response
from test_release_three import expanded
from typer.testing import CliRunner

from verityprobe import cli, engine
from verityprobe.engine import VerityProbeEngine
from verityprobe.providers import ReferenceSettingsError, UnifiedLLMClient, reference_controls
from verityprobe.report import report_to_markdown
from verityprobe.web import app as web


def limits(req, ref):
    data = json.loads(req.content)
    assert req.url.host == "relay.example"
    if ref.provider == "openai":
        assert req.url.path == "/v1/responses"
        assert data["reasoning"] == {"effort": "low"} and data["store"] is False
        assert "temperature" not in data
        return data["max_output_tokens"]
    if ref.provider == "anthropic":
        assert req.url.path == "/v1/messages"
        assert "temperature" not in data
        return data["max_tokens"]
    assert req.url.path.endswith(":generateContent")
    cfg = data["generationConfig"]
    assert cfg["thinkingConfig"] == {"thinkingLevel": "low"} and "temperature" not in cfg
    return cfg["maxOutputTokens"]


@pytest.mark.parametrize("index", range(12))
async def test_standard_direct_on_wire(index):
    refs = expanded()
    ref = refs[index]
    ep = endpoint(ref, alias=index % 2 == 1)
    calls = []

    def receive(req):
        calls.append(req)
        return response(req, ref.provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        before = client.sampling_settings(ep)
        report = await VerityProbeEngine(client=client).verify_against_registry(
            ep, claimed_model=ref.model_id, candidate_profiles=refs, direct_check=True
        )
        assert not client._scoped_caps and client.sampling_settings(ep) == before
    assert report.reference_info["matched_settings"]
    plan = report.reference_info["direct_check"]
    assert plan["long_limit"] == 1024
    assert plan["different_limits"] == (index < 6)
    assert report.probe_stats["sampling_settings"] == ref.sampling_settings
    assert report.probe_stats["total_calls"] == 203
    assert Counter(limits(req, ref) for req in calls) == {256: 194, 1024: 10}
    for req in calls:
        if ref.provider == "gemini":
            assert req.url.path.endswith("/" + ep.model + ":generateContent")
        else:
            assert json.loads(req.content)["model"] == ep.model
    assert "直接替换核验" in report_to_markdown(report)
    assert SECRET not in report.model_dump_json()


@pytest.mark.parametrize("kind", ["behavioral", "hard"])
@pytest.mark.parametrize("index", [0, 2, 4, 7, 9, 11])
async def test_direct_truncation_never_retries_or_scores(index, kind):
    ref = expanded()[index]
    calls = []

    def truncate(req):
        calls.append(req)
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "output_text": "partial",
                "incomplete_details": {"reason": "max_output_tokens"},
                "content": [{"type": "text", "text": "partial"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 45, "output_tokens": 1024},
                "candidates": [
                    {"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "partial"}]}}
                ],
                "usageMetadata": {"promptTokenCount": 45, "candidatesTokenCount": 1024},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(truncate)) as client:
        with client.use_reference(endpoint(ref), ref, direct_check=True) as ep:
            res = await client.complete(ep, "question", max_tokens=220, probe_kind=kind)
    assert len(calls) == 1 and limits(calls[0], ref) == 1024
    assert res.raw_error and res.truncated and not res.text and res.completion_tokens == 1024


@pytest.mark.parametrize(
    "bad", ["incomplete", "altered", "depth", "mode", "invalid", "mixed", "unsupported", "missing"]
)
async def test_reject_before_preflight(bad):
    refs = expanded()
    ep = endpoint(refs[0])
    kwargs = {"direct_check": True}
    if bad == "incomplete":
        refs.pop()
    if bad == "altered":
        refs[-1].display_name += "changed"
    if bad == "depth":
        kwargs["depth"] = "quick"
    if bad == "mode":
        kwargs["mode_label"] = "identify"
    if bad == "invalid":
        kwargs["direct_check"] = "false"
    if bad == "mixed":
        refs[-1] = refs[0]
    if bad == "unsupported":
        ep.api_mode = "chat_completions"
    if bad == "missing":
        ep.model = "unknown"
    calls = []
    async with UnifiedLLMClient(
        transport=httpx.MockTransport(lambda req: calls.append(req))
    ) as client:
        with pytest.raises(ReferenceSettingsError):
            await VerityProbeEngine(client=client).verify_against_registry(
                ep, candidate_profiles=refs, **kwargs
            )
        assert not calls and not client._scoped_caps


def test_web_batch_rejects_mixed_and_unverified_panels(monkeypatch):
    refs = expanded()
    jobs = []
    reads = []

    def snapshot():
        reads.append(1)
        return refs

    monkeypatch.setattr(web, "_signed_profiles", snapshot)
    monkeypatch.setattr(
        web, "_enqueue_verification", lambda req, slots: jobs.append(req) or "example"
    )
    a, b = (
        {**request(r.model_id), "direct_check": True, "match_settings": False} for r in refs[:2]
    )
    with TestClient(web.app) as tc:

        def run(other):
            return tc.post("/api/jobs/verify-batch", json={"layout": "models", "items": [a, other]})

        for patch in [
            {"direct_check": False},
            {"direct_check": "true"},
            {"mode": "live_ab"},
            {"target_api_mode": "chat_completions"},
        ]:
            result = run({**b, **patch})
            assert result.status_code in (400, 422) and not jobs and SECRET not in result.text
        reads.clear()
        assert run(b).is_success and len(jobs) == 2 and len(reads) == 1
        assert all(r.direct_check and r._signed_snapshot is refs for r in jobs)
        refs.pop()
        assert run(b).status_code == 400 and len(jobs) == 2


def test_cli_forwards_option_and_rejects_nonstandard(monkeypatch):
    args = [
        "verify",
        "--base-url",
        "https://relay.example",
        "--model",
        "gpt-6-luna",
        "--api-key",
        SECRET,
        "--direct-check",
    ]
    seen = []

    async def verify(self, target, **kw):
        seen.append(kw)
        raise ReferenceSettingsError("test")

    monkeypatch.setattr(VerityProbeEngine, "verify_against_registry", verify)
    for more in [["--depth", "deep"], ["--official-provider", "openai"], []]:
        result = CliRunner().invoke(cli.app, args + more)
        assert result.exit_code == 2 and SECRET not in result.output
    assert len(seen) == 1 and seen[0]["direct_check"] is True


async def test_changed_ceiling_cannot_create_alert_from_scores_alone(monkeypatch):
    refs = expanded()
    ref = refs[0]
    original = engine.fuse_verification_verdict

    def score(*args, **kwargs):
        raw = list(original(*args, **kwargs))
        raw[0] = "FAKE_SPOOFED" if kwargs.get("hard_cmp") else "SUSPICIOUS_MODIFIED"
        return tuple(raw)

    monkeypatch.setattr(engine, "fuse_verification_verdict", score)
    async with UnifiedLLMClient(
        transport=httpx.MockTransport(lambda req: response(req, ref.provider))
    ) as client:
        report = await VerityProbeEngine(client=client).verify_against_registry(
            endpoint(ref), candidate_profiles=refs, direct_check=True
        )
    assert report.reference_info["direct_check"]["long_review"]
    assert report.verdict == "SUSPICIOUS_MODIFIED" and report.confidence == 0


def test_unselected_original_limits_and_alias_unchanged():
    refs = expanded()
    for ref in refs:
        ep = endpoint(ref, alias=True)
        _, before = reference_controls(ep, ref)
        _, now = reference_controls(ep, ref, direct_check=True)
        _, after = reference_controls(ep, ref)
        assert before == after and now.min_tokens_hard == now.min_tokens_beh == 1024
        assert now.fixed_long_limits and now.pinned
    assert reference_controls(endpoint(refs[2]), refs[2])[1].min_tokens_beh == 220


@pytest.mark.parametrize(
    "group,needed,expected",
    [
        ("behavior", 480, (2, 4)),
        ("hard", 780, (6, 1)),
        ("behavior", 1400, (2, 4)),
    ],
)
async def test_haiku_partial_long_answers_and_fixed_budget(group, needed, expected):
    from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
    from verityprobe.probes.hard_probes import get_hard_probes_for_depth
    from verityprobe.task_coverage import task_coverage

    ref = next(p for p in expanded() if p.model_id == "claude-haiku-5-5")
    probes = (
        BEHAVIORAL_PROBES[:4] if group == "behavior" else get_hard_probes_for_depth("standard")[:3]
    )
    limited = {p.prompt for p in probes}

    async def run(direct):
        calls = []

        def handle(req):
            calls.append(req)
            body = json.loads(req.content)
            r = response(req, ref.provider).json()
            if body["messages"][0]["content"] in limited and body["max_tokens"] < needed:
                r["stop_reason"] = "max_tokens"
                r["content"][0]["text"] = "partial"
            return httpx.Response(200, json=r)

        async with UnifiedLLMClient(transport=httpx.MockTransport(handle)) as client:
            with client.use_reference(endpoint(ref), ref, direct_check=direct) as ep:
                fp, stats = await VerityProbeEngine(client=client).collect_fingerprint(
                    ep, depth="standard"
                )
        assert len(calls) == stats["total_calls"] == 203
        assert "partial" not in fp.model_dump_json()
        z = task_coverage(fp)
        return z["behavior_completed"], z["hard_completed"]

    assert await run(False) == expected
    assert await run(True) == (expected if needed > 1024 else (6, 4))


@pytest.mark.parametrize("index", [0, 7])
async def test_signed_parameters_remove_default_reasoning_mismatch(index):
    ref = expanded()[index]
    ep = endpoint(ref)
    client = UnifiedLLMClient()
    a = client.sampling_settings(ep)
    assert a["reasoning_effort"] == "none" and a["supports_temperature"]
    with client.use_reference(ep, ref, direct_check=True) as scoped:
        b = client.sampling_settings(scoped)
        assert b == ref.sampling_settings and b["reasoning_effort"] == "low"
        assert not b["supports_temperature"]
    assert client.sampling_settings(ep) == a


async def test_job_runs_direct_preset_with_frozen_profiles(monkeypatch, tmp_path):
    from verityprobe.history import HistoryStore

    refs = expanded()
    ref = refs[2]
    calls, finished = [], []

    def capture(req):
        calls.append(req)
        return response(req, ref.provider)

    client = UnifiedLLMClient(transport=httpx.MockTransport(capture))
    payload = {
        **request("alias"),
        "target_provider": "anthropic",
        "official_model": ref.model_id,
        "direct_check": True,
        "match_settings": False,
    }
    job = web.VerifyJobRequest(**payload)
    web._validate_verification(job, refs)
    assert job._signed_snapshot is refs
    monkeypatch.setattr(web, "UnifiedLLMClient", lambda: client)
    monkeypatch.setattr(web, "_finish_job", lambda _, result: finished.append(result))
    monkeypatch.setattr(web, "_push_progress", lambda *args: None)
    monkeypatch.setattr(web, "_fail_job", lambda _, error: pytest.fail(error))
    monkeypatch.setattr(web, "_get_history", lambda: HistoryStore(tmp_path / "history.json"))
    await web._verify("test_direct", job)
    assert len(finished) == 1 and len(calls) == 204
    assert finished[0]["reference_info"]["direct_check"]["long_limit"] == 1024
    assert (
        SECRET not in json.dumps(finished) and SECRET not in (tmp_path / "history.json").read_text()
    )
    assert Counter(limits(req, ref) for req in calls) == {256: 194, 1024: 10}
    assert all(json.loads(req.content)["model"] == "alias" for req in calls)
