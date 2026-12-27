"""No provider keys or calibration samples. Exercise opt-in native corroboration end to end."""

import hashlib
import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_pair_id import fixtures, offline
from typer.testing import CliRunner

from verityprobe import cli, reasoning
from verityprobe import native_usage as nu
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, decode_release
from verityprobe.providers import ReferenceSettingsError, RequestStopped, UnifiedLLMClient
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.web import app as web


@pytest.fixture
def calibrated(tmp_path, monkeypatch):
    settings = {
        "version": 1,
        "panels": {
            k: {
                "models": list(v),
                "inputs": [100, 101, 102, 103],
                "outputs": [[600, 700], [50, 65]],
            }
            for k, v in nu.MODELS.items()
        },
    }
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(settings))
    monkeypatch.setenv("VERITYPROBE_NATIVE_RANGES", str(path))
    monkeypatch.setattr(nu, "RANGE_SHA", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def synthetic(provider, i, amount, *, reply=None):
    answer = str(nu.tasks(provider)[i].answer) if reply is None else reply
    rid = f"private-response-{i}"
    if provider == "anthropic":
        return {
            "id": rid,
            "model": "other",
            "role": "assistant",
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 70 + i,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 10,
                "output_tokens": amount,
            },
            "content": [
                {"type": "thinking", "thinking": "private-content"},
                {"type": "text", "text": answer},
            ],
        }
    return {
        "responseId": rid,
        "modelVersion": "other",
        "usageMetadata": {
            "promptTokenCount": 100 + i,
            "candidatesTokenCount": 4,
            "thoughtsTokenCount": amount - 4,
            "totalTokenCount": 100 + i + amount,
            "cachedContentTokenCount": 30,
        },
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"thought": True, "text": "private-content"}, {"text": answer}],
                },
            }
        ],
    }


@pytest.mark.parametrize("index", [2, 3, 4, 5])
@pytest.mark.parametrize("opposing", [False, True])
async def test_native_identify_mock_transport(index, opposing, calibrated, monkeypatch, tmp_path):
    refs, q, ep = fixtures(index)
    provider = ep.provider
    ep.model = "opaque"
    engine = offline(monkeypatch, q)
    options = {"signed_pair": True, "candidate_profiles": refs[::-1]}
    ordinary = await engine.identify(ep, **options)
    assert "reasoning_check" not in ordinary.reference_info
    candidate = ordinary.reference_info["signed_pair"]["candidate"]
    assert candidate == refs[index].model_id
    high = (candidate == nu.MODELS[provider][0]) != opposing
    requests = []
    hooks = []
    events = []

    async def before(req):
        hooks.append(str(req.url))

    def send(req):
        i = len(requests)
        requests.append(req)
        data = json.loads(req.content)
        prompt = nu.tasks(provider)[i].prompt
        assert req.method == "POST" and "authorization" not in req.headers
        if provider == "anthropic":
            assert str(req.url) == "https://example.invalid/v1/messages"
            assert (
                req.headers["x-api-key"] == ep.api_key
                and req.headers["anthropic-version"] == "2023-06-01"
            )
            assert "x-goog-api-key" not in req.headers
            assert data == {
                "model": "opaque",
                "max_tokens": 2048,
                "messages": [{"role": "user", "content": prompt}],
            }
        else:
            assert str(req.url) == "https://example.invalid/v1beta/models/opaque:generateContent"
            assert req.headers["x-goog-api-key"] == ep.api_key and "x-api-key" not in req.headers
            assert data == {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "maxOutputTokens": 2048,
                    "thinkingConfig": {"thinkingLevel": "low"},
                },
            }
        return httpx.Response(200, json=synthetic(provider, i, (600 if high else 50) + i))

    async with UnifiedLLMClient(
        transport=httpx.MockTransport(send), before_request=before
    ) as client:
        engine.client = client

        async def preflight(ep):
            return {"ok": True}

        monkeypatch.setattr(client, "preflight", preflight)
        report = await engine.identify(ep, usage_check=True, progress_cb=events.append, **options)
        assert not client._scoped_caps
    assert len(requests) == len(hooks) == 4
    assert report.reference_info["signed_pair"] == ordinary.reference_info["signed_pair"]
    for k in (
        "identification",
        "verdict",
        "confidence",
        "red_flags",
        "closest_models",
        "composite_similarity",
    ):
        assert getattr(report, k) == getattr(ordinary, k)
    check = report.reference_info["reasoning_check"]
    assert check["metric"] == "total_output" and check["provider"] == provider
    assert check["status"] == ("divergent" if opposing else "consistent")
    assert check["correct"] == check["answered"] == 4
    assert check["matching"] == (0 if opposing else 4)
    if opposing:
        assert report.reference_info["pair_review"]["usage_divergent"]
        assert "总输出用量" in report.summary_zh
    assert events[-1]["done"] == events[-1]["total"] == 207
    assert report.probe_stats["reasoning_calls"] == 4 and report.probe_stats["total_calls"] == 207
    assert report.probe_stats["prompt_tokens"] == check["input_tokens"] == 406
    assert (
        report.probe_stats["completion_tokens"] == check["output_tokens"] == (2406 if high else 206)
    )
    assert check["reasoning_tokens"] == (
        None if provider == "anthropic" else check["output_tokens"] - 16
    )
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.list_summaries()[0]["total_output_check"]
    saved = store.get_report(report.report_id)
    text = report_to_json(saved) + report_to_markdown(saved)
    assert "输出用量复核" in text and "Total output usage" in text
    assert all(
        k not in text
        for k in (
            "private-response",
            "private-content",
            ep.api_key,
            str(calibrated),
            nu.tasks(provider)[0].prompt,
        )
    )
    assert saved.reference_info["reasoning_check"] == check


@pytest.mark.parametrize("provider", nu.MODELS)
@pytest.mark.parametrize(
    "case,reason",
    [
        ("http", "request"),
        ("timeout", "request"),
        ("redirect", "request"),
        ("echo_error", "malformed"),
        ("empty", "missing_usage"),
        ("negative", "invalid_usage"),
        ("noninteger", "invalid_usage"),
        ("missing_id", "request_id"),
        ("oversize", "request"),
        ("blank", "invalid"),
        ("tool", "invalid"),
        ("format", "invalid"),
        ("nested", "malformed"),
        ("duplicate", "malformed"),
        ("truncated", "truncated"),
        ("input", "input_shift"),
        ("ambiguous", "ambiguous"),
        ("id_reused", "request_id"),
        ("fixed_reply", "template"),
        ("flat", "flat_usage"),
        ("mix", "conflict"),
    ],
)
async def test_errors_excluded_and_never_retried(calibrated, provider, case, reason):
    refs, _, ep = fixtures(2 if provider == "anthropic" else 4)
    seen = []

    def send(req):
        i = len(seen)
        seen.append(req)
        if case == "http":
            return httpx.Response(429, text="private-error")
        if case == "redirect":
            return httpx.Response(307, headers={"Location": "https://other.invalid"})
        if case == "timeout":
            raise httpx.ReadTimeout("private-error")
        if case == "oversize":
            return httpx.Response(200, content=b"x" * 2_000_001)
        if case == "nested":
            return httpx.Response(200, content=b"[" * 4000 + b"]" * 4000)
        if case == "duplicate":
            return httpx.Response(200, content=b'{"x":1,"x":2}')
        count = {"flat": 620, "ambiguous": 201, "mix": 55 if i == 2 else 620 + i}.get(case, 610 + i)
        body = synthetic(
            provider,
            i,
            count,
            reply={"fixed_reply": "555555", "blank": "", "format": "result 50"}.get(case),
        )
        claude = provider == "anthropic"
        usage = "usage" if claude else "usageMetadata"
        rid = "id" if claude else "responseId"
        if case == "empty":
            body.pop(usage)
        if case == "missing_id":
            body.pop(rid)
        if case == "id_reused":
            body[rid] = "repeated"
        if case == "echo_error":
            body["error"] = {"detail": "private-error"}
        if case in ("negative", "noninteger", "input"):
            body[usage]["input_tokens" if claude else "promptTokenCount"] = {
                "negative": -1,
                "noninteger": True,
                "input": 80 if claude else 110,
            }[case]
            if not claude and case == "input":
                body[usage]["totalTokenCount"] += 10
        if case == "truncated":
            if claude:
                body["stop_reason"] = "max_tokens"
            else:
                body["candidates"][0]["finishReason"] = "MAX_TOKENS"
        if case == "tool":
            if claude:
                body["content"].append({"type": "tool_use"})
            else:
                body["candidates"][0]["content"]["parts"][-1]["functionCall"] = {}
        return httpx.Response(200, json=body)

    async with UnifiedLLMClient(transport=httpx.MockTransport(send)) as client:
        with client.use_reference(
            ep, refs[2 if provider == "anthropic" else 4], pair=True
        ) as pinned:
            check = await nu.check(
                client, pinned, nu.MODELS[provider][0], nu.load_panel(provider), lambda _: None
            )
    assert check["status"] == "limited" and check["reason"] == reason
    assert (
        check["requests"]
        == len(seen)
        == {"flat": 4, "fixed_reply": 4, "mix": 4, "id_reused": 2}.get(case, 1)
    )
    assert "private-error" not in json.dumps(check)
    if case in ("timeout", "http", "redirect", "oversize"):
        assert check["failure"]["attempt"] == 1 and "可能计费" in reasoning.describe(check)
    if case == "truncated":
        assert check["metered"] == 1 and check["excluded"]["truncated"] == 1


@pytest.mark.parametrize("index", [2, 4])
async def test_skip_and_cap(monkeypatch, calibrated, index):
    refs, q, ep = fixtures(index)
    engine = offline(monkeypatch, q, shift=True)
    calls = []

    async def mock(e, prompt):
        i = len(calls)
        calls.append(prompt)
        return json.dumps(synthetic(ep.provider, i, 600 + i)).encode()

    monkeypatch.setattr(engine.client, "native_usage_probe", mock)
    report = await engine.identify(ep, candidate_profiles=refs, signed_pair=True, usage_check=True)
    assert report.reference_info["reasoning_check"]["status"] == "skipped" and not calls
    monkeypatch.setattr(nu, "TOKEN_STOP", 700)
    info = await nu.check(
        engine.client, ep, refs[index].model_id, nu.load_panel(ep.provider), lambda _: None
    )
    assert info["reason"] == "budget" and len(calls) == 1 and info["status"] == "limited"

    async def stop(*a):
        raise RequestStopped("test boundary")

    monkeypatch.setattr(engine.client, "native_usage_probe", stop)
    with pytest.raises(RequestStopped):
        await nu.check(
            engine.client, ep, refs[index].model_id, nu.load_panel(ep.provider), lambda _: None
        )


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "wrong_hash",
        "symlink",
        "wrong_id",
        "wrong_version",
        "wrong_settings",
        "unverified",
        "wrong_mode",
        "bad_alias",
        "legacy",
        "both",
        "integer",
        "quick",
        "no_pair",
    ],
)
async def test_denied_before_preflight(monkeypatch, calibrated, case):
    refs, _, ep = fixtures(4)
    engine = VerityProbeEngine()
    args = {"signed_pair": True, "usage_check": True}
    if case == "missing":
        calibrated.unlink()
    if case == "wrong_hash":
        calibrated.write_text("{}")
    if case == "symlink":
        link = calibrated.with_name("link")
        link.symlink_to(calibrated)
        monkeypatch.setenv("VERITYPROBE_NATIVE_RANGES", str(link))
    if case == "wrong_settings":
        refs[4].sampling_settings.update(reasoning_effort="high")
    if case == "wrong_id":
        refs[5].model_id = "other"
    if case == "wrong_version":
        for p in refs:
            for row in p.single_token.values():
                row._release_version = 3
    if case == "unverified":
        refs[4].source = "user"
    if case == "wrong_mode":
        ep.api_mode = "responses"
    if case == "bad_alias":
        ep.model = "../bad"
    if case == "legacy":
        args.update(usage_check=False, reasoning_check=True)
    if case == "both":
        args.update(reasoning_check=True)
    if case == "integer":
        args.update(usage_check=1)
    if case == "quick":
        args.update(depth="quick")
    if case == "no_pair":
        args.update(signed_pair=False)
    monkeypatch.setattr(
        engine.client, "preflight", lambda *_: pytest.fail("no preflight permitted")
    )
    with pytest.raises(ReferenceSettingsError):
        await engine.identify(ep, candidate_profiles=refs, **args)


def test_no_hidden_api_calls_or_private_ranges_in_web(calibrated, monkeypatch):
    refs = list(decode_release(BUNDLED.read_bytes()).profiles)
    monkeypatch.setattr(web, "_signed_profiles", lambda: refs)
    monkeypatch.setattr(web, "_create_job", lambda *_: pytest.fail("unexpected job"))
    params = {
        "target_provider": "gemini",
        "target_base_url": "https://example.invalid",
        "target_api_key": "private-key",
        "target_model": "opaque",
        "signed_pair": True,
        "usage_check": True,
    }
    with TestClient(web.app) as client:
        data = client.get("/api/profiles").json()
        assert data["native_usage_available"] == {"anthropic": True, "gemini": True}
        assert str(calibrated) not in json.dumps(data)
        for changes in (
            {"signed_pair": False},
            {"usage_check": 1},
            {"reasoning_check": True},
            {"depth": "quick"},
        ):
            r = client.post("/api/jobs/identify", json={**params, **changes})
            assert r.status_code in (400, 422) and "private-key" not in r.text
        calibrated.write_text("invalid")
        assert not any(client.get("/api/profiles").json()["native_usage_available"].values())
        assert client.post("/api/jobs/identify", json=params).status_code == 400


def test_cli_new_flag(calibrated, monkeypatch, tmp_path):
    refs, q, ep = fixtures(2)
    engine = offline(monkeypatch, q)
    seen = []

    async def mock(_ep, prompt):
        i = len(seen)
        seen.append(prompt)
        return json.dumps(synthetic("anthropic", i, 600 + i)).encode()

    monkeypatch.setattr(engine.client, "native_usage_probe", mock)
    monkeypatch.setattr(engine.registry, "reference_profiles", lambda: refs)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: engine)
    path = tmp_path / "out.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "identify",
            "--base-url",
            ep.base_url,
            "--api-key",
            ep.api_key,
            "--model",
            ep.model,
            "--provider",
            "anthropic",
            "--signed-pair",
            "--usage-check",
            "--json-out",
            str(path),
        ],
    )
    assert result.exit_code == 0 and len(seen) == 4
    assert "输出用量复核" in result.output
    assert (
        json.loads(path.read_bytes())["reference_info"]["reasoning_check"]["metric"]
        == "total_output"
    )


def test_usage_only_not_score(calibrated):
    for k in nu.MODELS:
        panel = nu.load_panel(k)
        obs = nu.NativeObservations(panel, nu.MODELS[k][0])
        for i, t in enumerate(panel.tasks):
            obs.requests += 1
            assert not obs.add(t, json.dumps(synthetic(k, i, 610 + i, reply=str(9000 + i))))
        result = obs.result()
        assert result["correct"] == 0 and result["answered"] == 4
        assert result["status"] == "consistent"
    overlap = replace(panel, outputs=((300, 400), (90, 100)))
    assert overlap.direction(170) is None


@pytest.mark.parametrize("provider", nu.MODELS)
async def test_web_worker_calibrated_pair(provider, calibrated, monkeypatch, tmp_path):
    refs, q, ep = fixtures(2 if provider == "anthropic" else 4)
    engine = offline(monkeypatch, q)
    jobs, results, seen = [], [], []

    async def serve(_ep, prompt):
        i = len(seen)
        seen.append(prompt)
        return json.dumps(synthetic(provider, i, 605 + i)).encode()

    monkeypatch.setattr(engine.client, "native_usage_probe", serve)
    monkeypatch.setattr(web, "_signed_profiles", lambda: refs)
    monkeypatch.setattr(web, "VerityProbeEngine", lambda **kw: engine)
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(web, "_create_job", lambda *_: ("job_test", None))
    monkeypatch.setattr(web, "_schedule", lambda jid, fn: jobs.append(fn))
    monkeypatch.setattr(web, "_finish_job", lambda jid, result: results.append(result))
    request = web.IdentifyJobRequest(
        target_provider=provider,
        target_base_url=ep.base_url,
        target_api_key=ep.api_key,
        target_model=ep.model,
        signed_pair=True,
        usage_check=True,
    )
    assert await web.start_identify_job(request) == {"job_id": "job_test"}
    await jobs.pop()()
    assert len(seen) == 4
    doc = results[0]
    assert doc["reference_info"]["reasoning_check"]["provider"] == provider
    assert doc["probe_stats"]["total_calls"] == 207
    assert ep.api_key not in json.dumps(doc) and str(calibrated) not in json.dumps(doc)
    assert web._get_history().list_summaries()[0]["total_output_check"]


@pytest.mark.parametrize(
    "case",
    ["no_total", "inclusive", "broken", "no_detail", "no_counts", "boolean", "tools", "cached"],
)
def test_gemini_usage_without_double_counting(calibrated, case):
    panel = nu.load_panel("gemini")
    obs = nu.NativeObservations(panel, nu.MODELS["gemini"][0])
    body = synthetic("gemini", 0, 605)
    meta = body["usageMetadata"]
    if case == "no_total":
        meta.pop("totalTokenCount")
    if case == "inclusive":
        meta["candidatesTokenCount"] = 605
    if case == "broken":
        meta["thoughtsTokenCount"] = 500
    if case == "no_detail":
        meta.pop("thoughtsTokenCount")
    if case == "no_counts":
        meta.pop("thoughtsTokenCount")
        meta.pop("totalTokenCount")
    if case == "boolean":
        meta["totalTokenCount"] = True
    if case == "tools":
        meta["toolUsePromptTokenCount"] = 3
    if case == "cached":
        meta["cachedContentTokenCount"] = 102
    obs.requests = 1
    reason = obs.add(panel.tasks[0], json.dumps(body))
    if case in ("no_total", "inclusive", "no_detail"):
        assert reason is None and obs.outputs == 605 and obs.inputs == 100
        assert obs.result()["reasoning_tokens"] == (None if case == "no_detail" else 601)
    else:
        assert reason == "invalid_usage"
        assert obs.metered == int(case not in ("no_counts", "boolean"))


@pytest.mark.parametrize("provider", nu.MODELS)
def test_offline_mixtures_exhaustively(calibrated, provider):
    panel = nu.load_panel(provider)
    for candidate in nu.MODELS[provider]:
        for mask in range(16):
            obs = nu.NativeObservations(panel, candidate)
            for i, task in enumerate(panel.tasks):
                obs.requests += 1
                high = (candidate == nu.MODELS[provider][0]) != bool(mask & (1 << i))
                assert not obs.add(
                    task, json.dumps(synthetic(provider, i, (600 if high else 50) + i))
                )
            info = obs.result()
            assert info["opposite"] == mask.bit_count()
            assert info["status"] == (
                "consistent" if mask == 0 else "divergent" if mask == 15 else "limited"
            )
            if 0 < mask < 15:
                assert info["reason"] == "conflict"


@pytest.mark.parametrize("i", [2, 4])
async def test_native_rejects_unpinned_client(i, calibrated):
    refs, _, ep = fixtures(i)
    async with UnifiedLLMClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected dispatch"))
    ) as client:
        with pytest.raises(ReferenceSettingsError):
            await client.native_usage_probe(ep, "hello")
        with client.use_reference(ep, refs[i]) as unpaired, pytest.raises(ReferenceSettingsError):
            await client.native_usage_probe(unpaired, "hello")


def test_usage_check_responses_compatibility(monkeypatch):
    refs, _, ep = fixtures(0)
    result = object()
    monkeypatch.setattr(reasoning, "require_ranges", lambda pair: result)
    assert nu.prepare(refs[:2], ep) is result


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("reference_index", [2, 4])
async def test_full_native_wire(calibrated, enabled, reference_index):
    from collections import Counter

    from benchmarks.task_panels import reply
    from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
    from verityprobe.probes.hard_probes import get_hard_probes_for_depth
    from verityprobe.probes.single_token import PROBE_BY_ID
    from verityprobe.probes.tokenizer import (
        BASELINE_PROMPT,
        TOKENIZER_PAYLOADS,
        build_tokenizer_prompt,
    )

    refs, q, ep = fixtures(reference_index)
    provider = ep.provider
    claude = provider == "anthropic"
    tokens = {BASELINE_PROMPT: q.tokenizer.baseline_prompt_tokens}
    tokens.update(
        {
            build_tokenizer_prompt(k): q.tokenizer.baseline_prompt_tokens + q.tokenizer.deltas[k]
            for k in TOKENIZER_PAYLOADS
        }
    )
    short = {p.prompt: k for k, p in PROBE_BY_ID.items()}
    other = {
        p.prompt: p.probe_id for p in (*BEHAVIORAL_PROBES, *get_hard_probes_for_depth("standard"))
    }
    seen = Counter()
    progress = []

    def service(req):
        data = json.loads(req.content)
        prompt = (
            data["messages"][0]["content"] if claude else data["contents"][0]["parts"][0]["text"]
        )
        count = 50
        text = "7"
        if (data["max_tokens"] if claude else data["generationConfig"]["maxOutputTokens"]) == 2048:
            i = seen["reasoning"]
            assert enabled and seen["initial"] == 204 and prompt == nu.tasks(provider)[i].prompt
            seen["reasoning"] += 1
            return httpx.Response(200, json=synthetic(provider, i, 600 + i))
        seen["initial"] += 1
        if prompt in tokens:
            count = tokens[prompt]
        elif prompt in short:
            pid = short[prompt]
            index = (seen[pid] * 3) % 10
            seen[pid] += 1
            text = list(Counter(q.single_token[pid].counts).elements())[index]
        elif prompt in other:
            pid = other[prompt]
            text = reply(pid, 1, 12, natural="outcomes").text
            if pid in q.hard_probes.results:
                count = q.hard_probes.results[pid].prompt_tokens
        else:
            assert seen["initial"] == 1
        return httpx.Response(
            200,
            json={
                "id": f"stub-{seen['initial']}",
                "status": "completed",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
                "responseId": f"stub-{seen['initial']}",
                "usageMetadata": {"promptTokenCount": count, "candidatesTokenCount": 3},
                "usage": {"input_tokens": count, "output_tokens": 3},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        report = await VerityProbeEngine(client=client).identify(
            ep,
            candidate_profiles=refs,
            signed_pair=True,
            usage_check=enabled,
            progress_cb=progress.append,
        )
    expected = 207 if enabled else 203
    assert progress[-1]["done"] == progress[-1]["total"] == expected
    assert seen["initial"] == 204 and seen["reasoning"] == expected - 203
    assert report.reference_info["signed_pair"]["candidate"] == refs[reference_index].model_id
    assert report.probe_stats["total_calls"] == expected
    if enabled:
        assert report.reference_info["reasoning_check"]["status"] == "consistent"
    else:
        assert "reasoning_check" not in report.reference_info


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("hypothesis", [0, 1])
def test_point_reference_cannot_vote_after_small_count_changes(calibrated, side, hypothesis):
    from itertools import product

    panel = nu.load_panel("gemini")
    center = (650, 60)[side]
    outputs = list(panel.outputs)
    outputs[side] = (center, center)
    config = replace(panel, outputs=tuple(outputs))
    for deltas in product((-1, 0, 1), repeat=4):
        obs = nu.NativeObservations(config, nu.MODELS["gemini"][hypothesis])
        for i, t in enumerate(config.tasks):
            obs.requests += 1
            assert obs.add(t, json.dumps(synthetic("gemini", i, center + deltas[i]))) is None
        info = obs.result()
        assert info["status"] == "limited"
        assert info["reason"] == ("flat_usage" if len(set(deltas)) == 1 else "flat_reference")
        assert "未给出整体方向" in reasoning.describe(info)
        assert "No overall direction" in reasoning.describe(info, english=True)
