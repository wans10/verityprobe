"""Offline, synthetic controls for optional supplementary usage checks."""

import asyncio
import hashlib
import json
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient
from test_pair_id import fixtures, offline
from typer.testing import CliRunner

from verityprobe import cli
from verityprobe import reasoning as rc
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.providers import ReferenceSettingsError, RequestStopped, UnifiedLLMClient
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.web import app as web


@pytest.fixture
def configured(monkeypatch, tmp_path):
    obj = {
        "version": 1,
        "models": list(rc.MODELS),
        "date": "2026-12-25",
        "settings": "responses-low-2048",
        "ranges": {k: [80 + i, 600, 700, 80, 90] for i, k in enumerate(rc.NAMES)},
    }
    path = tmp_path / "test-ranges.json"
    raw = json.dumps(obj).encode()
    path.write_bytes(raw)
    monkeypatch.setenv("VERITYPROBE_REASONING_RANGES", str(path))
    monkeypatch.setattr(rc, "RANGE_SHA", hashlib.sha256(raw).hexdigest())
    return path


def response(i, amount=None):
    count = 600 + i if amount is None else amount
    task = rc.tasks()[i]
    a = 80 + rc.NAMES.index(task.name)
    return {
        "id": f"private-response-{i}",
        "model": "not-the-answer",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": ["secret-reasoning"]},
            {
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": str(task.answer)}],
            },
        ],
        "usage": {
            "input_tokens": a,
            "output_tokens": count + 4,
            "total_tokens": a + count + 4,
            "output_tokens_details": {"reasoning_tokens": count},
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


def test_question_order_and_frozen_ranges(configured):
    panel = rc.tasks()
    assert len({t.prompt for t in panel}) == rc.LIMIT == 12
    assert [(x.name, x.variant) for x in panel] == [(k, i) for i in range(3) for k in rc.NAMES]
    bounds = rc.load_ranges()["grid"]
    for value in range(2049):
        result = (
            rc.MODELS[0] if 300 <= value <= 1401 else rc.MODELS[1] if 40 <= value <= 181 else None
        )
        assert rc.classify(bounds, value) == result
    assert rc.classify(rc.Range(80, (250, 300), (100, 110)), 180) is None
    for value in (True, "80", None, 1.0, -1, 2049):
        assert rc.classify(bounds, value) is None


@pytest.mark.parametrize(
    "problem",
    [
        "corrupt",
        "symlink",
        "trailing",
        "absent",
        "oversized",
        "directory",
        "pair_off",
        "not_bool",
        "quick",
        "unverified",
        "version",
        "unknown",
        "chat",
        "claude",
        "google",
        "other",
    ],
)
async def test_ineligible_configuration_never_sends_requests(problem, configured, monkeypatch):
    refs, _, ep = fixtures({"claude": 2, "google": 4}.get(problem, 0))
    args = {"signed_pair": True, "reasoning_check": True}
    if problem == "corrupt":
        configured.write_bytes(b"{}")
    elif problem == "symlink":
        link = configured.with_name("link")
        link.symlink_to(configured)
        monkeypatch.setenv("VERITYPROBE_REASONING_RANGES", str(link))
    elif problem == "trailing":
        configured.write_bytes(configured.read_bytes() + b" ")
    elif problem == "absent":
        configured.unlink()
    elif problem == "oversized":
        configured.write_bytes(b"0" * 4097)
    elif problem == "directory":
        monkeypatch.setenv("VERITYPROBE_REASONING_RANGES", str(configured.parent))
    elif problem == "pair_off":
        args["signed_pair"] = False
    elif problem == "not_bool":
        args["reasoning_check"] = 1
    elif problem == "quick":
        args["depth"] = "quick"
    elif problem == "unverified":
        refs[1].source = "user"
    elif problem == "version":
        for p in refs:
            for row in p.single_token.values():
                row._release_version = 9
    elif problem == "unknown":
        refs[0].model_id = "openai-alternative"
    elif problem == "chat":
        ep.api_mode = "chat_completions"
    elif problem == "other":
        for p in refs[:2]:
            p.sampling_settings.update(reasoning_effort="none", supports_temperature=True)
    engine = VerityProbeEngine()
    monkeypatch.setattr(engine.client, "preflight", lambda *a: pytest.fail("preflight attempted"))
    with pytest.raises(ReferenceSettingsError):
        await engine.identify(ep, candidate_profiles=refs, **args)


@pytest.mark.parametrize(
    "key,value",
    [
        ("version", 2),
        ("settings", "auto"),
        ("models", []),
        ("date", "invalid"),
        ("extra", 1),
        ("ranges", {}),
        ("bounds", [100, 300, 200, 70, 80]),
        ("bounds", [100, 300, 20000, 70, 80]),
        ("bounds", [True, 600, 700, 80, 90]),
        ("bounds", [100, 115, 180, 80, 90]),
    ],
)
def test_bad_file_shape_even_with_test_hash(key, value, configured, monkeypatch):
    obj = json.loads(configured.read_bytes())
    if key == "bounds":
        obj["ranges"]["grid"] = value
    else:
        obj[key] = value
    raw = json.dumps(obj).encode()
    configured.write_bytes(raw)
    monkeypatch.setattr(rc, "RANGE_SHA", hashlib.sha256(raw).hexdigest())
    assert rc.load_ranges() is None


@pytest.mark.parametrize(
    "problem,expected",
    [
        ("missing", "missing_usage"),
        ("detail", "missing_detail"),
        ("empty", "missing_detail"),
        ("negative", "invalid_usage"),
        ("too_high", "invalid_usage"),
        ("bool", "invalid_usage"),
        ("zero_visible", "invalid_usage"),
        ("zero_input", "invalid_usage"),
        ("total", "invalid_usage"),
        ("fraction", "invalid_usage"),
        ("cache", "invalid_usage"),
        ("cache_shape", "invalid_usage"),
        ("repeated_id", "request_id"),
        ("blank_id", "request_id"),
        ("no_id", "request_id"),
        ("other_input", "input_shift"),
        ("trailing_json", "malformed"),
        ("duplicate_key", "malformed"),
        ("invalid_status", "malformed"),
        ("nested", "malformed"),
        ("explicit_error", "malformed"),
        ("flat", "flat_usage"),
        ("repeat", "template"),
        ("split", "insufficient"),
        ("refusal", "insufficient"),
        ("truncated", "insufficient"),
        ("reflected", "insufficient"),
        ("ambiguous", "insufficient"),
        ("limit", "budget"),
        ("bad_http", "request"),
        ("redirect", "request"),
        ("timeout", "request"),
    ],
)
async def test_abstain_and_stop(problem, expected, configured):
    sent = []

    def service(req):
        i = len(sent)
        sent.append(req)
        if problem == "timeout":
            raise httpx.ReadTimeout("secret-sample")
        if problem == "bad_http":
            return httpx.Response(429, text="secret-sample")
        if problem == "redirect":
            return httpx.Response(302, headers={"Location": "https://bad.invalid"})
        if problem == "nested":
            return httpx.Response(200, content=b"[" * 2000 + b"]" * 2000)
        if problem == "trailing_json":
            return httpx.Response(200, content=b"{}{}")
        if problem == "duplicate_key":
            return httpx.Response(200, content=b'{"id":1,"id":2}')
        data = response(i, {"flat": 620, "ambiguous": 220, "limit": 1900 + i}.get(problem))
        u = data["usage"]
        detail = u["output_tokens_details"]
        msg = data["output"][1]["content"]
        if problem == "missing":
            data.pop("usage")
        if problem == "detail":
            u.pop("output_tokens_details")
        if problem == "empty":
            detail.pop("reasoning_tokens")
        if problem == "negative":
            detail["reasoning_tokens"] = -1
        if problem == "too_high":
            detail["reasoning_tokens"] = 7000
        if problem == "bool":
            detail["reasoning_tokens"] = True
        if problem == "zero_visible":
            detail["reasoning_tokens"] = u["output_tokens"]
        if problem == "zero_input":
            u["input_tokens"] = 0
        if problem == "total":
            u["total_tokens"] += 2
        if problem == "fraction":
            detail["reasoning_tokens"] = 1.5
        if problem == "cache":
            u["input_tokens_details"]["cached_tokens"] = 1000
        if problem == "cache_shape":
            u["input_tokens_details"] = []
        if problem == "repeated_id":
            data["id"] = "reused"
        if problem == "blank_id":
            data["id"] = " "
        if problem == "no_id":
            data.pop("id")
        if problem == "other_input":
            u["input_tokens"] += 1
            u["total_tokens"] += 1
        if problem == "invalid_status":
            data["status"] = "pending"
        if problem == "explicit_error":
            data["error"] = "secret-sample"
        if problem == "repeat":
            msg[0]["text"] = "7"
        if problem == "reflected":
            data["output_text"] = "987654"
        if problem == "split":
            msg.append(deepcopy(msg[0]))
        if problem == "refusal":
            msg[0]["type"] = "refusal"
        if problem == "truncated":
            data.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        return httpx.Response(200, json=data)

    refs, _, ep = fixtures(0)
    ranges = rc.load_ranges()
    if problem == "limit":
        ranges = {k: rc.Range(80 + i, (1500, 2000), (80, 90)) for i, k in enumerate(rc.NAMES)}
    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        with client.use_reference(ep, refs[0], pair=True) as pinned:
            info = await rc.check(client, pinned, rc.MODELS[0], ranges, lambda _: None)
    assert info["status"] == "limited" and info["reason"] == expected
    assert "review" not in info
    calls = {"flat": 12, "repeat": 4, "repeated_id": 2, "limit": 11}.get(
        problem, 5 if expected == "insufficient" else 1
    )
    assert len(sent) == calls == info["requests"]
    if problem in ("detail", "other_input", "negative", "blank_id", "explicit_error"):
        assert info["input_tokens"] == (81 if problem == "other_input" else 80)
        assert info["output_tokens"] == 604
    if problem in ("missing", "detail", "negative", "empty", "bool", "too_high", "bad_http"):
        assert info["reasoning_tokens"] is None
        assert info["reasoning_reported"] == 0
    if problem == "truncated":
        assert info["excluded"]["truncated"] == 5
    if problem == "limit":
        assert info["input_tokens"] + info["output_tokens"] >= 20000
    assert "secret" not in json.dumps(info)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("consistent", "consistent"),
        ("different", "divergent"),
        ("one_wrong", "consistent"),
        ("opposed_group", "limited"),
        ("dispersed", "limited"),
        ("few_groups", "limited"),
        ("weak", "limited"),
        ("last_error", "limited"),
        ("four_missing", "consistent"),
        ("one_type_missing", "consistent"),
        ("all_partial", "limited"),
    ],
)
async def test_consensus_needs_independent_task_types(case, expected, configured):
    class Stub:
        i = 0

        async def reasoning_probe(self, ep, prompt):
            i = self.i
            self.i += 1
            other = (
                case == "different"
                or case == "one_wrong"
                and i == 0
                or case == "dispersed"
                and i in (0, 1)
                or case == "opposed_group"
                and i in (0, 4)
                or case == "weak"
                and i in (0, 1, 2, 3)
            )
            data = response(i, 80 + i if other else 600 + i)
            if (
                case == "few_groups"
                and i in (0, 1, 4, 5)
                or case == "four_missing"
                and i < 4
                or case == "one_type_missing"
                and i % 4 == 0
                or case == "all_partial"
                and i % 2 == 1
            ):
                data.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
            if case == "last_error" and i == 11:
                data.pop("usage")
            return json.dumps(data).encode()

    info = await rc.check(Stub(), None, rc.MODELS[0], rc.load_ranges(), lambda _: None)
    assert info["status"] == expected
    assert ("review" in info) is (case == "one_wrong")
    if case == "last_error":
        assert info["matching"] == 11 and info["reason"] == "missing_usage"


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("opposite", [True, False])
async def test_real_pair_workflow_serialization_and_budget(
    index, opposite, configured, tmp_path, monkeypatch
):
    refs, q, ep = fixtures(index)
    engine = offline(monkeypatch, q)
    ordinary = await engine.identify(ep, signed_pair=True, candidate_profiles=refs)
    seen = []
    before = []
    progress = []

    async def hook(req):
        before.append(str(req.url))

    def service(req):
        i = len(seen)
        seen.append(req)
        amount = 80 + i if bool(index) ^ opposite else 600 + i
        return httpx.Response(200, json=response(i, amount))

    async with UnifiedLLMClient(
        transport=httpx.MockTransport(service), before_request=hook
    ) as client:
        engine.client = client

        async def preflight(ep):
            return {"ok": True}

        monkeypatch.setattr(client, "preflight", preflight)
        result = await engine.identify(
            ep,
            signed_pair=True,
            candidate_profiles=refs,
            reasoning_check=True,
            progress_cb=progress.append,
        )
        assert not client._scoped_caps
    assert len(seen) == len(before) == 12
    assert all(x == "https://example.invalid/v1/responses" for x in before)
    for i, req in enumerate(seen):
        assert json.loads(req.content) == {
            "input": rc.tasks()[i].prompt,
            "model": ep.model,
            "store": False,
            "max_output_tokens": 2048,
            "reasoning": {"effort": "low"},
        }
        assert req.headers["authorization"] == "Bearer " + ep.api_key
    assert (
        result.identification == ordinary.identification
        and result.verdict == ordinary.verdict == "INCONCLUSIVE"
    )
    assert result.reference_info["signed_pair"] == ordinary.reference_info["signed_pair"]
    assert result.reference_info["task_routing"] == ordinary.reference_info["task_routing"]
    info = result.reference_info["reasoning_check"]
    assert info["status"] == ("divergent" if opposite else "consistent")
    if opposite:
        assert result.reference_info["pair_review"]["usage_divergent"] is True
        assert "推理用量的整体方向与短答候选相反" in result.summary_zh
        assert "points away" in report_to_markdown(result)
    assert info["matching"] == (0 if opposite else 12)
    assert result.probe_stats["total_calls"] == 215 and result.probe_stats["reasoning_calls"] == 12
    assert result.probe_stats["prompt_tokens"] == info["input_tokens"] == 978
    assert (
        result.probe_stats["completion_tokens"]
        == info["output_tokens"]
        == info["reasoning_tokens"] + 48
    )
    assert progress[-1]["total"] == progress[-1]["done"] == 215
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(result)
    assert history.list_summaries()[0]["reasoning_check"]
    assert "reasoning_review" not in history.list_summaries()[0]
    saved = history.get_report(result.report_id)
    assert "推理用量复核" in report_to_markdown(saved)
    assert "Reasoning usage" in report_to_markdown(saved)
    assert not any(
        s in report_to_json(saved)
        for s in (
            ep.api_key,
            "private-response",
            "secret-reasoning",
            "not-the-answer",
            str(configured),
            "ranges",
        )
    )
    cli._render_report(saved)


async def test_drift_skips_without_sending(configured, monkeypatch):
    refs, q, ep = fixtures(0)
    engine = offline(monkeypatch, q, shift=True)
    monkeypatch.setattr(
        engine.client, "reasoning_probe", lambda *args: pytest.fail("extra request")
    )
    result = await engine.identify(
        ep, signed_pair=True, reasoning_check=True, candidate_profiles=refs
    )
    assert result.probe_stats["total_calls"] == 203
    assert result.reference_info["reasoning_check"]["status"] == "skipped"


@pytest.mark.parametrize("cancel", [True, False])
async def test_external_stop_not_swallowed(configured, cancel):
    refs, _, ep = fixtures(0)

    async def stop(req):
        if cancel:
            raise asyncio.CancelledError
        raise RequestStopped("request_limit")

    async with UnifiedLLMClient(
        before_request=stop,
        transport=httpx.MockTransport(lambda req: pytest.fail("provider attempted")),
    ) as client:
        with (
            client.use_reference(ep, refs[0], pair=True) as pinned,
            pytest.raises(asyncio.CancelledError if cancel else RequestStopped),
        ):
            await rc.check(client, pinned, rc.MODELS[0], rc.load_ranges(), lambda _: None)


def test_ui_and_cli_refuse_ineligible_before_dispatch(monkeypatch, configured):
    refs, _, ep = fixtures(0)
    monkeypatch.setattr(web, "_signed_profiles", lambda: refs)
    monkeypatch.setattr(web, "_create_job", lambda *a: pytest.fail("job started"))
    params = dict(
        target_provider="openai_compat",
        target_base_url=ep.base_url,
        target_api_key=ep.api_key,
        target_model=ep.model,
        signed_pair=True,
        reasoning_check=True,
    )
    with TestClient(web.app) as client:
        assert client.get("/api/profiles").json()["reasoning_available"]
        for changes in [
            {"reasoning_check": 1},
            {"signed_pair": False},
            {"target_api_mode": "chat_completions"},
            {"depth": "quick"},
        ]:
            r = client.post("/api/jobs/identify", json={**params, **changes})
            assert r.status_code in (400, 422) and ep.api_key not in r.text
        configured.write_bytes(b"invalid")
        assert not client.get("/api/profiles").json()["reasoning_available"]
        assert client.post("/api/jobs/identify", json=params).status_code == 400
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
            "--reasoning-check",
            "--signed-pair",
        ],
    )
    assert result.exit_code == 2 and ep.api_key not in result.output


@pytest.mark.parametrize("enabled", [False, True])
async def test_full_wire_and_progress(configured, enabled):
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

    refs, q, ep = fixtures()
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
        prompt = data["input"]
        count = 50
        text = "7"
        if data["max_output_tokens"] == 2048:
            i = seen["reasoning"]
            assert enabled and seen["initial"] == 204 and prompt == rc.tasks()[i].prompt
            seen["reasoning"] += 1
            return httpx.Response(200, json=response(i))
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
                "output_text": text,
                "usage": {"input_tokens": count, "output_tokens": 3},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        report = await VerityProbeEngine(client=client).identify(
            ep,
            candidate_profiles=refs,
            signed_pair=True,
            reasoning_check=enabled,
            progress_cb=progress.append,
        )
    expected = 215 if enabled else 203
    assert progress[-1]["done"] == progress[-1]["total"] == expected
    assert seen["initial"] == 204 and seen["reasoning"] == expected - 203
    assert report.reference_info["signed_pair"]["candidate"] == refs[0].model_id
    assert report.probe_stats["total_calls"] == expected
    if enabled:
        assert report.reference_info["reasoning_check"]["status"] == "consistent"
    else:
        assert "reasoning_check" not in report.reference_info


async def test_web_worker_can_return_diagnostic_and_save_it(tmp_path, monkeypatch, configured):
    refs, q, ep = fixtures()
    engine = offline(monkeypatch, q)
    jobs = []
    output = []

    async def mock(ep, prompt):
        return b'{"id":"secret-id","status":"completed","usage":{"input_tokens":80,"output_tokens":555}}'

    monkeypatch.setattr(engine.client, "reasoning_probe", mock)
    monkeypatch.setattr(web, "VerityProbeEngine", lambda **kw: engine)
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(web, "_signed_profiles", lambda: refs)
    monkeypatch.setattr(web, "_create_job", lambda *_: ("usage-job", None))
    monkeypatch.setattr(web, "_schedule", lambda jid, fn: jobs.append(fn))
    monkeypatch.setattr(web, "_finish_job", lambda jid, r: output.append(r))
    params = web.IdentifyJobRequest(
        target_base_url=ep.base_url,
        target_api_key=ep.api_key,
        target_model=ep.model,
        signed_pair=True,
        reasoning_check=True,
    )
    assert await web.start_identify_job(params) == {"job_id": "usage-job"}
    await jobs.pop()()
    info = output[0]["reference_info"]["reasoning_check"]
    assert info["reason"] == "missing_detail" and info["status"] == "limited"
    assert info["requests"] == info["metered"] == 1 and info["reasoning_tokens"] is None
    assert "secret-id" not in json.dumps(output) and ep.api_key not in json.dumps(output)
    saved = web._get_history().get_report(output[0]["report_id"])
    assert saved.reference_info["reasoning_check"] == info


@pytest.mark.parametrize("single", [False, True])
def test_cli_enabled(configured, monkeypatch, tmp_path, single):
    refs, q, ep = fixtures()
    engine = offline(monkeypatch, q)
    seen = []

    async def mock(_ep, prompt):
        seen.append(prompt)
        amount = 70 + len(seen) if not single or len(seen) == 7 else 600 + len(seen)
        return json.dumps(response(len(seen) - 1, amount)).encode()

    monkeypatch.setattr(engine.client, "reasoning_probe", mock)
    monkeypatch.setattr(engine.registry, "reference_profiles", lambda: refs)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: engine)
    dest = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "identify",
            "--api-mode",
            "responses",
            "--base-url",
            ep.base_url,
            "--api-key",
            ep.api_key,
            "--model",
            ep.model,
            "--signed-pair",
            "--reasoning-check",
            "--json-out",
            str(dest),
        ],
    )
    assert result.exit_code == 0 and len(seen) == 12
    assert "推理用量复核" in result.output and ep.api_key not in result.output
    info = json.loads(dest.read_bytes())["reference_info"]["reasoning_check"]
    if single:
        assert info["status"] == "consistent"
        assert "网格路径第2题" in "".join(result.output.split())
        assert info["review"] == {"reason": "single_opposite", "task": "grid", "question": 2}
    else:
        assert info["status"] == "divergent" and "review" not in info


@pytest.mark.parametrize("model", rc.MODELS)
@pytest.mark.parametrize("position", range(12))
async def test_single_opposite_uses_scheduled_position(configured, model, position):
    class Stub:
        sent = 0

        async def reasoning_probe(self, ep, prompt):
            i = self.sent
            self.sent += 1
            assert prompt == rc.tasks()[i].prompt
            high = (model == rc.MODELS[0]) != (i == position)
            data = response(i, 600 + i if high else 80 + i)
            # Keep the original ordinal even when an earlier variant is excluded.
            if i == (position - 4) % 12:
                data.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
            return json.dumps(data).encode()

    stub = Stub()
    info = await rc.check(stub, None, model, rc.load_ranges(), lambda _: None)
    assert info["status"] == "consistent" and info["reason"] is None
    assert info["requests"] == stub.sent == 12 and info["matching"] == 10
    assert info["opposite"] == 1 and info["excluded"] == {"truncated": 1}
    assert info["review"] == {
        "reason": "single_opposite",
        "task": rc.NAMES[position % 4],
        "question": position // 4 + 1,
    }
    assert "正常波动" in rc.describe(info)
    assert "Retest independently" in rc.describe(info, english=True)
    assert rc.tasks()[position].prompt not in rc.describe(info)


async def test_opposition_before_early_stop_is_not_a_review(configured):
    class Stub:
        sent = 0

        async def reasoning_probe(self, ep, prompt):
            i = self.sent
            self.sent += 1
            data = response(i, 80 if i == 0 else 600 + i)
            if i == 11:
                data.pop("usage")
            return json.dumps(data).encode()

    info = await rc.check(Stub(), None, rc.MODELS[0], rc.load_ranges(), lambda _: None)
    assert info["reason"] == "missing_usage" and info["opposite"] == 1
    assert info["status"] == "limited" and "review" not in info


async def test_review_survives_history_and_export_without_changing_identity(configured, tmp_path, monkeypatch):
    refs, q, ep = fixtures()
    engine = offline(monkeypatch, q)
    options = {"signed_pair": True, "candidate_profiles": refs}
    ordinary = await engine.identify(ep, **options)
    sent = []

    async def mock(_ep, prompt):
        i = len(sent)
        sent.append(prompt)
        return json.dumps(response(i, 82 if i == 2 else 600 + i)).encode()

    monkeypatch.setattr(engine.client, "reasoning_probe", mock)
    report = await engine.identify(ep, reasoning_check=True, **options)
    assert len(sent) == 12
    for attr in ("verdict", "composite_similarity", "confidence", "identification", "red_flags"):
        assert getattr(report, attr) == getattr(ordinary, attr)
    assert report.reference_info["signed_pair"] == ordinary.reference_info["signed_pair"]
    store = HistoryStore(tmp_path / "saved.json")
    store.add_report(report)
    assert store.list_summaries()[0]["reasoning_review"] is True
    saved = store.get_report(report.report_id)
    payload = report_to_json(saved)
    check = json.loads(payload)["reference_info"]["reasoning_check"]
    assert check["review"] == {"reason": "single_opposite", "task": "grid", "question": 1}
    assert check["matching"] == 11 and check["opposite"] == 1
    md = report_to_markdown(saved)
    assert "网格路径第 1 题" in md and "Grid paths question 1" in md
    for forbidden in (ep.api_key, "private-response", "secret-reasoning", "not-the-answer", sent[2]):
        assert forbidden not in md and forbidden not in payload
    # Older records have aggregate counts but no reliable question position.
    saved.reference_info["reasoning_check"].pop("review")
    legacy = HistoryStore(tmp_path / "legacy.json")
    legacy.add_report(saved)
    assert "reasoning_review" not in legacy.list_summaries()[0]
