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

    negotiations = []

    def reply(req):
        assert req.url.host == "relay.invalid"
        body = json.loads(req.content)
        if provider == "gemini":
            # Exercise the actual unsupported-thinking negotiation that leaves
            # Gemini with a settings mismatch, independently of its wire alias.
            cfg = body["generationConfig"]
            if "thinkingConfig" in cfg:
                assert not calls and not negotiations
                assert cfg["thinkingConfig"] == {"thinkingLevel": "low"}
                negotiations.append(1)
                return httpx.Response(400, text="thinkingConfig not supported")
            assert cfg["maxOutputTokens"] <= 1024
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
            if k == "animal_en" and fault == "first_multiple" and freq[k] == 1:
                answer = "private test phrase"
            if k == "animal_en" and fault == "second_multiple" and freq[k] == 11:
                answer = "private test phrase"
            if (
                (n > 204 and fault == "invalid")
                or (n == 204 and fault == "missing_first")
                or (n == 397 and fault == "missing_last")
            ):
                answer = "Please wait"
            if isinstance(fault, dict):
                answer = fault.get((k, freq[k]), answer)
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
        if isinstance(fault, dict) and n == fault.get("no_id"):
            del body["id"], body["responseId"]
        if isinstance(fault, dict) and n == fault.get("padded_id"):
            body["id"] = body["responseId"] = " id2 "
        if isinstance(fault, dict) and n == fault.get("other_id"):
            body["id"] = body["responseId"] = fault["value"]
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
    # An unsupported-parameter response is a separate preflight attempt.
    assert len(negotiations) == int(provider == "gemini")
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
        ("missing_first", 0),
        ("missing_last", 193),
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
    detail = {
        "missing_first": ("first_incomplete", "首轮有效短答不足 180 条"),
        "missing_last": ("invalid_answer", "第二轮短答无效"),
        "invalid": ("invalid_answer", "第二轮短答无效"),
        "cut": ("truncated", "第二轮输出被截断"),
        "429": ("request_error", "第二轮请求出错"),
    }.get(fault)
    if detail:
        assert r.reference_info["repeat_check"]["detail"] == detail[0]
        assert detail[1] in report_to_markdown(r)
    if fault == "missing_first":
        assert r.probe_stats["usable_answers"] == 179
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
    assert CliRunner().invoke(cli.app, opts[:-1] + ["--review-one-missing"]).exit_code == 2
    assert len(calls) == 1
    assert CliRunner().invoke(cli.app, opts + ["--review-one-missing"]).exit_code == 2
    assert len(calls) == 2 and calls[-1]["review_one_missing"] is True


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
            {"review_one_missing": "yes"},
            {"review_one_missing": True},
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
        a["review_one_missing"] = b["review_one_missing"] = True
        assert submit(b).is_success and len(jobs) == 4
        assert all(j.review_one_missing for j in jobs[2:])
        a["repeat_check"] = b["repeat_check"] = False
        assert submit(b).status_code == 400 and len(jobs) == 4
        a["repeat_check"] = b["repeat_check"] = True
        refs.pop()
        assert submit(b).status_code == 400 and len(jobs) == 4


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


@pytest.mark.parametrize("partial", [False, True])
async def test_web_worker_forwards_repeat_only(monkeypatch, tmp_path, partial):
    from test_reference_controls import request

    from verityprobe.web import app as web

    watched = []
    refs = expanded()
    monkeypatch.setenv("VERITYPROBE_RELAY_HOSTS", "relay.example")
    item = web.VerifyJobRequest(
        **{**request("gpt-6-luna"), "repeat_check": True, "match_settings": False, "review_one_missing": partial}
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
    assert watched[0].get("review_one_missing", False) is partial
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


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("round_distance", "距离超出允许范围"),
        ("reference_gap", "相对签名参考"),
        ("choices_omission", "数字与选择题去掉两题"),
        ("other_omission", "其他短答去掉两题"),
    ],
)
async def test_repeat_diagnostics_preserve_abstention(monkeypatch, fault, message):
    from verityprobe import repeat_check as rc
    from verityprobe.report import repeat_note

    original = rc._distance
    calls = 0

    def measured(a, b, **kwargs):
        nonlocal calls
        calls += 1
        mean, js, tv = original(a, b, **kwargs)
        if calls == 1:
            return (0.151 if fault == "round_distance" else 0.1), js, tv
        if fault == "reference_gap":
            return 0.159, js, tv
        if fault.endswith("_omission"):
            group = rc.CHOICES if fault == "choices_omission" else rc.OTHER
            for key in sorted(group)[2:]:
                js[key] = 0.0
        return mean, js, tv

    monkeypatch.setattr(rc, "_distance", measured)
    r, requests, _ = await run()
    info = r.reference_info["repeat_check"]
    assert len(requests) == 397 and info["extra_calls"] == 193
    assert info["reason"] == "margin" and info["detail"] == fault and not info["triggered"]
    assert r.verdict == "INCONCLUSIVE" and r.composite_similarity is None and r.confidence == 0
    assert r.identification.level == "unknown"
    assert message in repeat_note(r) and message in report_to_markdown(r)
    assert fault in report_to_json(r)
    for stale in (None, {}, "<unknown>", "truncated"):
        info["detail"] = stale
        assert "删题" not in repeat_note(r)
        assert "remov" not in repeat_note(r, english=True)
        assert "截断" not in repeat_note(r)
        assert "<unknown>" not in repeat_note(r)
    del info["detail"]
    assert "相似性优势不足" in repeat_note(r)
    assert "删题" not in repeat_note(r)


def _close_rounds():
    from test_settings_review import profile

    from verityprobe import answer_review, repeat_check
    from verityprobe.coded import CodedRow

    refs = expanded()
    a, b = profile(), profile()
    for sample in (a, b):
        sample.single_token = answer_review._rows(sample)
    for n, k in enumerate(sorted(a.single_token)):
        x, y = b.single_token[k].counts
        count = 3 if n % 2 else 6
        b.single_token[k].counts = {x: count, y: 10 - count}
    # Seven ordinary prompts match one reference. The other two differ.
    for k in sorted(repeat_check.OTHER)[:7]:
        for sample in (a, b):
            sample.single_token[k] = CodedRow(
                probe_id=k, counts=refs[1].single_token[k].counts.copy(), total_trials=10
            )
    return a, b, refs


async def test_secondary_lead_survives_export_without_promotion(monkeypatch, tmp_path):
    from test_pair_id import offline

    from verityprobe.report import repeat_note

    first, second, refs = _close_rounds()
    endpoint = EndpointConfig(
        model=first.model_id,
        provider="openai_compat",
        api_mode="chat_completions",
        base_url="https://offline.invalid",
    )
    client = offline(monkeypatch, first)
    original = client.collect_fingerprint
    calls = []

    async def collect(ep, **options):
        _, stats = await original(ep)
        stats["within_scan"]["available"] = True
        observation = options["observation"]
        if calls:
            observation.totals["total_calls"] = stats["total_calls"] = 193
        observation.ids.update(f"receipt-{len(calls)}-{i}" for i in range(stats["total_calls"]))
        calls.append(stats["total_calls"])
        return (first if len(calls) == 1 else second).model_copy(deep=True), stats

    monkeypatch.setattr(client, "collect_fingerprint", collect)
    monkeypatch.setattr(client.client, "sampling_settings", lambda ep: first.sampling_settings)
    report = await client.verify_against_registry(
        endpoint, claimed_model="gpt-6-luna", candidate_profiles=refs, repeat_check=True
    )
    assert calls == [203, 193]
    assert report.verdict == "INCONCLUSIVE" and report.composite_similarity is None
    assert report.identification.level == "unknown" and report.confidence == 0
    info = report.reference_info["repeat_check"]
    assert info["reason"] == "margin" and info["detail"] == "other_omission"
    assert not info["triggered"] and info["review"] == "aligned_retest"
    assert report.probe_stats["total_calls"] == 396
    h = HistoryStore(tmp_path / "history.json")
    h.add_report(report)
    saved = h.get_report(report.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["repeat_check"] == info
    assert "全卷去掉任意两题" in report_to_markdown(saved)
    assert "incur charges" in repeat_note(report, english=True)
    for key, wrong in [
        ("extra_calls", 192), ("review", True), ("reason", "quality"),
        ("detail", "round_distance"), ("detail", {}), ("triggered", 0),
    ]:
        original_value = info[key]
        info[key] = wrong
        assert "全卷" not in repeat_note(report)
        info[key] = original_value
    report.composite_similarity = 0.98
    assert "全卷" not in repeat_note(report)


def test_retest_requires_both_directions_complete_panel_and_positive_group_gaps():
    from verityprobe import repeat_check as rc

    first, second, refs = _close_rounds()
    for x, y in [(first, second), (second, first)]:
        a, b = x.single_token, y.single_token
        assert rc._supports_retest(a, b, refs)
        assert rc._supports_retest(a, b, refs[::-1])
        assert not rc._supports_retest(a, b, refs[:-1])
        assert not rc._supports_retest(a, b, [*refs[:-1], refs[0]])
        assert not rc._supports_retest(a, a, refs)
        a, b = a.copy(), b.copy()
        k = sorted(rc.OTHER)[7]
        a[k] = b[k] = refs[1].single_token[k]
        assert not rc._supports_retest(a, b, refs)

@pytest.mark.parametrize("second", [False, True])
async def test_one_animal_rejection_stays_in_its_round_without_retry(second):
    from verityprobe.report import short_rejection_notes

    report, calls, _ = await run("second_multiple" if second else "first_multiple")
    assert report.verdict == "INCONCLUSIVE"
    assert report.composite_similarity is None
    info = report.reference_info["repeat_check"]
    assert not info["triggered"] and "review" not in info
    stats = report.probe_stats
    if second:
        assert info["extra_calls"] == 13 + 14
        assert "short_rejections" not in stats
        assert stats["usable_answers"] == 180
        section = stats["repeat_usage"]
        assert info["detail"] == "invalid_answer"
    else:
        assert info["extra_calls"] == 0 and "repeat_usage" not in stats
        assert stats["usable_answers"] == 179
        section = stats
        assert info["detail"] == "first_incomplete"
    assert len(calls) == 204 + info["extra_calls"]
    assert section["short_rejections"] == {"animal_en": {"multiple_words": 1}}
    assert len(short_rejection_notes(report)) == 1
    assert "private test phrase" not in report_to_json(report)
    assert "收到多个词" in report_to_markdown(report)


@pytest.mark.parametrize("protocol", ["responses", "chat_completions", "gemini"])
@pytest.mark.parametrize("turn", [1, 2])
async def test_retained_retest_never_promotes_or_imputes(protocol, turn, tmp_path):
    from verityprobe.report import repeat_note

    result, calls, events = await run(
        {("animal_en", 1 if turn == 1 else 11): "Red Panda"},
        provider=protocol,
        extra={"review_one_missing": True},
    )
    assert result.verdict == "INCONCLUSIVE" and result.confidence == 0
    assert result.composite_similarity is None and result.similarity_status == "sampling_mismatch"
    assert result.identification.level == "unknown" and result.identification.model_id is None
    assert len(calls) == 397 and events[-1]["total"] == events[-1]["done"] == 396
    assert {k: calls.count(p) for p, k in PROMPTS.items() if p in calls} == dict.fromkeys(ANSWERS, 20)
    info = result.reference_info["repeat_check"]
    assert info["reason"] == "partial_retest" and info["triggered"] is False
    assert (info["omitted_probe"], info["missing_round"]) == ("animal_en", turn)
    assert info["paired_answers"] == 170 and info["retained_prompts"] == 17
    assert result.probe_stats["usable_answers"] == 180 - (turn == 1)
    h = HistoryStore(tmp_path / "test.json")
    h.add_report(result)
    old = h.get_report(result.report_id)
    assert old.reference_info == result.reference_info
    assert f"第 {turn} 轮" in repeat_note(old) and "170" in report_to_markdown(old)
    assert "17 prompts" in repeat_note(old, english=True)
    assert "red panda" not in report_to_json(old).lower()
    for k, v in (
        ("omitted_probe", "<script>"), ("missing_round", True), ("paired_answers", 179),
        ("retained_prompts", 18), ("triggered", True), ("extra_calls", 192),
        ("review_one_missing", 1), ("omitted_probe", "fruit_en"),
    ):
        initial = info[k]
        info[k] = v
        assert not repeat_note(result)
        info[k] = initial


@pytest.mark.parametrize(
    ("fault", "extra"),
    [
        ("missing_first", 0),
        ("invalid", 14),
        ("dup", 1),
        ("normal", 0),
        ("cut", 1),
        ("meter", 2),
        ("replay", 193),
        ("first_multiple", 0),
        ("second_multiple", 27),
        ({("animal_en", 1): "backend offline"}, 0),
        ({("animal_en", 11): "under maintenance"}, 27),
        ({("fruit_en", 1): "red panda"}, 0),
        ({("color_en", 1): "dragon fruit"}, 0),
        ({("animal_en", 1): "red panda", "padded_id": 6}, 0),
        ({("animal_en", 1): "red panda", "padded_id": 206}, 2),
        ({("animal_en", 1): "bad request"}, 0),
        ({("animal_en", 1): "red\npanda"}, 0),
        ({("animal_en", 1): "red panda", "no_id": 7}, 0),
        ({("animal_en", 1): "red panda", "no_id": 205}, 1),
        ({("animal_en", 1): "red panda", ("fruit_en", 3): "dragon fruit"}, 0),
        ({("animal_en", 1): "red panda", ("animal_en", 11): "red panda"}, 27),
        ({("animal_en", 11): "red panda", ("animal_en", 12): "red panda"}, 45),
        ({("animal_en", 11): "red panda", ("animal_en", 12): "please wait"}, 45),
        ({("animal_en", 11): "access denied"}, 27),
        ({("letter_az_en", 1): "a b"}, 0),
    ],
)
async def test_retained_hard_stops(fault, extra):
    r, calls, _ = await run(fault, extra={"review_one_missing": True})
    assert len(calls) == 204 + extra
    item = r.reference_info["repeat_check"]
    assert r.verdict == "INCONCLUSIVE" and not item["triggered"]
    assert item["reason"] != "partial_retest"
    if extra == 45:
        counts = r.probe_stats["repeat_usage"]["short_rejections"]["animal_en"]
        assert sum(counts.values()) == 2


@pytest.mark.parametrize("invalid", [True, "on", 1, None])
async def test_missing_review_needs_explicit_repeat_check(invalid):
    with pytest.raises(ReferenceSettingsError):
        await run(enabled=False, extra={"review_one_missing": invalid})


async def test_no_loss_preserves_the_full_rule():
    r, calls, _ = await run(extra={"review_one_missing": True})
    assert r.verdict == "FAKE_SPOOFED" and len(calls) == 397
    assert r.reference_info["repeat_check"]["reason"] == "replicated"


def test_retained_review_excludes_the_entire_row_and_validates_counts():
    from test_settings_review import profile

    from verityprobe import repeat_check as rc

    a, b = profile(), profile()
    for j, (_, row) in enumerate(sorted(b.single_token.items())):
        first, second = row.counts
        count = 3 if j % 2 else 6
        row.counts = {first: count, second: 10 - count}
    missing = a.single_token["animal_en"]
    missing.counts = {"lynx": 9}
    missing.error_count = 1
    sa = dict(
        total_calls=203, usable_answers=179, rejected_answers=1, error_count=0, empty_count=0,
        within_scan={"available": True, "suspect": False}, sampling_settings=a.sampling_settings,
        short_rejections={"animal_en": {"multiple_words": 1}},
    )
    sb = {**sa, "total_calls": 193, "usable_answers": 180, "rejected_answers": 0, "short_rejections": {}}
    refs = expanded()
    for value in ("lynx", "aardvark"):
        missing.counts = {value: 9}
        assert rc.retained_review(a, b, sa, sb, refs) == "partial_retest"
        assert missing.counts == {value: 9} and missing.error_count == 1
    for changed in (
        {"short_rejections": {}}, {"short_rejections": {"animal_en": {"multiple_words": True}}},
        {"short_rejections": {"animal_en": {"service": 1}}}, {"error_count": 1},
        {"rejected_answers": 2}, {"empty_count": 1}, {"duplicate_response": True},
        {"within_scan": {"available": True, "suspect": True}}, {"usable_answers": 180},
    ):
        assert rc.retained_review(a, b, {**sa, **changed}, sb, refs) != "partial_retest"
    for invalid in (refs[:-1], refs + refs[:1], refs[:-1] + refs[:1]):
        assert rc.retained_review(a, b, sa, sb, invalid) != "partial_retest"
    missing.counts = {"lynx": 8}
    assert rc.retained_review(a, b, sa, sb, refs) == "quality"


@pytest.mark.parametrize("key, phrase", [("fruit_en", "dragon fruit"), ("color_en", "LIGHT SKY BLUE")])
@pytest.mark.parametrize("draw", [10, 20])
async def test_listed_names_never_count_as_answers(key, phrase, draw):
    r, calls, _ = await run({(key, draw): phrase}, extra={"review_one_missing": True})
    assert r.verdict == "INCONCLUSIVE" and not r.reference_info["repeat_check"]["triggered"]
    assert len(calls) == 397
    item = r.reference_info["repeat_check"]
    assert item["reason"] == "partial_retest" and item["omitted_probe"] == key
    assert item["missing_round"] == draw // 10
    assert phrase.lower() not in report_to_json(r).lower()


def test_only_prompt_specific_listed_compounds_can_continue():
    from verityprobe import repeat_check, repeat_run
    from verityprobe.probes.single_token import parse_single_token_answer

    assert repeat_run._COMPOUNDS.keys() == repeat_check.OPEN_WORDS
    for key, names in repeat_run._COMPOUNDS.items():
        for phrase in names:
            assert parse_single_token_answer(key, phrase) == ("", "multiple_words")
            for target in repeat_check.OPEN_WORDS:
                obs = repeat_run.Observation(review_one_missing=True)
                obs.check_format(target, phrase)
                assert obs.reject(target, "multiple_words") == (target == key)
                assert phrase not in repr(obs)
        for phrase in (
            "account suspended", "backend offline", "upstream disconnected", "payment required",
            "still working", "under maintenance", "network down", "private test phrase",
            "red\npanda", "red  panda", "**red panda**", "red panda.", "red panda!", "King cobra",
        ):
            obs = repeat_run.Observation(review_one_missing=True)
            obs.check_format(key, phrase)
            assert not obs.reject(key, "multiple_words")


@pytest.mark.parametrize("provider", ["responses", "chat_completions", "gemini"])
@pytest.mark.parametrize("n", [2, 204, 205, 397])
async def test_full_repeat_abstains_on_missing_receipt(provider, n):
    from verityprobe.report import repeat_note

    r, calls, _ = await run({"no_id": n}, provider=provider)
    info = r.reference_info["repeat_check"]
    assert r.verdict == "INCONCLUSIVE" and not info["triggered"]
    assert info["extra_calls"] == max(0, n - 204)
    assert len(calls) == 204 + info["extra_calls"]
    assert info["reason"] == "quality"
    assert info["detail"] == ("first_missing_id" if n <= 204 else "missing_id")
    assert ("首轮" if n <= 204 else "第二轮") in repeat_note(r)
    assert "response ID" in repeat_note(r, english=True)
    assert "有效回执" in report_to_markdown(r)


@pytest.mark.parametrize("value", [" id2 ", " ", "id 2", "id2\t", "id\u200b2", "id2\n"])
@pytest.mark.parametrize("n", [75, 206])
async def test_invalid_receipt_cannot_support_repeat(value, n):
    r, calls, _ = await run({"other_id": n, "value": value})
    info = r.reference_info["repeat_check"]
    assert info["reason"] == "quality" and not info["triggered"]
    assert len(calls) == max(204, n)
    assert r.verdict == "INCONCLUSIVE"


def _three_samples():
    """The two target rounds lose one group margin but each agrees with a third scan."""
    from verityprobe import repeat_check as rc
    from verityprobe import review_panel as rp
    from verityprobe.coded import answer_code

    a, b, refs = _close_rounds()
    doc = metered()
    peer = doc["controls"][rp.MEMBERS[0]]
    for i, k in enumerate(sorted(rc.STANDARD)):
        first, second = peer[k]
        n = (5, 6, 7, 4, 4, 3, 7, 7)[i % 8]
        peer[k] = {first: n, second: 10 - n}
    for k in sorted(rc.OTHER)[:7]:
        peer[k] = a.single_token[k].counts.copy()
    k = "city_cn_zh"
    (x,) = peer[k]
    y = answer_code(k, "fixture-only")
    a.single_token[k].counts = {x: 7, y: 3}
    b.single_token[k].counts = {x: 3, y: 7}
    peer[k] = {x: 5, y: 5}
    return a, b, refs, doc


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize("change", ["none", "pin", "missing"])
async def test_confirm_both_rounds_without_upgrading(tmp_path, monkeypatch, order, change):
    from test_pair_id import offline
    from test_review_panel import pin

    from verityprobe import review_panel as rp
    from verityprobe.report import repeat_note

    a, b, refs, doc = _three_samples()
    first, second = (a, b) if not order else (b, a)
    path = pin(tmp_path, monkeypatch, doc)
    verifier = offline(monkeypatch, first)
    original = verifier.collect_fingerprint
    ep = EndpointConfig(
        base_url="https://example.invalid",
        model=first.model_id,
        provider="openai_compat",
        api_mode="chat_completions",
    )
    calls = []

    async def collect(endpoint, **kw):
        _, stats = await original(endpoint)
        stats["within_scan"]["available"] = True
        obs = kw["observation"]
        if calls:
            if change == "pin":
                path.write_bytes(b"{}")
            if change == "missing":
                path.unlink()
            obs.totals["total_calls"] = stats["total_calls"] = 193
        obs.ids.update(f"sim-{len(calls)}-{i}" for i in range(stats["total_calls"]))
        calls.append(stats["total_calls"])
        return (first if len(calls) == 1 else second).model_copy(deep=True), stats

    monkeypatch.setattr(verifier, "collect_fingerprint", collect)
    monkeypatch.setattr(verifier.client, "sampling_settings", lambda ep: first.sampling_settings)
    r = await verifier.verify_against_registry(
        ep, claimed_model="gpt-6-luna", candidate_profiles=refs, repeat_check=True
    )
    assert calls == [203, 193]
    assert r.verdict == "INCONCLUSIVE" and r.confidence == 0 and r.composite_similarity is None
    assert r.identification.level == "unknown" and r.identification.model_id is None
    info = r.reference_info["repeat_check"]
    assert info["review"] == "aligned_retest" and info["reason"] == "margin"
    assert info["triggered"] is False
    expected = "supported" if change == "none" else "unconfirmed"
    assert info["control_check"] == expected
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(r)
    saved = store.get_report(r.report_id)
    assert saved.reference_info == r.reference_info
    text = report_to_markdown(saved) + report_to_json(saved)
    assert all(k not in text for k in [str(path), *rp.MEMBERS, "sim-0-1", "fixture-only"])
    if change == "none":
        assert "同一份独立本地对照" in text and "same independent local control" in text
    else:
        assert "未能同时印证" in text
    for error in ("unknown", True, "no_support", "<script>"):
        info["control_check"] = error
        assert "独立本地对照" not in repeat_note(r)
    info["control_check"] = "supported"
    r.reference_info["settings_review"]["corroboration"] = "disabled"
    assert "独立本地对照" not in repeat_note(r)


@pytest.mark.parametrize(
    "defect",
    [
        "copied",
        "meter",
        "wrong",
        "order",
        "old",
        "shift",
        "incomplete",
        "panel",
        "duplicate_ref",
        "mixed",
        "self",
        "missing",
        "swapped",
    ],
)
def test_both_rounds_need_one_distinct_consistent_control(tmp_path, monkeypatch, defect):
    from test_review_panel import pin

    from verityprobe import repeat_check as rc
    from verityprobe import review_panel as rp

    a, b, refs, doc = _three_samples()
    first, second = rp.MEMBERS[:2]
    if defect == "copied":
        doc["controls"][first] = {k: r.counts.copy() for k, r in a.single_token.items()}
    if defect == "meter":
        b.tokenizer.deltas.clear()
    if defect == "wrong":
        d = doc["deltas"]
        d[first], d[second] = d[second], d[first]
    if defect == "order":
        b.sampling_settings["supports_temperature"] = True
    if defect == "old":
        doc.pop("deltas")
        doc["format"] = rp.FORMAT
    if defect == "shift":
        for row in b.single_token.values():
            row.counts = {next(iter(row.counts)): 10}
    if defect == "incomplete":
        b.single_token.pop("color_en")
    if defect == "panel":
        refs.pop()
    if defect == "duplicate_ref":
        refs[0] = refs[1]
    if defect == "mixed":
        b.protocol_dna.mixed_backend_suspect = True
    if defect == "self":
        b = a.model_copy(deep=True)
    if defect == "swapped":
        doc["controls"][second] = {k: r.counts.copy() for k, r in b.single_token.items()}
    if defect == "missing":
        doc["controls"].pop(first)
    pin(tmp_path, monkeypatch, doc)
    assert not rc.control_support(a, b, refs)
