"""Opt-in pair checks, using only synthetic counts and simulated requests."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from test_reference_controls import response
from typer.testing import CliRunner

from verityprobe import cli
from verityprobe.coded import align, answer_code
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, LEGACY_BUNDLE, decode_release
from verityprobe.models import EndpointConfig, SingleTokenDistribution
from verityprobe.pair_id import select_pair, separation, stable_direction
from verityprobe.providers import ReferenceSettingsError, UnifiedLLMClient
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.sibling import STANDARD
from verityprobe.web import app as web


def fixtures(rep=0, n=8):
    refs = list(decode_release(BUNDLED.read_bytes()).profiles)
    a = refs[rep]
    b = next(p for p in refs if p.family == a.family and p is not a)
    query = a.model_copy(
        deep=True,
        update={
            "model_id": "hidden",
            "family": "unknown",
            "source": "user",
            "profile_id": "q",
            "display_name": "hidden",
            "provider": "openai_compat",
            "single_token": {},
        },
    )

    # Synthetic symbols. No private reference data.
    words = [
        ("dog", "cat"),
        ("北京", "南京"),
        ("london", "oslo"),
        ("heads", "tails"),
        ("正面", "反面"),
        ("red", "blue"),
        ("红", "黄"),
        ("apple", "pear"),
        ("a", "b"),
        ("july", "march"),
        ("7", "8"),
        ("7", "8"),
        ("7", "8"),
        ("mars", "earth"),
        ("python", "java"),
        ("rock", "paper"),
        ("石头", "布"),
        ("李", "张"),
    ]
    for k, (first, second) in zip(sorted(STANDARD), words, strict=True):
        for p, v in ((a, 8), (b, 1)):
            p.single_token[k].counts = {answer_code(k, first): v, answer_code(k, second): 10 - v}
        i = n if len(query.single_token) % 3 else n - 1
        query.single_token[k] = SingleTokenDistribution(
            probe_id=k, counts={first: i, second: 10 - i}, total_trials=10
        )
    ep = EndpointConfig(
        provider=a.provider,
        model="alias",
        api_key="pair-test-key",
        base_url="https://example.invalid",
    )
    return refs, query, ep


def offline(monkeypatch, q, shift=False):
    engine = VerityProbeEngine()

    async def check(ep):
        return {"ok": True}

    async def collect(ep, **kw):
        return q.model_copy(deep=True), {
            "sampling_settings": q.sampling_settings,
            "total_calls": 203,
            "usable_answers": 180,
            "rejected_answers": 0,
            "error_count": 0,
            "empty_count": 0,
            "sample_errors": [],
            "within_scan": {"suspect": shift},
        }

    monkeypatch.setattr(engine.client, "preflight", check)
    monkeypatch.setattr(engine, "collect_fingerprint", collect)
    return engine


@pytest.mark.parametrize("index", range(6))
async def test_conditional_result_does_not_override_ordinary_attribution(
    index, monkeypatch, tmp_path
):
    refs, q, ep = fixtures(index)
    expected = refs[index]
    # A misleading deployment name and a reversed reference order must not select the winner.
    ep.model = next(p.model_id for p in refs if p.family == expected.family and p != expected)
    engine = offline(monkeypatch, q)
    ordinary = await engine.identify(ep, candidate_profiles=refs)
    report = await engine.identify(ep, candidate_profiles=refs[::-1], signed_pair=True)
    assert "signed_pair" not in ordinary.reference_info
    assert ordinary.identification == report.identification
    assert report.verdict == "INCONCLUSIVE" and report.probe_stats["total_calls"] == 203
    info = report.reference_info["signed_pair"]
    assert info["candidate"] == expected.model_id and info["reason"] == "supported"
    assert info["references"] == sorted([ep.model, expected.model_id])
    assert report.reference_info["library_version"] == 2
    if expected.provider == "anthropic":
        assert report.identification.model_id is None
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(report)
    saved = history.get_report(report.report_id)
    assert history.list_summaries()[0]["signed_pair"]
    assert json.loads(report_to_json(saved))["reference_info"]["signed_pair"] == info
    assert "Conditional pair candidate" in report_to_markdown(saved)
    assert "本次未给出具体型号" not in report_to_markdown(saved)
    assert ep.api_key not in report_to_json(saved)
    assert not engine.client._scoped_caps


@pytest.mark.parametrize(
    "defect",
    [
        "mixed",
        "tasks",
        "hard",
        "shift",
        "usage",
        "tampered",
        "sparse",
        "mismatch",
        "duplicate",
        "incomplete",
    ],
)
async def test_no_pair_id_for_poor_evidence(monkeypatch, defect):
    refs, q, ep = fixtures(2, 5 if defect == "mixed" else 8)
    if defect == "tasks":
        q.stylometry.checks.popitem()
    elif defect == "hard":
        q.hard_probes.results.clear()
    elif defect == "usage":
        q.tokenizer.available = False
    elif defect == "tampered":
        q.tokenizer.deltas[next(iter(q.tokenizer.deltas))] += 1
    elif defect == "sparse":
        q.tokenizer.deltas = dict(list(q.tokenizer.deltas.items())[:9])
    elif defect == "mismatch":
        q.sampling_settings = {}
    elif defect == "duplicate":
        for row in q.single_token.values():
            a, b = row.counts
            row.counts = {a: 8, b: 2}
    elif defect == "incomplete":
        q.single_token.popitem()
    engine = offline(monkeypatch, q, shift=defect == "shift")
    if defect == "mismatch":
        with pytest.raises(ReferenceSettingsError):
            await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
        assert not engine.client._scoped_caps
        return
    report = await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert report.reference_info["signed_pair"]["candidate"] is None


@pytest.mark.parametrize(
    "problem",
    [
        "quick",
        "deep",
        "both",
        "legacy",
        "chat",
        "one",
        "family",
        "extra",
        "mixed_version",
        "untrusted",
        "inconsistent",
        "conflicting_id",
        "tokenizer",
        "repeated",
        "invalid_bool",
    ],
)
async def test_pair_rejected_before_preflight(problem, monkeypatch):
    refs, q, ep = fixtures(0)
    args = {"signed_pair": True}
    if problem in ("quick", "deep"):
        args["depth"] = problem
    if problem == "both":
        args["recheck_siblings"] = True
    if problem == "invalid_bool":
        args["signed_pair"] = "true"
    if problem == "legacy":
        refs = list(decode_release(LEGACY_BUNDLE.read_bytes()).profiles)
    if problem == "chat":
        ep.api_mode = "chat_completions"
    if problem == "one":
        refs.pop(1)
    if problem == "family":
        refs = refs[:2]
    if problem == "extra":
        refs.append(refs[0].model_copy(deep=True))
    if problem == "mixed_version":
        next(iter(refs[-1].single_token.values()))._release_version = 99
    if problem == "untrusted":
        refs[0].single_token = q.single_token
    if problem == "inconsistent":
        refs[1].sampling_settings["reasoning_effort"] = "none"
    if problem == "conflicting_id":
        refs[3].model_id = refs[0].model_id
    if problem == "tokenizer":
        refs[0].tokenizer.deltas.clear()
    if problem == "repeated":
        refs[0].single_token = refs[1].single_token
    engine = VerityProbeEngine()
    monkeypatch.setattr(engine.client, "preflight", lambda ep: pytest.fail("network attempted"))
    with pytest.raises(ReferenceSettingsError):
        await engine.identify(ep, candidate_profiles=refs, **args)


@pytest.mark.parametrize("index", [0, 2, 4])
async def test_opaque_alias_signed_protocol_and_no_extra_calls(index):
    refs, _, ep = fixtures(index)
    provider = refs[index].provider
    sent = []

    def service(req):
        sent.append(req)
        return response(req, provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        before = client.sampling_settings(ep)
        assert before != refs[index].sampling_settings
        result = await VerityProbeEngine(client=client).identify(
            ep, candidate_profiles=refs, signed_pair=True
        )
        assert client.sampling_settings(ep) == before
        assert not client._scoped_caps
    assert result.reference_info["matched_settings"]
    assert result.probe_stats["sampling_settings"] == refs[index].sampling_settings
    assert len(sent) == 204
    limits = []
    for wire in sent:
        assert wire.url.host == "example.invalid"
        body = json.loads(wire.content)
        assert "temperature" not in body
        if provider == "gemini":
            assert wire.url.path.endswith("/alias:generateContent")
            cfg = body["generationConfig"]
            assert "temperature" not in cfg and cfg["thinkingConfig"] == {"thinkingLevel": "low"}
            limits.append(cfg["maxOutputTokens"])
        elif provider == "anthropic":
            assert body["model"] == "alias" and wire.url.path.endswith("/v1/messages")
            limits.append(body["max_tokens"])
        else:
            assert body["model"] == "alias" and wire.url.path.endswith("/responses")
            assert body["reasoning"] == {"effort": "low"}
            limits.append(body["max_output_tokens"])
    assert limits.count(256) == 194
    if provider == "anthropic":
        assert limits.count(1024) == 10


@pytest.mark.parametrize("index", [0, 2, 4])
@pytest.mark.parametrize("kind", ["behavioral", "hard", "single_token", "tokenizer"])
async def test_empty_truncation_never_increases_pair_budget(index, kind):
    refs, _, ep = fixtures(index)
    calls = []

    def truncated(req):
        calls.append(req)
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "usage": {"input_tokens": 15, "output_tokens": 256},
                "usageMetadata": {
                    "promptTokenCount": 15,
                    "candidatesTokenCount": 216,
                    "thoughtsTokenCount": 40,
                },
                "incomplete_details": {"reason": "max_output_tokens"},
                "stop_reason": "max_tokens",
                "candidates": [{"finishReason": "MAX_TOKENS"}],
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(truncated)) as client:
        with client.use_reference(ep, select_pair(ep, refs)[0], pair=True) as bound:
            data = await client.complete(bound, "query", probe_kind=kind, max_tokens=220)
            assert data.truncated and not data.text and data.raw_error
            assert (data.prompt_tokens, data.completion_tokens) == (15, 256)
            assert data.finish_reason in {"max_output_tokens", "max_tokens", "MAX_TOKENS"}
    assert len(calls) == 1


def test_separation_symmetry_and_single_question_veto():
    refs, q, ep = fixtures(2)
    a, b = (align(p, q).single_token for p in select_pair(ep, refs))
    x = q.single_token
    assert separation(x, a, b) == -separation(x, b, a)
    assert separation(x, a, b) > 3 and stable_direction(x, a, b)
    assert separation(x, a, a) == 0
    key = next(iter(x))
    for k in x:
        if k != key:
            a[k] = b[k] = x[k]
    assert not stable_direction(x, a, b)


def test_cli_and_api_reject_incompatible_options_before_queue(monkeypatch):
    monkeypatch.setattr(web, "_create_job", lambda *a: pytest.fail("unexpected job"))
    args = dict(
        target_api_key="never-show-this",
        target_provider="anthropic",
        target_base_url="https://example.invalid",
        target_model="alias",
        signed_pair=True,
    )
    with TestClient(web.app) as c:
        for bad in [
            {"signed_pair": 1},
            {"depth": "deep"},
            {"recheck_siblings": True},
            {"target_provider": "openai_compat", "target_api_mode": "chat_completions"},
        ]:
            r = c.post("/api/jobs/identify", json={**args, **bad})
            assert r.status_code in (400, 422) and args["target_api_key"] not in r.text
    runner = CliRunner()
    for extra in [["--depth", "quick"], ["--recheck-siblings"], ["--api-mode", "chat_completions"]]:
        result = runner.invoke(
            cli.app,
            [
                "identify",
                "--signed-pair",
                "--base-url",
                "https://example.invalid",
                "--model",
                "alias",
                "--api-key",
                "dummy",
                *extra,
            ],
        )
        assert result.exit_code == 2


def test_reference_task_contrast_does_not_overstate_long_evidence():
    from verityprobe.pair_id import task_contrast

    refs = decode_release(BUNDLED.read_bytes()).profiles
    for a, b in zip(refs[::2], refs[1::2], strict=True):
        assert task_contrast(a, b) == task_contrast(b, a)
        result = task_contrast(a, b)
        assert result["distinct_behavior_checks"] == 0
        assert result["distinct_hard_scores"] == (0 if a.family == "openai" else 1)
        a.hard_probes.scoring_version = 1 if b.hard_probes.scoring_version == 2 else 2
        assert task_contrast(a, b)["distinct_hard_scores"] is None


async def test_signed_request_queued_with_fixed_snapshot_and_private_key(monkeypatch):
    refs, _, ep = fixtures(2)
    captured = []

    async def identify(self, endpoint, **kwargs):
        assert kwargs["candidate_profiles"] is refs and kwargs["signed_pair"]
        assert endpoint.api_key == ep.api_key
        raise ValueError(ep.api_key)

    errors = []
    monkeypatch.setattr(web, "_signed_profiles", lambda: refs)
    monkeypatch.setattr(web, "_create_job", lambda *_: ("queued_pair", {}))
    monkeypatch.setattr(web, "_schedule", lambda job, fn: captured.append(fn))
    monkeypatch.setattr(web, "_fail_job", lambda job, err: errors.append(err))
    monkeypatch.setattr(VerityProbeEngine, "identify", identify)
    params = web.IdentifyJobRequest(
        target_api_key=ep.api_key,
        target_base_url=ep.base_url,
        target_model=ep.model,
        target_provider="anthropic",
        signed_pair=True,
    )
    assert await web.start_identify_job(params) == {"job_id": "queued_pair"}
    monkeypatch.setattr(web, "_signed_profiles", lambda: [])
    await captured[0]()
    assert len(errors) == 1 and ep.api_key not in errors[0]


def test_pair_cli_serialization_preserves_standard_abstention(tmp_path, monkeypatch):
    refs, q, ep = fixtures(2)
    engine = offline(monkeypatch, q)
    monkeypatch.setattr(engine.registry, "reference_profiles", lambda: refs)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: engine)
    dest = tmp_path / "decision.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "identify",
            "--signed-pair",
            "--base-url",
            ep.base_url,
            "--model",
            "alias",
            "--api-key",
            ep.api_key,
            "--provider",
            "anthropic",
            "--json-out",
            str(dest),
        ],
    )
    assert result.exit_code == 0, result.output
    saved = json.loads(dest.read_text())
    assert saved["identification"]["model_id"] is None
    pair = saved["reference_info"]["signed_pair"]
    assert pair["candidate"] == refs[2].model_id and pair["scope"] == "short_answers"
    assert "长题可能走不同线路" in saved["summary_zh"]
    assert "本次未给出具体型号" not in result.output
    assert ep.api_key not in result.output + dest.read_text()


@pytest.mark.parametrize("bad", [None, {}, {"input_tokens": True, "output_tokens": -22}, "unknown"])
def test_truncated_usage_does_not_invent_missing_counts(bad):
    from verityprobe.providers import _signed_truncation

    response = _signed_truncation({"usage": bad}, "max_tokens", 20)
    assert (
        response.truncated and response.prompt_tokens is None and response.completion_tokens is None
    )


async def test_report_counts_truncated_tokens_but_excludes_the_replies():
    refs, _, ep = fixtures(2)
    count = 0

    def service(req):
        nonlocal count
        count += 1
        if count == 1:
            return response(req, "anthropic")
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "partial"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 15, "output_tokens": 256},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        report = await VerityProbeEngine(client=client).identify(
            ep, candidate_profiles=refs, signed_pair=True
        )
    assert count == 204
    assert report.probe_stats["prompt_tokens"] == 15 * 203
    assert report.probe_stats["completion_tokens"] == 256 * 203
    assert report.probe_stats["usable_answers"] == 0
    assert not report.reference_info["signed_pair"]["candidate"]
    assert not report.identification.model_id
