"""Exercise signed tokenizer measurements through each protocol with no outbound traffic."""

import json
import math

import httpx
import pytest
from test_reference_controls import SECRET, endpoint, response
from test_release_three import expanded

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import LLMResponse
from verityprobe.probes.tokenizer import BASELINE_PROMPT, TOKENIZER_PAYLOADS, build_tokenizer_prompt
from verityprobe.providers import UnifiedLLMClient, _signed_truncation
from verityprobe.report import report_to_markdown

KEYS = ["__baseline__", *TOKENIZER_PAYLOADS]
PROMPTS = [BASELINE_PROMPT, *(build_tokenizer_prompt(k) for k in TOKENIZER_PAYLOADS)]
DROPPED = "truncated text must not appear"


def fake(ref, cuts, seen, change=None):
    def answer(req):
        body = json.loads(req.content)
        if ref.provider == "openai":
            text = body["input"]
        elif ref.provider == "anthropic":
            text = body["messages"][0]["content"]
        else:
            text = body["contents"][0]["parts"][0]["text"]
        i = PROMPTS.index(text) if text in PROMPTS else -1
        seen.append(i)
        if i < 0:
            return response(req, ref.provider)
        cut = i in cuts
        value = 30 + 10 * i
        output = 256 if cut else 1
        word = DROPPED if cut else "OK"
        usage = dict(input_tokens=value, output_tokens=output)
        if ref.provider == "openai":
            raw = {"output_text": word, "status": "completed", "usage": usage}
            if cut:
                raw.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        elif ref.provider == "anthropic":
            raw = {
                "type": "message",
                "content": [{"type": "text", "text": word}],
                "stop_reason": "max_tokens" if cut else "end_turn",
                "usage": usage,
            }
        else:
            raw = {
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS" if cut else "STOP",
                        "content": {"parts": [{"text": word}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": value,
                    "candidatesTokenCount": 1,
                    "thoughtsTokenCount": output - 1,
                    "totalTokenCount": value + output,
                },
            }
        if change:
            change(i, raw)
        return httpx.Response(200, json=raw)

    return httpx.MockTransport(answer)


async def scan(index, cuts, *, direct=True, change=None):
    ref = expanded()[index]
    seen = []
    async with UnifiedLLMClient(transport=fake(ref, cuts, seen, change)) as client:
        with client.use_reference(endpoint(ref, alias=True), ref, direct_check=direct) as ep:
            fp, stats = await VerityProbeEngine(client=client).collect_fingerprint(
                ep, tokenizer_only=True
            )
    assert sorted(seen) == list(range(13)) and stats["total_calls"] == 13
    assert DROPPED not in fp.model_dump_json() + json.dumps(stats, default=str)
    return fp.tokenizer, stats


@pytest.mark.parametrize("index", [0, 2, 4])
@pytest.mark.parametrize("cut", range(13))
async def test_input_deltas_independent_of_truncated_text(index, cut):
    tok, s = await scan(index, {cut})
    assert tok.baseline_prompt_tokens == 30
    assert tok.deltas == {k: 10 * i for i, k in enumerate(KEYS) if i}
    assert s["prompt_tokens"] == sum(30 + 10 * i for i in range(13))
    assert s["completion_tokens"] == 268 and s["error_count"] == 1
    assert s["tokenizer_truncation"] == {
        "probes": [KEYS[cut]],
        "input_retained": True,
        "measured_deltas": 12,
    }


@pytest.mark.parametrize("index", [0, 2, 4])
async def test_multiple_truncations_and_ordinary_signed_mode_keep_exclusions(index):
    for cuts, n, direct in [
        ({1, 2}, 10, True),
        ({0, 1}, 0, True),
        ({3}, 11, False),
        ({0}, 0, False),
    ]:
        tok, s = await scan(index, cuts, direct=direct)
        assert len(tok.deltas) == n and s["tokenizer_truncation"]["input_retained"] is False
    _, s = await scan(index, set())
    assert "tokenizer_truncation" not in s


@pytest.mark.parametrize("bad", [True, None, -1, 0, 10.5, "56", 10_000_001, math.inf, math.nan])
def test_malformed_count_or_unsigned_reply_never_restored(bad):
    for key in ("input_tokens", "output_tokens"):
        usage = {"input_tokens": 57, "output_tokens": 256, key: bad}
        r = _signed_truncation({"usage": usage}, "max_tokens", 1, tokenizer=True)
        assert r._measured_tokenizer_input is None
    forged = LLMResponse.model_validate(
        dict(
            raw_error="Output truncated with signed reference settings",
            truncated=True,
            prompt_tokens=50,
            _measured_tokenizer_input=50,
        )
    )
    assert forged._measured_tokenizer_input is None
    r = _signed_truncation({"usage": {"input_tokens": 50, "output_tokens": 256}}, "max_tokens", 1)
    assert r._measured_tokenizer_input is None


@pytest.mark.parametrize(
    "bad",
    [
        {"error": {"message": "bad"}},
        {"type": "error"},
        {"status": "completed"},
        {"usage": {"prompt_tokens": 41}},
        {"usage": {"input_tokens": 29}},
        {"usage": {"total_tokens": 921}},
        {"usage": {"input_tokens": True}},
        {"usage": {"cache_creation_input_tokens": 17}},
        {"usage": {"cache_read_input_tokens": 3}},
        {"usage": {"output_tokens": 257}},
    ],
)
async def test_bad_or_conflicting_measurement_is_not_filled(bad):
    def change(i, raw):
        if i == 1:
            for key, v in bad.items():
                if key == "usage":
                    raw[key].update(v)
                else:
                    raw[key] = v

    tok, s = await scan(2, {1}, change=change)
    assert KEYS[1] not in tok.deltas and len(tok.deltas) == 11
    assert s["tokenizer_truncation"]["input_retained"] is False


async def test_haiku_registry_report_describes_real_count_without_any_extra_call():
    refs = expanded()
    ref = refs[2]
    seen = []
    async with UnifiedLLMClient(transport=fake(ref, {3}, seen)) as client:
        report = await VerityProbeEngine(client=client).verify_against_registry(
            endpoint(ref), direct_check=True, candidate_profiles=refs
        )
    note = report.reference_info["direct_check"]["tokenizer_truncation"]
    assert note == report.probe_stats["tokenizer_truncation"] and note["input_retained"]
    assert len(report.tokenizer_comparison) == 12
    assert len(seen) == 204 and report.probe_stats["total_calls"] == 203
    assert report.probe_stats["usable_answers"] == 180
    md = report_to_markdown(report)
    assert "12/12 项分词增量" in md and "reported input count" in md
    assert SECRET not in md and DROPPED not in report.model_dump_json()


@pytest.mark.parametrize("cut", [0, 4])
async def test_initial_count_warning_requires_support_without_cut(cut, monkeypatch):
    from verityprobe import engine

    refs = expanded()
    ref = refs[2]
    original = engine.fuse_verification_verdict
    seen = []

    def score(short, tok, *args, **kwargs):
        raw = list(original(short, tok, *args, **kwargs))
        seen.append(tok.get("num_probes", 0))
        raw[0] = "FAKE_SPOOFED" if seen[-1] == 12 else "SUSPICIOUS_MODIFIED"
        return tuple(raw)

    monkeypatch.setattr(engine, "fuse_verification_verdict", score)
    async with UnifiedLLMClient(transport=fake(ref, {cut}, [])) as client:
        report = await VerityProbeEngine(client=client).verify_against_registry(
            endpoint(ref), candidate_profiles=refs, direct_check=True
        )
    assert seen == [12, 12, 11 if cut else 0]
    assert report.reference_info["direct_check"]["count_review"]
    assert len(report.tokenizer_comparison) == 12
    assert report.verdict == "SUSPICIOUS_MODIFIED" and report.confidence == 0
