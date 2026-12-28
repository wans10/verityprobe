"""Synthetic, offline replay of standard scans with incompatible reasoning settings."""

from __future__ import annotations

import json
import random
import re
from fractions import Fraction
from itertools import combinations

import pytest
from test_answer_review import query
from test_pair_id import offline
from test_release_three import expanded
from test_review_panel import fixture, pin

from verityprobe import engine
from verityprobe import review_panel as panel
from verityprobe import settings_review as review
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, TokenizerProfile
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.report import report_to_json, report_to_markdown


def metered():
    return {
        **fixture(),
        "format": panel.METERED_FORMAT,
        "deltas": {
            name: {key: 200 + (i * 13 + 19 * j) % 37 for i, key in enumerate(TOKENIZER_PAYLOADS)}
            for j, name in enumerate(panel.MEMBERS)
        },
    }


def profile():
    q = query()
    q.provider = "openai_compat"
    q.sampling_settings = {
        "api_mode": "chat_completions",
        "min_tokens_single": 128,
        "token_param": "max_tokens",
        "reasoning_effort": None,
        "supports_temperature": False,
    }
    q.tokenizer = TokenizerProfile(
        available=True, baseline_prompt_tokens=9, deltas=metered()["deltas"][panel.MEMBERS[0]]
    )
    return q


async def scan(monkeypatch, q, *, model="gemini-4-hydrogen", stats=None, refs=None):
    ep = EndpointConfig(
        base_url="https://gateway.invalid",
        provider="openai_compat",
        model=q.model_id,
        api_mode="chat_completions",
    )
    client = offline(monkeypatch, q)
    collect = client.collect_fingerprint

    async def load(ep, **kw):
        fp, d = await collect(ep, **kw)
        d["within_scan"]["available"] = True
        return fp, {**d, **(stats or {})}

    monkeypatch.setattr(client, "collect_fingerprint", load)
    return await client.verify_against_registry(
        ep, claimed_model=model, candidate_profiles=refs if refs is not None else expanded()
    )


@pytest.mark.parametrize(
    "model", [p.model_id for p in expanded() if p.family in ("google", "openai")]
)
async def test_prioritized_but_unscored(tmp_path, monkeypatch, model):
    q = profile()
    path = pin(tmp_path, monkeypatch, metered())
    result = await scan(monkeypatch, q, model=model)
    assert result.verdict == "INCONCLUSIVE" and result.similarity_status == "sampling_mismatch"
    assert result.reference_info["settings_review"]["reason"] == "priority"
    assert result.composite_similarity is None and result.confidence == 0
    assert result.identification.model_id is None and result.identification.level == "unknown"
    assert result.probe_stats["total_calls"] == 203
    assert result.claimed_model == q.model_id and result.reference_info["model_id"] == model
    assert "answer_review" not in result.reference_info
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(result)
    saved = history.get_report(result.report_id)
    assert saved.reference_info == result.reference_info
    text = report_to_json(saved) + report_to_markdown(saved)
    assert "优先复测" in text and "low" in text
    assert all(s not in text for s in [str(path), *panel.MEMBERS])
    assert not re.search(r"~[a-f0-9]{64}", text)
    monkeypatch.setattr(engine, "attach_settings_review", lambda *_: None)
    old = await scan(monkeypatch, q, model=model)
    for attr in (
        "verdict",
        "confidence",
        "similarity_status",
        "composite_similarity",
        "layers",
        "red_flags",
        "identification",
        "closest_models",
        "closest_families",
    ):
        assert getattr(old, attr) == getattr(result, attr)


@pytest.mark.parametrize(
    "kind",
    [
        "bad_pin",
        "swap",
        "disabled",
        "old",
        "unknown",
        "missing",
        "shift",
        "charge",
        "template",
        "limited",
        "drift",
        "timeout",
        "malformed",
        "truncated",
        "one_changed",
        "missing_counts",
        "jitter",
        "older",
        "partial",
        "tamper",
        "high",
        "no_settings",
        "unknown_name",
        "same",
        "claim_meter",
        "one_group",
    ],
)
async def test_settings_vetoes(tmp_path, monkeypatch, kind):
    doc = metered()
    q = profile()
    stats = {}
    refs = expanded()
    model = "gemini-4-carbon"
    if kind == "old":
        doc = fixture()
    if kind == "swap":
        a, b = panel.MEMBERS[:2]
        doc["deltas"][a], doc["deltas"][b] = doc["deltas"][b], doc["deltas"][a]
    f = pin(tmp_path, monkeypatch, doc)
    if kind == "bad_pin":
        f.write_bytes(b"invalid")
    if kind == "disabled":
        monkeypatch.delenv("VERITYPROBE_REVIEW_PANEL")
        monkeypatch.delenv("VERITYPROBE_REVIEW_SHA256")
    if kind == "unknown":
        q.tokenizer.deltas["digits_long"] += 1
    if kind == "missing":
        q.single_token.popitem()
    if kind == "shift":
        q.tokenizer.deltas = {k: v + 54 for k, v in refs[4].tokenizer.deltas.items()}
    if kind == "charge":
        q.tokenizer.deltas = {k: 2 * v + 19 for k, v in refs[4].tokenizer.deltas.items()}
    if kind == "template":
        q.protocol_dna.constant_template_suspect = True
    if kind == "limited":
        q.stylometry.checks = {}
    if kind == "drift":
        stats["within_scan"] = {"available": True, "suspect": True}
    if kind == "timeout":
        stats["error_count"] = 1
    if kind == "malformed":
        stats["within_scan"] = {"available": False, "suspect": False}
    if kind == "truncated":
        stats["tokenizer_truncation"] = {"probes": ["digits_long"]}
    if kind == "one_changed":
        q.tokenizer.deltas.popitem()
    if kind == "missing_counts":
        q.tokenizer = TokenizerProfile()
    if kind == "jitter":
        next(iter(q.single_token.values())).prompt_token_variants = [7, 8]
    if kind == "older":
        refs = refs[:6]
    if kind == "partial":
        refs.pop()
    if kind == "tamper":
        refs[1].model_id = "modified"
    if kind == "high":
        q.sampling_settings["reasoning_effort"] = "high"
    if kind == "no_settings":
        q.sampling_settings.pop("reasoning_effort")
    if kind == "unknown_name":
        model = "unknown"
    if kind == "same":
        q.sampling_settings = refs[4].sampling_settings.copy()
    if kind == "claim_meter":
        q.tokenizer = refs[4].tokenizer
    if kind == "one_group":
        from verityprobe.prompt_shift import CHOICES

        for key in CHOICES:
            q.single_token[key].counts = {next(iter(q.single_token[key].counts)): 10}
    report = await scan(monkeypatch, q, stats=stats, refs=refs, model=model)
    info = report.reference_info.get("settings_review", {})
    assert info.get("reason") != "priority" and info.get("corroboration") != "supported"
    assert "优先复测" not in report.summary_zh
    text = report_to_markdown(report)
    if info.get("reason") == "unconfirmed":
        assert "来源未确认" in text and "12 份签名参考均有差异" in text
        assert "The source is unconfirmed" in text and "优先复测" not in text
    else:
        assert "12 份签名参考均有差异" not in text
    if kind in ("swap", "disabled", "bad_pin", "old", "unknown"):
        assert (
            info["corroboration"]
            == {
                "swap": "no_support",
                "disabled": "disabled",
                "bad_pin": "unavailable",
                "old": "unmetered",
                "unknown": "no_support",
            }[kind]
        )


@pytest.mark.parametrize(
    "change",
    ["extra", "missing", "duplicate", "bool", "float", "single", "large", "negative", "raw", "v1"],
)
def test_invalid_meter_file(change):
    import hashlib

    d = metered()
    a, b = panel.MEMBERS[:2]
    meters = d["deltas"]
    if change == "extra":
        meters["extra"] = meters[a]
    if change == "missing":
        meters[a].popitem()
    if change == "duplicate":
        meters[b] = meters[a]
    if change == "v1":
        d["format"] = panel.FORMAT
    if change == "single":
        meters[a] = dict.fromkeys(TOKENIZER_PAYLOADS, 7)
    bad = {"bool": True, "float": 123.0, "large": 10000001, "negative": -1, "raw": "word"}
    if change in bad:
        meters[a]["digits_long"] = bad[change]
    data = json.dumps(d).encode()
    with pytest.raises(ValueError):
        panel._decode(data, hashlib.sha256(data).hexdigest())


def brute(points):
    # Independent interval intersection over all 66 possible exclusions.
    for subset in combinations(sorted(points), 10):
        lower = Fraction(0)
        upper = None
        for (a, b), (x, y) in combinations(subset, 2):
            if a == x:
                if abs(y - b) > 2:
                    break
                continue
            lower = max(lower, Fraction(y - b - 2, x - a))
            value = Fraction(y - b + 2, x - a)
            upper = value if upper is None else min(value, upper)
            if lower > upper:
                break
        else:
            return True
    return False


def test_affine_veto_against_all_subsets():
    rng = random.Random(20261229)
    for i in range(360):
        x = [rng.randint(4, 110) for _ in range(12)]
        y = [v * 3 // 2 + 7 + rng.randint(-1, 1) for v in x]
        for j in rng.sample(range(12), i % 7):
            y[j] = rng.randint(1, 160)
        expected = brute(list(zip(x, y, strict=True)))
        assert review._consistent_framing(dict(enumerate(x)), dict(enumerate(y))) == expected


@pytest.mark.parametrize(
    "model", ["gpt-6-luna", "gpt-6.3-astra", "gemini-4-hydrogen", "gemini-4-carbon"]
)
async def test_wire_settings_and_no_silent_retry(monkeypatch, tmp_path, model):
    """A rejected low setting can be negotiated in ordinary mode, never in pinned mode."""
    from collections import Counter

    import httpx
    from test_answer_review import ANSWERS
    from test_reference_controls import PROMPTS

    from verityprobe.probes.tokenizer import build_tokenizer_prompt
    from verityprobe.providers import UnifiedLLMClient

    data = metered()
    pin(tmp_path, monkeypatch, data)
    deltas = {build_tokenizer_prompt(k): v for k, v in data["deltas"][panel.MEMBERS[0]].items()}
    gemini = model.startswith("gemini")
    ep = EndpointConfig(
        base_url="https://gateway.invalid",
        model=model,
        provider="gemini" if gemini else "openai",
        api_key="dummy-only",
        api_mode="auto" if gemini else "responses",
    )
    counts = Counter()
    rejected = 0

    def reply(req):
        nonlocal rejected
        assert req.url.host == "gateway.invalid"
        body = json.loads(req.content)
        if gemini:
            assert req.url.path.endswith(":generateContent")
            prompt = body["contents"][0]["parts"][0]["text"]
            low = body["generationConfig"].get("thinkingConfig", {}).get("thinkingLevel") == "low"
        else:
            assert req.url.path.endswith("/responses")
            prompt = body["input"]
            low = body.get("reasoning", {}).get("effort") == "low"
        if low:
            rejected += 1
            return httpx.Response(400, text="thinkingConfig reasoning not supported")
        key = PROMPTS.get(prompt)
        counts[key] += 1
        value = ANSWERS[key][counts[key] % 2] if key else "7"
        x = 17 + deltas.get(prompt, 0)
        return httpx.Response(
            200,
            json={
                "output_text": value,
                "status": "completed",
                "usage": {"input_tokens": x, "output_tokens": 1},
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": value}]}}],
                "usageMetadata": {"promptTokenCount": x, "candidatesTokenCount": 1},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(reply)) as client:
        eng = engine.VerityProbeEngine(client=client)
        r = await eng.verify_against_registry(ep, candidate_profiles=expanded())
        assert sum(counts.values()) == 204 and rejected == int(model != "gpt-6-luna")
        assert r.verdict == "INCONCLUSIVE" and r.composite_similarity is None
        assert r.reference_info["settings_review"]["reason"] == "priority"
        assert "--direct-check" in report_to_markdown(r)
        before = rejected
        strict = await eng.verify_against_registry(
            ep, candidate_profiles=expanded(), direct_check=True
        )
        assert sum(counts.values()) == 204 and rejected == before + 1
        assert strict.similarity_status == "preflight_failed"
        assert "settings_review" not in strict.reference_info
        assert ep.api_key not in report_to_json(r) + report_to_json(strict)


async def test_settings_history_requires_matching_state(monkeypatch, tmp_path):
    from verityprobe.report import settings_note

    pin(tmp_path, monkeypatch, metered())
    r = await scan(monkeypatch, profile())
    data = r.reference_info["settings_review"]
    for k, value in [
        ("corroboration", "disabled"),
        ("reason", "meter"),
        ("protocol", "invalid"),
        ("same_samples", 1),
        ("changes_verdict", True),
        ("reason", ["priority"]),
    ]:
        saved = data[k]
        data[k] = value
        assert not settings_note(r)
        data[k] = saved
    r.reference_info["sampling_mismatch"] = False
    assert not settings_note(r)
