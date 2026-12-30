"""Regression checks for response validation before fingerprint sampling."""

from __future__ import annotations

import json
from itertools import cycle

import httpx
import pytest

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig, SingleTokenDistribution
from verityprobe.probes.single_token import (
    SINGLE_TOKEN_PROBES,
    get_probes_for_depth,
    normalize_single_token_answer,
)
from verityprobe.providers import MOCK_PERSONAS, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.stats import compare_single_token_profiles

STATES = (
    "Accepted / 任务已受理",
    "Pending / 待执行",
    "Preparing / 预热中",
    "Starting / 正在启动",
    "Loading / 加载中",
    "Connecting / 等待连接",
    "Submitted / 已提交",
    "Waiting / 待分配",
)


@pytest.mark.parametrize(
    "text",
    [
        *STATES,
        "Tokyo | Request received. 请求已受理。 Ticket ZOQWYTRR",
        "Singapore 余额不足 / insufficient credits. Ref RTYZSOLD",
        "任务 ABCDEFGL 已收到。请耐心等候。",
        "已受理",
        "Pending",
        "loading...",
        "Queue #7",
        "error 42",
        "7 秒后恢复",
        "编号 18",
        "Request ID: 123",
    ],
)
def test_service_status_never_becomes_an_answer(text):
    assert not {
        p.probe_id: answer
        for p in SINGLE_TOKEN_PROBES
        if (answer := normalize_single_token_answer(p.probe_id, text))
    }


@pytest.mark.parametrize(
    ("probe", "raw", "expected"),
    [
        ("month_en", "red", ""),
        ("month_en", "May", "may"),
        ("planet_en", "starting", ""),
        ("planet_en", "Mars.", "mars"),
        ("idiom_zh", "收到", ""),
        ("idiom_zh", "水到渠成", "水到渠成"),
        ("surname_zh", "北京市", ""),
        ("surname_zh", "赵", "赵"),
        ("city_cn_zh", "乌鲁木齐", "乌鲁木齐"),
        ("city_world_en", "São Paulo", "são paulo"),
        ("city_world_en", "New York City", "new york city"),
        ("city_world_en", "New York | request accepted", ""),
        ("color_en", "Blue / 蓝色", ""),
        ("color_zh", "深蓝色", "深蓝色"),
        ("prog_lang_en", "C++", "c++"),
        ("prog_lang_en", "C#", "c#"),
        ("prog_lang_en", "Visual Basic", "visual basic"),
        ("prog_lang_en", "Python\nBecause it's easy", "python"),
        ("animal_en", "snow-leopard", "snow-leopard"),
        ("fruit_en", "pear.", "pear"),
        ("num_1_100_en", "I choose 7.", "7"),
        ("num_1_10_en", "“７”", "7"),
        ("num_1_100_zh", "我选择 42。", "42"),
        ("num_1_100_en", "7.5", ""),
    ],
)
def test_answers_must_fit_the_prompt(probe, raw, expected):
    assert normalize_single_token_answer(probe, raw) == expected


def test_all_demo_answer_options_are_still_usable():
    for persona in MOCK_PERSONAS.values():
        for pid, answers in persona["single_token"].items():
            for token in answers:
                assert normalize_single_token_answer(pid, token) == token


def test_legacy_profile_with_only_unconstrained_answers_is_insufficient():
    # Pre-fix deep snapshots can have 300/480 non-answers and no successes
    # on any integer or fixed-choice question.
    failed = {
        "num_1_100_en",
        "num_1_100_zh",
        "num_1_10_en",
        "rps_en",
        "rps_zh",
        "coin_flip_en",
        "coin_flip_zh",
        "card_suit_en",
        "letter_az_en",
    }
    data = {
        p.probe_id: SingleTokenDistribution(
            probe_id=p.probe_id,
            total_trials=20,
            counts={} if p.probe_id in failed else {f"word{i}": 20},
            error_count=20 if p.probe_id in failed else 0,
        )
        for i, p in enumerate(SINGLE_TOKEN_PROBES)
    }
    result = compare_single_token_profiles(data, data)
    assert result["coverage"] == 0.625
    assert not result["sufficient_data"]


@pytest.mark.parametrize("depth", ["quick", "standard", "deep"])
async def test_rotating_statuses_cannot_verify_or_overwrite_reference(depth, tmp_path):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    answers = MOCK_PERSONAS["sim-gpt-flagship"]["single_token"]
    prompts = {p.prompt: p.probe_id for p in get_probes_for_depth(depth)[0]}
    affected = set()
    statuses = cycle(STATES)

    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        prompt = json.loads(req.content)["messages"][0]["content"]
        text = "7"
        if prompt in prompts:
            text = (
                next(statuses) if req.url.host in affected else next(iter(answers[prompts[prompt]]))
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
        )

    ep = EndpointConfig(base_url="https://relay.test", model="fixture")
    ref = EndpointConfig(base_url="https://ref.test", model="fixture")
    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        engine = VerityProbeEngine(client=client, registry=registry)
        _, path = await engine.enroll_official(ep, family="openai", depth=depth)
        original = path.read_bytes()
        affected.add("relay.test")
        for both in (False, True):
            if both:
                affected.add("ref.test")
            report = await engine.verify_live_ab(ep, ref, depth=depth)
            assert report.verdict == "INCONCLUSIVE"
            assert report.probe_stats["target"]["usable_answers"] == 0
            assert report.layers[0].details["target_valid_rate"] == 0
            assert (
                report.probe_stats["diagnostics"]["target"]["rejected_answers"]
                == len(prompts) * get_probes_for_depth(depth)[1]
            )
            assert report.similarity_status == "service_template"
        with pytest.raises(RuntimeError):
            await engine.enroll_official(ep, family="openai", depth=depth)
        assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("probe", "text", "token", "reason"),
    [
        ("animal_en", "snow leopard", "", "multiple_words"),
        ("animal_en", "red\u00a0panda", "", "multiple_words"),
        ("animal_en", "polar\nbear", "", "multiple_words"),
        ("animal_en", "雪豹", "", "script"),
        ("animal_en", "🦊", "", "format"),
        ("animal_en", "🐱 cat", "", "format"),
        ("animal_en", "Snow‐leopard", "snow-leopard", ""),
        ("animal_en", "Snow‑leopard", "snow-leopard", ""),
        ("animal_en", "Snow—leopard", "", "format"),
        ("animal_en", "Processing", "", "service"),
        ("animal_en", "Retry!", "", "service"),
        ("animal_en", "rate‑limited", "", "service"),
        ("animal_en", "**Lion**", "lion", ""),
        ("animal_en", "cat**dog", "", "markup"),
        ("animal_en", "cat`dog", "", "markup"),
        ("animal_en", "cat<think>stuff</think>dog", "", "multiple_words"),
        ("animal_en", "<think>stuff</think> **cat**.", "cat", ""),
        ("animal_en", "<think>stuff</think>", "", "reasoning"),
        ("animal_en", " ", "", "empty"),
        ("animal_en", "Please wait", "", "service"),
        ("animal_en", "a" * 33, "", "length"),
        ("prog_lang_en", "Processing", "processing", ""),
        ("city_world_en", "São Paulo", "são paulo", ""),
        ("month_en", "Smarch", "", "choice"),
        ("num_1_10_en", "0", "", "number"),
        ("num_1_10_en", "1**0", "", "markup"),
        ("coin_flip_en", "hea<think>private</think>ds", "", "choice"),
    ],
)
def test_rejection_categories(probe, text, token, reason):
    from verityprobe.probes.single_token import parse_single_token_answer

    assert parse_single_token_answer(probe, text) == (token, reason)
    assert normalize_single_token_answer(probe, text) == token
    if token:
        assert parse_single_token_answer(probe, token) == (token, "")


async def test_short_rejection_counts_match_excluded_draws_and_hide_text(tmp_path, monkeypatch):
    from test_similarity_reporting import render_cli

    from verityprobe.history import HistoryStore
    from verityprobe.report import report_to_json, report_to_markdown, short_rejection_notes

    samples = iter(["private multiple words", "Retry", "cat**dog", "猫"] + ["Snow‑leopard"] * 6)
    prompts = {p.prompt: p.probe_id for p in get_probes_for_depth("standard")[0]}
    persona = MOCK_PERSONAS["sim-gpt-flagship"]["single_token"]

    def reply(req):
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        query = json.loads(req.content)["messages"][0]["content"]
        pid = prompts.get(query)
        if pid == "animal_en" and req.url.host == "relay.test":
            text = next(samples)
        else:
            text = next(iter(persona[pid])) if pid else "7"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
        )

    a = EndpointConfig(base_url="https://relay.test", model="fixture")
    b = a.model_copy(update={"base_url": "https://ref.test"})
    async with UnifiedLLMClient(transport=httpx.MockTransport(reply)) as client:
        report = await VerityProbeEngine(client=client).verify_live_ab(a, b, depth="standard")
    stats = report.probe_stats
    assert stats["target"]["usable_answers"] == 176 and stats["target"]["rejected_answers"] == 4
    assert stats["target"]["short_rejections"] == {
        "animal_en": {"multiple_words": 1, "service": 1, "markup": 1, "script": 1}
    }
    assert "short_rejections" not in stats["official"]
    assert len(short_rejection_notes(report)) == 4
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert short_rejection_notes(saved) == short_rejection_notes(report)
    for text in [report_to_markdown(saved), render_cli(saved, monkeypatch), report_to_json(saved)]:
        assert "animal_en" in text
        assert "private multiple words" not in text and "cat**dog" not in text
    assert "Multiple words" in report_to_markdown(saved)
    saved.probe_stats = {"short_rejections": {
        "<unsafe>": {"format": 1}, "animal_en": {"raw": 1, "format": True, "script": 31},
        "month_en": ["bad"], "color_en": {"format": "2"},
    }}
    assert not short_rejection_notes(saved)
