"""End-to-end async engine tests using deterministic MockLLMBackend."""

from __future__ import annotations

import json
from pathlib import Path

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import EndpointConfig
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry


def _make_engine(tmp_path: Path) -> VerityProbeEngine:
    reg = FingerprintRegistry(
        official_dir=tmp_path / "official",
        user_dir=tmp_path / "user",
    )
    client = UnifiedLLMClient(mock_backend=MockLLMBackend(seed=2026))
    return VerityProbeEngine(registry=reg, client=client, concurrency=16)


async def test_enroll_and_verify_genuine_no_secrets(tmp_path: Path):
    engine = _make_engine(tmp_path)
    secret_key = "sk-SUPER-SECRET-OFFICIAL-KEY-1234567890"
    off_ep = EndpointConfig(
        base_url="mock://official-gpt",
        api_key=secret_key,
        model="sim-gpt-flagship",
        provider="mock",
    )
    profile, saved_path = await engine.enroll_official(off_ep, family="openai", depth="standard")
    assert saved_path.is_file()
    raw_json = saved_path.read_text(encoding="utf-8")
    assert secret_key not in raw_json
    assert "api_key" not in raw_json.lower()
    assert profile.self_jsd_baseline["mean"] >= 0.0
    assert json.loads(raw_json)["content_sha256"]

    # Verify genuine relay with +38 hidden system prompt overhead still passes!
    relay_ep = EndpointConfig(
        base_url="mock://genuine-relay-gpt",
        api_key="sk-relay-xyz",
        model="sim-gpt-flagship",
        provider="mock",
    )
    report = await engine.verify_against_registry(relay_ep, depth="standard")
    assert report.verdict == "VERIFIED_GENUINE"
    assert report.confidence >= 80.0
    assert secret_key not in json.dumps(report.model_dump())


async def test_spoofed_gpt_as_deepseek_caught_and_attributed(tmp_path: Path):
    engine = _make_engine(tmp_path)
    # Use demo helper which enrolls all 7 synthetic personas in memory (never on disk)
    report = await engine.run_demo(scenario="gpt_as_deepseek", depth="standard")
    assert report.mode == "demo"
    assert report.verdict == "FAKE_SPOOFED"
    assert report.confidence >= 88.0
    assert report.closest_families[0]["family"] == "deepseek"
    assert report.closest_models[0].model_id == "sim-deepseek-v3"


async def test_spoofed_claude_as_kimi_caught_and_attributed(tmp_path: Path):
    engine = _make_engine(tmp_path)
    report = await engine.run_demo(scenario="claude_as_kimi", depth="standard")
    assert report.verdict == "FAKE_SPOOFED"
    assert report.closest_families[0]["family"] == "kimi"
    assert report.closest_models[0].model_id == "sim-kimi-k2"
    assert any("chatcmpl-kimi" in flag for flag in report.red_flags)


async def test_unlisted_but_callable_reference_uses_measured_differences(tmp_path: Path):
    engine = _make_engine(tmp_path)
    target_ep = EndpointConfig(
        base_url="mock://spoof-gpt-as-deepseek",
        api_key="sk-relay",
        model="gpt-6.2-sol",  # Absent from the mock catalog.
        provider="mock",
    )
    off_ep = EndpointConfig(
        base_url="mock://official-gpt",
        api_key="sk-official",
        model="gpt-6.2-sol",
        provider="mock",
    )
    report = await engine.verify_live_ab(target_ep, off_ep, depth="quick")
    assert report.verdict == "FAKE_SPOOFED"
    assert report.reference_info["listed_for_account"] is False
    assert report.reference_info["type"] == "live_official"
    assert report.probe_stats["official"]["total_calls"] > 0
    assert {layer.name for layer in report.layers if layer.status == "fail"} >= {"single_token", "tokenizer"}
    assert any("未列出" in f for f in report.red_flags)


async def test_live_ab_duel_genuine_and_spoof(tmp_path: Path):
    engine = _make_engine(tmp_path)
    off_ep = EndpointConfig(
        base_url="mock://official-gpt",
        api_key="sk-official",
        model="sim-gpt-flagship",
        provider="mock",
    )
    genuine_relay = EndpointConfig(
        base_url="mock://genuine-relay-gpt",
        api_key="sk-relay",
        model="sim-gpt-flagship",
        provider="mock",
    )
    gen_report = await engine.verify_live_ab(genuine_relay, off_ep, depth="standard")
    assert gen_report.verdict == "VERIFIED_GENUINE"

    spoof_relay = EndpointConfig(
        base_url="mock://spoof-gpt-as-deepseek",
        api_key="sk-relay",
        model="sim-gpt-flagship",
        provider="mock",
    )
    spoof_report = await engine.verify_live_ab(spoof_relay, off_ep, depth="standard")
    assert spoof_report.verdict == "FAKE_SPOOFED"
