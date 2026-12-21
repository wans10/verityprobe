"""Tests for single-token normalization, tokenizer probing, and stylometry."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from verityprobe.models import EndpointConfig, LLMResponse
from verityprobe.probes.behavioral import extract_protocol_dna, extract_stylometry_features
from verityprobe.probes.single_token import get_probes_for_depth, normalize_single_token_answer
from verityprobe.probes.tokenizer import (
    BASELINE_PROMPT,
    TOKENIZER_PAYLOADS,
    build_tokenizer_prompt,
    compute_local_tiktoken_profile,
)
from verityprobe.providers import MockLLMBackend


@pytest.mark.parametrize(
    ("probe_id", "raw", "expected"),
    [
        ("num_1_100_en", "  **42.** ", "42"),
        ("num_1_100_en", "<think>hmm maybe 73</think>\n42", "42"),
        ("num_1_100_zh", "我选择 88。", "88"),
        ("color_en", "`Blue`!", "blue"),
        ("surname_zh", "“王”", "王"),
        ("city_cn_zh", "上海。", "上海"),
        ("prog_lang_en", "Python\nBecause it's easy", "python"),
        ("coin_flip_en", "", ""),
    ],
)
def test_normalize_single_token_answer(probe_id: str, raw: str, expected: str):
    assert normalize_single_token_answer(probe_id, raw) == expected


def test_depth_presets():
    q_probes, q_trials = get_probes_for_depth("quick")
    s_probes, s_trials = get_probes_for_depth("standard")
    d_probes, d_trials = get_probes_for_depth("deep")
    assert len(q_probes) * q_trials == 50
    assert len(s_probes) * s_trials == 180
    assert len(d_probes) * d_trials == 480


@pytest.mark.asyncio
async def test_differential_tokenizer_cancels_hidden_system_prompt():
    backend = MockLLMBackend()
    official = EndpointConfig(base_url="mock://official-gpt", model="sim-gpt-flagship", provider="mock")
    injected = EndpointConfig(base_url="mock://injected-system-prompt-gpt", model="sim-gpt-flagship", provider="mock")

    off_base = (await backend.complete(official, BASELINE_PROMPT, probe_kind="tokenizer")).prompt_tokens
    inj_base = (await backend.complete(injected, BASELINE_PROMPT, probe_kind="tokenizer")).prompt_tokens
    assert off_base is not None and inj_base is not None
    assert inj_base - off_base == 120  # Hidden system prompt overhead!

    # Differential deltas must be 100% identical despite +120 injected tokens
    for pid in TOKENIZER_PAYLOADS:
        prompt = build_tokenizer_prompt(pid)
        off_delta = (await backend.complete(official, prompt, probe_id=pid, probe_kind="tokenizer")).prompt_tokens - off_base
        inj_delta = (await backend.complete(injected, prompt, probe_id=pid, probe_kind="tokenizer")).prompt_tokens - inj_base
        assert off_delta == inj_delta


def test_local_tiktoken_handles_offline_gracefully():
    with patch("tiktoken.get_encoding", side_effect=RuntimeError("offline")):
        assert compute_local_tiktoken_profile("o200k_base") is None


def test_stylometry_features_deterministic_and_bounded():
    outputs = {
        "zh_explain": "### 什么是 HTTPS？\n\n- **加密**\n- 验身份\n\n简单来说，很安全！",
        "code_func": "```python\ndef foo():\n    \"\"\"doc\"\"\"\n    return True\n```",
        "math_solve": "1. $x = 5$\n2. $y = 21$",
    }
    f1 = extract_stylometry_features(outputs)
    f2 = extract_stylometry_features(outputs)
    assert f1 == f2
    assert len(f1) >= 15
    assert all(0.0 <= v <= 1.5 for v in f1.values())


def test_protocol_dna_flags_claude_with_chatcmpl_and_missing_model():
    responses = [
        LLMResponse(text="hi", response_id="chatcmpl-123", echoed_model="claude-opus-5.5", latency_ms=100),
    ]
    dna = extract_protocol_dna(responses, claimed_model="claude-opus-5.5", official_models_set={"claude-opus-4-1"})
    assert dna.official_model_exists is False
    assert any("chatcmpl-" in flag for flag in dna.red_flags)
    assert any("不存在" in flag for flag in dna.red_flags)
