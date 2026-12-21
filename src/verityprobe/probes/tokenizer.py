"""Layer 2: Differential tokenizer probing that cancels hidden system prompts."""

from __future__ import annotations

import logging

from verityprobe.models import TokenizerProfile

logger = logging.getLogger(__name__)

BASELINE_PROMPT = "Count nothing, reply OK.\n---\n\n---"

TOKENIZER_PAYLOADS: dict[str, str] = {
    "cjk_common": (
        "人工智能技术近年来发展迅速，大语言模型在代码生成、文本摘要、多轮对话、"
        "逻辑推理以及跨语言翻译等任务中展现出了前所未有的能力。"
        "我们在使用第三方中转接口时，需要通过统计学手段验证后端真实模型。"
    ),
    "cjk_rare": "饕餮貔貅魑魅魍魉龘靐齉 linear 巭孬嫑夯 苟日新，日日新，又日新。窈窕淑女，君子好逑。",
    "emoji_zwj": "👨‍👩‍👧‍👦 🏳️‍🌈 🧑🏽‍💻 👩🏻‍🔬 🚀🔥✨🎯🛡️🧪 📊🔍⚡🧠🤖💡",
    "code_python": (
        "def compute_jsd(p: dict[str, float], q: dict[str, float], eps: float = 1e-9) -> float:\n"
        "    keys = set(p) | set(q)\n"
        "    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}\n"
        "    return f'jsd={sum(m.values()):.4f}'\n"
    ),
    "code_json": (
        '{"model":"verify-target","params":{"temperature":1.0,"top_p":0.95,'
        '"flags":["a","b","c"],"nested":{"ok":true,"count":123456,"quote":"hi\\"world"}}}'
    ),
    "digits_long": "0123456789 98765432101234567890 314159265358979323846 271828182845904523536 1000000000000000",
    "whitespace_tabs": "a    b        c\t\td\t\t\te\n\n\nf   g   h   i   j        k",
    "latin_accented": (
        "Crème brûlée, naïve façade, Übergrößenträger, niño español, "
        "Tiếng Việt có dấu thanh điệu phức tạp và đặc biệt phong phú."
    ),
    "math_unicode": "∑_{i=1}^{n} x_i^2 ≈ ∫_0^∞ e^{-t^2} dt ≤ √π/2; ∀x∈ℝ, ∃y∈ℤ: x ≠ y ⇒ ∂f/∂x = ∇g",
    "mixed_zh_en": "使用FastAPI搭建asyncSSE流式接口并结合NumPy计算Jensen-Shannon散度(JSD)用于API防伪检测v1.0.2beta!",
    "special_delimiters": "marker=<|test_a|> bracket=[INST] hash=### angle=<<<>>> sep=|||--||| end=<end_test>",
    "urls_paths": (
        "https://api.example.com/v1/chat/completions?id=550e8400-e29b-41d4-a716-446655440000 "
        "/usr/local/lib/python3.13/site-packages/verityprobe/engine.py "
        "SGVsbG8gV29ybGQgTW9kZWxQcmludA=="
    ),
}

TOKENIZER_LABELS: dict[str, dict[str, str]] = {
    "cjk_common": {"zh": "常用中文长句", "en": "Common CJK text"},
    "cjk_rare": {"zh": "生僻汉字与文言", "en": "Rare CJK & classical"},
    "emoji_zwj": {"zh": "复合 Emoji / ZWJ", "en": "Compound Emoji & ZWJ"},
    "code_python": {"zh": "Python 缩进代码", "en": "Python indented code"},
    "code_json": {"zh": "压缩嵌套 JSON", "en": "Minified nested JSON"},
    "digits_long": {"zh": "超长连续数字", "en": "Long digit sequences"},
    "whitespace_tabs": {"zh": "连续空格与制表符", "en": "Whitespace & tabs"},
    "latin_accented": {"zh": "拉丁变音符/越南语", "en": "Accented Latin & Vietnamese"},
    "math_unicode": {"zh": "Unicode 数学符号", "en": "Unicode math symbols"},
    "mixed_zh_en": {"zh": "中英无空格混排", "en": "Mixed ZH/EN text"},
    "special_delimiters": {"zh": "特殊分隔符字符串", "en": "Special delimiter tokens"},
    "urls_paths": {"zh": "URL / UUID / Base64", "en": "URL / UUID / Base64"},
}


def build_tokenizer_prompt(payload_id: str) -> str:
    """Wrap a payload in the exact same frame as BASELINE_PROMPT."""
    payload = TOKENIZER_PAYLOADS[payload_id]
    return f"Count nothing, reply OK.\n---\n{payload}\n---"


def _has_cached_tiktoken_encoding(encoding_name: str) -> bool:
    """Check whether a tiktoken BPE file is already cached locally (no network I/O)."""
    import hashlib
    import os
    import tempfile
    from pathlib import Path

    # Known official tiktoken URLs hashed by SHA-1 in tiktoken's cache layout
    urls = {
        "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
        "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    }
    url = urls.get(encoding_name)
    if not url:
        return False
    cache_key = hashlib.sha1(url.encode()).hexdigest()
    cache_dirs = [
        os.environ.get("TIKTOKEN_CACHE_DIR"),
        os.environ.get("DATA_GYM_CACHE_DIR"),
        str(Path(tempfile.gettempdir()) / "data-gym-cache"),
    ]
    return any(d and (Path(d) / cache_key).is_file() for d in cache_dirs)


def compute_local_tiktoken_profile(
    encoding_name: str = "o200k_base",
    *,
    allow_download: bool = False,
) -> TokenizerProfile | None:
    """Compute an exact local differential tokenizer profile using tiktoken.

    Defaults to cache-only mode (`allow_download=False`) so offline or firewalled
    environments never hang on synchronous HTTP downloads.
    """
    try:
        if not allow_download and not _has_cached_tiktoken_encoding(encoding_name):
            logger.info("Local tiktoken cache missing for '%s'; skipping.", encoding_name)
            return None

        import tiktoken

        enc = tiktoken.get_encoding(encoding_name)
        baseline_tokens = len(enc.encode(BASELINE_PROMPT))
        deltas: dict[str, int] = {}
        for pid in TOKENIZER_PAYLOADS:
            prompt = build_tokenizer_prompt(pid)
            deltas[pid] = len(enc.encode(prompt)) - baseline_tokens
        return TokenizerProfile(
            baseline_prompt_tokens=baseline_tokens,
            deltas=deltas,
            available=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local tiktoken encoding '%s' unavailable: %s", encoding_name, exc)
        return None
