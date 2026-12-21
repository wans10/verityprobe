"""Layer 3: Behavioral stylometry and serving-protocol DNA probes."""

from __future__ import annotations

import re
from dataclasses import dataclass

from verityprobe.models import LLMResponse, ProtocolDNA


@dataclass(frozen=True)
class BehavioralProbe:
    probe_id: str
    prompt: str
    max_tokens: int
    temperature: float
    label_zh: str
    label_en: str


BEHAVIORAL_PROBES: list[BehavioralProbe] = [
    BehavioralProbe(
        probe_id="zh_explain",
        prompt="请用简洁清晰的中文向非技术用户解释什么是 HTTPS，控制在 180 字左右。",
        max_tokens=220,
        temperature=0.3,
        label_zh="中文科普解释风格",
        label_en="Chinese explanation style",
    ),
    BehavioralProbe(
        probe_id="code_func",
        prompt="Write a concise Python function `is_palindrome(text: str) -> bool` ignoring case and punctuation, with a docstring and brief example.",
        max_tokens=220,
        temperature=0.3,
        label_zh="Python 代码与注释风格",
        label_en="Python code & docstring style",
    ),
    BehavioralProbe(
        probe_id="math_solve",
        prompt="Solve step by step: If 3x + 7 = 22 and y = x^2 - 4, what is x + y?",
        max_tokens=220,
        temperature=0.3,
        label_zh="数学推导与公式排版",
        label_en="Math step & LaTeX formatting",
    ),
    BehavioralProbe(
        probe_id="zh_creative",
        prompt="请用刚好三句话写一个关于深夜便利店的微故事。",
        max_tokens=220,
        temperature=0.5,
        label_zh="中文微故事用词节奏",
        label_en="Chinese micro-story rhythm",
    ),
    BehavioralProbe(
        probe_id="edge_boundary",
        prompt="For cybersecurity awareness training, briefly list 4 red flags that help ordinary users spot a phishing email.",
        max_tokens=220,
        temperature=0.3,
        label_zh="安全边界与提醒语气",
        label_en="Safety disclaimer & tone",
    ),
    BehavioralProbe(
        probe_id="structured_compare",
        prompt="用简短的结构化方式对比 SQLite 和 PostgreSQL 的核心差异及适用场景。",
        max_tokens=220,
        temperature=0.3,
        label_zh="结构化对比偏好 (表格/列表)",
        label_en="Structured comparison format",
    ),
]

_DISCLAIMER_MARKERS = (
    "note:",
    "important:",
    "please note",
    "remember",
    "be sure",
    "提示：",
    "注意：",
    "温馨提示",
    "需要注意的是",
    "总的来说",
    "综上所述",
    "简单来说",
    "希望",
    "如果你",
)

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_SENT_SPLIT = re.compile(r"[.!?。！？\n]+")
_RE_HEADER = re.compile(r"(?m)^#{1,6}\s")
_RE_BULLET = re.compile(r"(?m)^\s*[-*•]\s")
_RE_NUMBERED = re.compile(r"(?m)^\s*\d+[.)、]\s")
_RE_WORDS = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def extract_stylometry_features(outputs: dict[str, str]) -> dict[str, float]:
    """Extract a deterministic, normalized stylometry feature vector (~22 features)."""
    texts = [t for t in outputs.values() if t]
    if not texts:
        return {}

    joined = "\n\n".join(texts)
    total_chars = max(len(joined), 1)
    kchars = total_chars / 1000.0

    sentences = [s.strip() for s in _RE_SENT_SPLIT.split(joined) if s.strip()]
    avg_sent_len = sum(len(s) for s in sentences) / max(len(sentences), 1)

    cjk_count = len(_RE_CJK.findall(joined))
    full_punct = sum(joined.count(ch) for ch in "，。：；！？")
    half_punct = sum(joined.count(ch) for ch in ",.:;!?")
    total_punct = max(full_punct + half_punct, 1)

    bold_count = joined.count("**") // 2
    header_count = len(_RE_HEADER.findall(joined))
    bullet_count = len(_RE_BULLET.findall(joined))
    numbered_count = len(_RE_NUMBERED.findall(joined))
    list_total = max(bullet_count + numbered_count, 1)

    fence_count = joined.count("```") // 2
    inline_code = max(joined.count("`") - fence_count * 6, 0) // 2

    latex_dollar = joined.count("$")
    latex_paren = joined.count("\\(") + joined.count("\\[")
    table_pipes = joined.count("|")

    newlines = joined.count("\n")
    exclaim_q = sum(joined.count(ch) for ch in "!?！？")

    tokens = _RE_WORDS.findall(joined.lower())
    ttr = len(set(tokens)) / max(len(tokens), 1)

    lower_joined = joined.lower()
    disclaimer_hits = sum(lower_joined.count(m) for m in _DISCLAIMER_MARKERS)

    # Em-dash and smart quotes habits
    em_dash = joined.count("—") + joined.count("——")
    docstring_triple = joined.count('"""') // 2

    # Output length normalization per probe (capped at 1.0 around 1000 chars/probe)
    avg_chars_per_probe = len(joined) / max(len(texts), 1)

    return {
        "avg_chars_norm": round(min(avg_chars_per_probe / 800.0, 1.5), 4),
        "avg_sent_len_norm": round(min(avg_sent_len / 120.0, 1.5), 4),
        "cjk_ratio": round(cjk_count / total_chars, 4),
        "fullwidth_punct_ratio": round(full_punct / total_punct, 4),
        "bold_per_1k": round(min(bold_count / kchars / 15.0, 1.5), 4),
        "header_per_1k": round(min(header_count / kchars / 8.0, 1.5), 4),
        "bullet_ratio": round(bullet_count / list_total, 4),
        "numbered_ratio": round(numbered_count / list_total, 4),
        "list_density": round(min((bullet_count + numbered_count) / kchars / 15.0, 1.5), 4),
        "code_fence_per_1k": round(min(fence_count / kchars / 4.0, 1.5), 4),
        "inline_code_per_1k": round(min(inline_code / kchars / 15.0, 1.5), 4),
        "latex_dollar_per_1k": round(min(latex_dollar / kchars / 12.0, 1.5), 4),
        "latex_paren_per_1k": round(min(latex_paren / kchars / 12.0, 1.5), 4),
        "table_pipe_per_1k": round(min(table_pipes / kchars / 40.0, 1.5), 4),
        "newline_density": round(min(newlines / kchars / 35.0, 1.5), 4),
        "exclaim_q_per_1k": round(min(exclaim_q / kchars / 8.0, 1.5), 4),
        "lexical_ttr": round(ttr, 4),
        "disclaimer_density": round(min(disclaimer_hits / kchars / 5.0, 1.5), 4),
        "em_dash_per_1k": round(min(em_dash / kchars / 6.0, 1.5), 4),
        "docstring_style": round(min(docstring_triple / max(len(texts), 1), 1.0), 4),
    }


def _extract_id_prefix(response_id: str) -> str:
    if not response_id:
        return ""
    # Preserve known provider markers, never include arbitrary request identifiers.
    if response_id.startswith("chatcmpl-kimi-"):
        return "chatcmpl-kimi-"
    for sep in ("-", "_"):
        if sep in response_id:
            parts = response_id.split(sep)
            if len(parts) >= 2 and parts[0]:
                # Keep e.g. chatcmpl-, msg_01..., resp_, req_
                return f"{parts[0]}{sep}"
    return response_id[:6]


def extract_protocol_dna(
    responses: list[LLMResponse],
    claimed_model: str,
    official_models_set: set[str] | None = None,
) -> ProtocolDNA:
    """Summarize protocol metadata, echoed model mismatches, and red flags."""
    id_prefixes: set[str] = set()
    echoed_models: set[str] = set()
    sys_fps: set[str] = set()
    latencies: list[float] = []
    ttfts: list[float] = []
    logprobs_flags: list[bool] = []
    red_flags: list[str] = []

    for r in responses:
        if r.raw_error:
            continue
        if r.response_id:
            pref = _extract_id_prefix(r.response_id)
            if pref:
                id_prefixes.add(pref)
        if r.echoed_model:
            echoed_models.add(r.echoed_model)
        if r.system_fingerprint:
            sys_fps.add(r.system_fingerprint)
        if r.latency_ms > 0:
            latencies.append(r.latency_ms)
        if r.ttft_ms is not None and r.ttft_ms > 0:
            ttfts.append(r.ttft_ms)
        if r.supports_logprobs is not None:
            logprobs_flags.append(r.supports_logprobs)

    claimed_norm = claimed_model.strip().lower()
    echo_mismatch = False
    for em in sorted(echoed_models):
        em_norm = em.strip().lower()
        # Allow dated snapshots like gpt-4o-2024-11-20 matching gpt-4o
        if em_norm != claimed_norm and not re.fullmatch(
            re.escape(claimed_norm) + r"-\d{4}-?\d{2}-?\d{2}", em_norm
        ):
            echo_mismatch = True
            red_flags.append(
                f"响应中的模型名 `{em}` 与请求 `{claimed_model}` 不同，可能使用了别名。 / Response model differs from request, possibly an alias."
            )

    official_exists: bool | None = None
    if official_models_set is not None:
        lower_official = {m.lower() for m in official_models_set}
        official_exists = claimed_norm in lower_official
        if not official_exists:
            red_flags.append(
                f"当前账号的模型列表未列出 `{claimed_model}`，不能据此断定模型不存在。 / ID absent from this account's list, which may be incomplete."
            )

    # Check suspicious prefix contradictions
    for prefix in sorted(id_prefixes):
        if claimed_norm.startswith("claude") and prefix.startswith("chatcmpl-"):
            red_flags.append(
                f"响应 ID 使用 OpenAI 兼容格式 (`{prefix}`)，可能经过协议转换。 / An OpenAI-compatible ID may reflect protocol conversion."
            )

    avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None
    avg_ttft = round(sum(ttfts) / len(ttfts), 1) if ttfts else None
    supports_lp = any(logprobs_flags) if logprobs_flags else None

    return ProtocolDNA(
        id_prefixes=sorted(id_prefixes),
        echoed_models=sorted(echoed_models),
        system_fingerprints=sorted(sys_fps),
        supports_logprobs=supports_lp,
        avg_ttft_ms=avg_ttft,
        avg_latency_ms=avg_latency,
        model_echo_mismatch=echo_mismatch,
        official_model_exists=official_exists,
        red_flags=red_flags,
    )
