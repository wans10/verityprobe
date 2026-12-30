"""Core Pydantic schemas for VerityProbe."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import unquote, unquote_plus, urlsplit, urlunsplit

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    computed_field,
    field_serializer,
    model_validator,
)

OpenAIAPIMode = Literal["auto", "chat_completions", "responses"]
ProviderType = Literal["openai", "anthropic", "gemini", "xai", "openai_compat", "mock"]

ModelFamily = Literal[
    "openai",
    "anthropic",
    "google",
    "xai",
    "deepseek",
    "qwen",
    "kimi",
    "glm",
    "doubao",
    "llama",
    "mistral",
    "unknown",
]

Verdict = Literal[
    "VERIFIED_GENUINE",
    "SUSPICIOUS_MODIFIED",
    "FAKE_SPOOFED",
    "INCONCLUSIVE",
]

ScanDepth = Literal["quick", "standard", "deep"]
SimilarityStatus = Literal[
    "measured", "no_reference", "preflight_failed", "sampling_mismatch",
    "unstable_reference", "service_template", "insufficient_data", "insufficient_tasks",
    "insufficient_windows", "unavailable",
]
PROBE_PACK_VERSION = "1.0"


# Shared by saved reports and the CLI, web and Markdown summaries.
FOLLOWUP_FAILURES: dict[str, tuple[SimilarityStatus, str, str]] = {
    "sampling_mismatch": ("sampling_mismatch", "采样或推理设置发生变化", "Sampling or reasoning settings changed"),
    "service_template": ("service_template", "检测到重复服务模板", "Repeated service templates detected"),
    "reference_drift": ("unstable_reference", "基准短答分布不稳定", "Reference answers shifted"),
    "reference_counts": ("unstable_reference", "基准计数不稳定", "Reference token counts varied"),
    "target_drift": ("unavailable", "中转端短答分布不稳定", "Relay answers shifted"),
    "target_counts": ("unavailable", "中转端计数不稳定", "Relay token counts varied"),
    "insufficient_variation": ("insufficient_data", "复测回答缺少可比较的变化", "Too little variation in fresh answers"),
    "insufficient_data": ("insufficient_data", "有效短答不足", "Too few usable short answers"),
}


def followup_failure(details: dict[str, Any]) -> tuple[SimilarityStatus, str, str]:
    # Old reports used a catch-all reason. Do not invent a specific cause.
    return FOLLOWUP_FAILURES.get(
        details.get("reason"),
        ("insufficient_data", "复测证据不足", "Inconclusive follow-up"),
    )


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class EndpointConfig(BaseModel):
    """Connection config for an LLM endpoint. Secrets are redacted in repr/serialization."""

    base_url: str
    api_key: str = Field(default="", repr=False)
    model: str
    provider: ProviderType = "openai_compat"
    api_mode: OpenAIAPIMode = "auto"
    timeout_s: float = 30.0
    extra_headers: dict[str, str] = Field(default_factory=dict, repr=False)

    @model_validator(mode="after")
    def validate_api_mode(self) -> EndpointConfig:
        if self.api_mode != "auto" and self.provider not in ("openai", "openai_compat"):
            raise ValueError("Only OpenAI and compatible endpoints support an API mode")
        return self

    @field_serializer("api_key")
    def _redact_api_key(self, value: str) -> str:
        if not value:
            return ""
        if len(value) <= 8:
            return "***"
        return f"{value[:3]}...{value[-4:]}"

    def safe_url(self) -> str:
        """Redact full known secrets BEFORE urlsplit, then strip credentials/query/fragment."""
        from verityprobe.config import find_secret_value, redact_secret_values

        secret = self.api_key.strip() if self.api_key and len(self.api_key.strip()) >= 6 else ""
        # Use a bracket-free placeholder before urlsplit so userinfo redaction
        # does not trip Python's IPv6 bracket parser in netloc.
        pre_redacted = redact_secret_values(
            self.base_url,
            extra_secrets=(secret,) if secret else (),
        ).replace("[REDACTED_SECRET]", "__VERITYPROBE_REDACTED__")
        url = urlsplit(pre_redacted)
        raw_path = url.path.replace("__VERITYPROBE_REDACTED__", "[REDACTED_SECRET]").rstrip("/")
        if raw_path:
            cleaned_parts: list[str] = []
            for seg in raw_path.split("/"):
                if not seg:
                    cleaned_parts.append(seg)
                    continue
                forms = (seg, unquote(seg), unquote_plus(seg))
                if any((secret and secret in f) or (find_secret_value(f) is not None) for f in forms):
                    cleaned_parts.append("[REDACTED_SECRET]")
                else:
                    cleaned_parts.append(seg)
            raw_path = "/".join(cleaned_parts)
        safe_path = redact_secret_values(
            raw_path,
            extra_secrets=(secret,) if secret else (),
        )
        host = url.netloc.rsplit("@", 1)[-1].replace("__VERITYPROBE_REDACTED__", "[REDACTED_SECRET]")
        return urlunsplit((url.scheme, host, safe_path, "", ""))


class LLMResponse(BaseModel):
    """Normalized response returned by UnifiedLLMClient."""

    text: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    response_id: str | None = None
    echoed_model: str | None = None
    system_fingerprint: str | None = None
    finish_reason: str | None = None
    truncated: bool = False
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    raw_error: str | None = None
    # Only the signed tokenizer parser can mark an input count on a truncated reply.
    _measured_tokenizer_input: int | None = PrivateAttr(default=None)
    supports_logprobs: bool | None = None


class SingleTokenDistribution(BaseModel):
    probe_id: str
    counts: dict[str, int] = Field(default_factory=dict)
    total_trials: int = 0
    error_count: int = 0
    prompt_token_variants: list[int] = Field(default_factory=list)


class TokenizerProfile(BaseModel):
    baseline_prompt_tokens: int | None = None
    deltas: dict[str, int] = Field(default_factory=dict)
    available: bool = False


OutputExclusion = Literal["truncated", "empty", "error", "service"]
BehaviorCheck = Literal["pass", "fail", "unknown"] | OutputExclusion


class StylometryProfile(BaseModel):
    checks: dict[str, BehaviorCheck] = Field(default_factory=dict)
    features: dict[str, float] = Field(default_factory=dict)
    sample_outputs: dict[str, str] = Field(default_factory=dict)


class HardProbeResult(BaseModel):
    probe_id: str
    label_zh: str
    label_en: str
    score: float = 0.0
    passed: bool = False
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    prompt_tokens: int | None = None
    latency_ms: float = 0.0
    output_snippet: str = ""


class HardProbeProfile(BaseModel):
    scoring_version: int = 1  # v1 fingerprints did not record a scoring version.
    excluded: dict[str, OutputExclusion] = Field(default_factory=dict)
    results: dict[str, HardProbeResult] = Field(default_factory=dict)
    avg_score: float = 0.0
    long_context_prompt_tokens: int | None = None
    available: bool = False


class ProtocolDNA(BaseModel):
    id_prefixes: list[str] = Field(default_factory=list)
    echoed_models: list[str] = Field(default_factory=list)
    system_fingerprints: list[str] = Field(default_factory=list)
    supports_logprobs: bool | None = None
    avg_ttft_ms: float | None = None
    avg_latency_ms: float | None = None
    model_echo_mismatch: bool = False
    official_model_exists: bool | None = None
    mixed_backend_suspect: bool = False
    constant_template_suspect: bool = False
    same_prompt_token_oscillations: int = 0
    red_flags: list[str] = Field(default_factory=list)


class FingerprintProfile(BaseModel):
    """Public, secret-free statistical fingerprint of a model."""

    # Only the signed release loader attaches this. Personal JSON cannot supply it.
    _task_panel: dict | None = PrivateAttr(default=None)

    schema_version: str = "1.0"
    profile_id: str
    provider: ProviderType
    family: ModelFamily = "unknown"
    model_id: str
    display_name: str
    created_at: str = Field(default_factory=utc_now_iso)
    probe_pack_version: str = PROBE_PACK_VERSION
    depth: ScanDepth = "standard"
    single_token: dict[str, SingleTokenDistribution] = Field(default_factory=dict)
    self_jsd_baseline: dict[str, float] = Field(default_factory=dict)
    tokenizer: TokenizerProfile = Field(default_factory=TokenizerProfile)
    stylometry: StylometryProfile = Field(default_factory=StylometryProfile)
    hard_probes: HardProbeProfile = Field(default_factory=HardProbeProfile)
    protocol_dna: ProtocolDNA = Field(default_factory=ProtocolDNA)
    sampling_settings: dict[str, Any] = Field(default_factory=dict)
    content_sha256: str = ""
    source: Literal["official", "user", "demo"] = "user"
    notes: str = ""


class LayerScore(BaseModel):
    name: str
    available: bool = True
    score: float = 0.0  # 0..1 similarity (1 = identical)
    distance: float = 0.0  # 0..1 distance (0 = identical)
    weight: float = 0.0
    status: Literal["pass", "warn", "fail", "skipped"] = "skipped"
    summary_zh: str = ""
    summary_en: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class IdentificationMatch(BaseModel):
    profile_id: str
    family: ModelFamily
    model_id: str
    display_name: str
    # Legacy field for saved reports. A relative ranking weight is not a posterior.
    posterior_prob: float | None = None
    composite_similarity: float
    jsd_distance: float
    tokenizer_distance: float | None = None
    stylometry_distance: float | None = None
    shared_probes: int = 0
    paired_answers: int = 0
    permutation_p: float | None = None
    answer_overlap: float | None = None
    # Optional for rankings saved before the open-set checks.
    valid_rate_gap: float | None = None
    valid_rate_z: float | None = None
    trimmed_l2_squared: float | None = None
    conflicting_model_id: bool = False
    # Prompt IDs and paired counts only. Legacy rankings have no such map.
    paired_by_probe: dict[str, int] | None = Field(default=None, repr=False)
    # Same four-decimal distances as the comparison report. No answer strings.
    jsd_by_probe: dict[str, float] | None = Field(default=None, repr=False)
    sufficient_data: bool = False
    compatible: bool = False
    sampling_mismatch: bool = False
    # Missing fields must not raise the confidence level against signed data.
    reference_gap: Literal["settings", "controls", "tokenizer", "tasks"] | None = None


class IdentificationDecision(BaseModel):
    """Only assign labels when the data distinguish the available alternatives."""

    level: Literal["unknown", "family", "model_candidate"] = "unknown"
    family: ModelFamily = "unknown"
    family_hint: ModelFamily | None = None
    model_id: str | None = None
    reason: str = ""
    summary_zh: str = ""
    summary_en: str = ""
    compared_families: int = 0
    compared_models: int = 0
    family_margin: float | None = None
    model_margin: float | None = None
    recheck_siblings: bool = False


class VerificationReport(BaseModel):
    report_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    mode: Literal["registry", "live_ab", "identify", "demo"]
    claimed_model: str
    target_base_url: str
    verdict: Verdict
    confidence: float  # Legacy heuristic score (0..100), not a probability.
    confidence_calibrated: bool = False
    composite_similarity: float | None = None  # 0..1, null when no comparable score exists
    layers: list[LayerScore] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    summary_zh: str = ""
    summary_en: str = ""
    closest_families: list[dict[str, Any]] = Field(default_factory=list)
    closest_models: list[IdentificationMatch] = Field(default_factory=list)
    identification: IdentificationDecision | None = None
    probe_stats: dict[str, Any] = Field(default_factory=dict)
    per_probe_jsd: list[dict[str, Any]] = Field(default_factory=list)
    tokenizer_comparison: list[dict[str, Any]] = Field(default_factory=list)
    hard_probe_comparison: list[dict[str, Any]] = Field(default_factory=list)
    api_tail: dict[str, Any] = Field(default_factory=dict)
    reference_info: dict[str, Any] = Field(default_factory=dict)

    @computed_field
    @property
    def similarity_status(self) -> SimilarityStatus:
        """Separate an actual zero from an absent or non-comparable measurement.

        Recompute for historical reports as well. Older empty-library reports
        used 0.0 as a placeholder and have no candidates.
        """
        ref_type = self.reference_info.get("type")
        if ref_type == "preflight_abort":
            return "preflight_failed"
        if ref_type in ("none", "local_tokenizer"):
            return "no_reference"
        if self.mode == "identify":
            if self.probe_stats.get("total_calls") == 0 or (
                not self.closest_models and self.identification
                and self.identification.reason in ("empty_registry", "single_family")
            ):
                return "no_reference"
            if not self.closest_models or not self.closest_models[0].sufficient_data:
                return "insufficient_data"
            if self.closest_models[0].sampling_mismatch:
                return "sampling_mismatch"
        elif self.verdict == "INCONCLUSIVE":
            if self.reference_info.get("unstable_counts") or self.reference_info.get("unstable_answers"):
                return "unstable_reference"
            short = next((layer for layer in self.layers if layer.name == "single_token"), None)
            if short and short.details.get("template_suspect"):
                return "service_template"
            if short:
                fresh = short.details.get("routing", {}).get("followup", {})
                if fresh.get("available") is False:
                    return followup_failure(fresh)[0]
            if short and not short.available:
                return "insufficient_data"
            if self.reference_info.get("sampling_mismatch"):
                return "sampling_mismatch"
            if short and short.details.get("split", {}).get("sufficient_data") is False:
                return "insufficient_windows"
            if self.reference_info.get("tasks", {}).get("limited") or any(
                layer.details.get("insufficient_tasks") for layer in self.layers
            ):
                return "insufficient_tasks"
            return "unavailable"
        elif self.mode == "registry" and self.reference_info.get("sampling_mismatch"):
            return "sampling_mismatch"
        return "measured" if self.composite_similarity is not None else "unavailable"

    @field_serializer("composite_similarity")
    def _export_similarity(self, value: float | None) -> float | None:
        # Historical reports may still contain a placeholder 0 or a partial
        # score. Keep layer diagnostics, but never publish it as a measurement.
        return value if self.similarity_status == "measured" else None
