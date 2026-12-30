"""Configuration, provider presets, and secure local key storage."""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, unquote, unquote_plus

from verityprobe.models import ModelFamily, ProviderType

DEFAULT_HOME = Path.home() / ".verityprobe"
KEYS_FILE = DEFAULT_HOME / "keys.json"
USER_FINGERPRINTS_DIR = DEFAULT_HOME / "fingerprints"

_KEY_LOCKS_GUARD = threading.Lock()
_KEY_FILE_LOCKS: dict[Path, threading.Lock] = {}

_SECRET_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_proj_key", re.compile(r"sk-proj-[A-Za-z0-9_-]{12,}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}")),
    ("sk_api_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("xai_api_key", re.compile(r"xai-[A-Za-z0-9_-]{12,}")),
    ("bearer_token", re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{16,}")),
)
_SENSITIVE_URL_PATH_PATTERN = re.compile(
    r"(?i)(/(?:api[-_]?key|apikey|key|token|secret)/)[^/?#\s]+"
)


def _get_file_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _KEY_LOCKS_GUARD:
        lock = _KEY_FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _KEY_FILE_LOCKS[resolved] = lock
        return lock


def find_secret_value(text: str) -> str | None:
    """Return a safe label if `text` contains a raw API key or bearer token."""
    for label, pattern in _SECRET_VALUE_PATTERNS:
        if pattern.search(text):
            return label
    return None


_ENCODED_TOKEN_PATTERN = re.compile(r"[^\s\"'<>()\[\]{},;]+")


def _segment_contains_secret(segment: str, explicit_secrets: tuple[str, ...]) -> bool:
    if not segment:
        return False
    forms = (segment, unquote(segment), unquote_plus(segment))
    for form in forms:
        if any(sec in form for sec in explicit_secrets):
            return True
        if find_secret_value(form) is not None:
            return True
    return False


def redact_secret_values(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Replace explicit secrets (including percent/form encodings), URL path secrets, and key patterns."""
    redacted = text
    explicit_list: list[str] = []
    variant_list: list[str] = []
    for raw in extra_secrets:
        if not raw:
            continue
        cleaned = str(raw).strip()
        if len(cleaned) >= 6:
            explicit_list.append(cleaned)
            variant_list.append(cleaned)
            for enc in (quote(cleaned, safe=""), quote_plus(cleaned, safe="")):
                if enc != cleaned:
                    variant_list.append(enc)
    explicit_secrets = tuple(sorted(set(explicit_list), key=len, reverse=True))
    for secret in sorted(set(variant_list), key=len, reverse=True):
        if "%" in secret or "+" in secret:
            redacted = re.sub(re.escape(secret), "[REDACTED_SECRET]", redacted, flags=re.IGNORECASE)
        elif secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED_SECRET]")

    if explicit_secrets or "%" in redacted or "+" in redacted:
        def _redact_encoded_token(match: re.Match[str]) -> str:
            tok = match.group(0)
            if "%" not in tok and "+" not in tok:
                return tok
            if not _segment_contains_secret(tok, explicit_secrets):
                return tok
            if "/" in tok:
                parts = tok.split("/")
                return "/".join(
                    "[REDACTED_SECRET]" if _segment_contains_secret(part, explicit_secrets) else part
                    for part in parts
                )
            return "[REDACTED_SECRET]"

        redacted = _ENCODED_TOKEN_PATTERN.sub(_redact_encoded_token, redacted)

    redacted = _SENSITIVE_URL_PATH_PATTERN.sub(r"\1[REDACTED_SECRET]", redacted)
    for _label, pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def sanitize_payload(value: Any, extra_secrets: Iterable[str] = ()) -> Any:
    """Recursively redact secrets across nested dicts, lists, tuples, and strings."""
    secrets = tuple(s for s in extra_secrets if s and len(str(s).strip()) >= 6)
    if isinstance(value, str):
        return redact_secret_values(value, extra_secrets=secrets)
    if isinstance(value, list):
        return [sanitize_payload(item, extra_secrets=secrets) for item in value]
    if isinstance(value, tuple):
        return [sanitize_payload(item, extra_secrets=secrets) for item in value]
    if isinstance(value, dict):
        return {k: sanitize_payload(v, extra_secrets=secrets) for k, v in value.items()}
    return value

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "id": "openai",
        "label_zh": "OpenAI 官方",
        "label_en": "OpenAI Official",
        "provider": "openai",
        "family": "openai",
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
        "group": "international",
        "example_models": ["gpt-6-luna", "gpt-6.3-astra", "gpt-6.2-sol"],
    },
    "anthropic": {
        "id": "anthropic",
        "label_zh": "Anthropic (Claude) 官方",
        "label_en": "Anthropic (Claude) Official",
        "provider": "anthropic",
        "family": "anthropic",
        "base_url": "https://api.anthropic.com",
        "env_var": "ANTHROPIC_API_KEY",
        "group": "international",
        "example_models": ["claude-haiku-5-5", "claude-opus-5-6", "claude-opus-5-5"],
    },
    "gemini": {
        "id": "gemini",
        "label_zh": "Google Gemini 官方",
        "label_en": "Google Gemini Official",
        "provider": "gemini",
        "family": "google",
        "base_url": "https://generativelanguage.googleapis.com",
        "env_var": "GEMINI_API_KEY",
        "group": "international",
        "example_models": ["gemini-4-hydrogen", "gemini-4-carbon", "gemini-2.5-flash"],
    },
    "xai": {
        "id": "xai",
        "label_zh": "xAI (Grok) 官方",
        "label_en": "xAI (Grok) Official",
        "provider": "xai",
        "family": "xai",
        "base_url": "https://api.x.ai/v1",
        "env_var": "XAI_API_KEY",
        "group": "international",
        "example_models": ["grok-3", "grok-3-mini"],
    },
    "deepseek": {
        "id": "deepseek",
        "label_zh": "DeepSeek 官方",
        "label_en": "DeepSeek Official",
        "provider": "openai_compat",
        "family": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "env_var": "DEEPSEEK_API_KEY",
        "group": "domestic",
        "example_models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "qwen": {
        "id": "qwen",
        "label_zh": "通义千问 (Qwen) 官方",
        "label_en": "Alibaba Qwen Official",
        "provider": "openai_compat",
        "family": "qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_var": "DASHSCOPE_API_KEY",
        "group": "domestic",
        "example_models": ["qwen-max", "qwen-plus"],
    },
    "kimi": {
        "id": "kimi",
        "label_zh": "Kimi (Moonshot) 官方",
        "label_en": "Moonshot Kimi Official",
        "provider": "openai_compat",
        "family": "kimi",
        "base_url": "https://api.moonshot.cn/v1",
        "env_var": "MOONSHOT_API_KEY",
        "group": "domestic",
        "example_models": ["kimi-k2-0711-preview", "moonshot-v1-8k"],
    },
    "glm": {
        "id": "glm",
        "label_zh": "智谱 GLM 官方",
        "label_en": "Zhipu GLM Official",
        "provider": "openai_compat",
        "family": "glm",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "env_var": "ZHIPU_API_KEY",
        "group": "domestic",
        "example_models": ["glm-4.5", "glm-4-plus"],
    },
    "doubao": {
        "id": "doubao",
        "label_zh": "豆包 (Doubao / 火山方舟) 官方",
        "label_en": "ByteDance Doubao Official",
        "provider": "openai_compat",
        "family": "doubao",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "env_var": "ARK_API_KEY",
        "group": "domestic",
        "example_models": ["doubao-1-5-pro-32k"],
    },
}

FAMILY_LABELS: dict[str, dict[str, str]] = {
    "openai": {"zh": "OpenAI (GPT / o 系列)", "en": "OpenAI (GPT / o-series)"},
    "anthropic": {"zh": "Anthropic (Claude)", "en": "Anthropic (Claude)"},
    "google": {"zh": "Google (Gemini)", "en": "Google (Gemini)"},
    "xai": {"zh": "xAI (Grok)", "en": "xAI (Grok)"},
    "deepseek": {"zh": "DeepSeek", "en": "DeepSeek"},
    "qwen": {"zh": "通义千问 (Qwen)", "en": "Qwen (Alibaba)"},
    "kimi": {"zh": "Kimi (Moonshot)", "en": "Kimi (Moonshot)"},
    "glm": {"zh": "智谱 (GLM)", "en": "GLM (Zhipu)"},
    "doubao": {"zh": "豆包 (Doubao)", "en": "Doubao (ByteDance)"},
    "llama": {"zh": "Meta Llama", "en": "Meta Llama"},
    "mistral": {"zh": "Mistral", "en": "Mistral"},
    "unknown": {"zh": "未知家族", "en": "Unknown Family"},
}


def mask_key(key: str) -> str:
    """Return a masked display string for an API key."""
    if not key:
        return ""
    stripped = key.strip()
    if len(stripped) <= 8:
        return "***"
    return f"{stripped[:4]}...{stripped[-4:]}"


def _read_dotenv(dotenv_path: Path | None = None) -> dict[str, str]:
    path = dotenv_path or (Path.cwd() / ".env")
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val:
                values[key] = val
    except OSError:
        return {}
    return values


def load_saved_keys(keys_file: Path | None = None) -> dict[str, str]:
    """Load locally persisted provider keys from ~/.verityprobe/keys.json."""
    target = keys_file or KEYS_FILE
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if v}
    except (OSError, json.JSONDecodeError):
        return {}
    return {}


def save_keys(keys: dict[str, str], keys_file: Path | None = None) -> None:
    """Persist provider keys locally with strict 0o600 permissions."""
    target = keys_file or KEYS_FILE
    lock = _get_file_lock(target)
    with lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = load_saved_keys(target)
        for k, v in keys.items():
            if k not in PROVIDER_PRESETS:
                continue
            cleaned = (v or "").strip()
            if cleaned:
                existing[k] = cleaned
            else:
                existing.pop(k, None)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=".keys.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(json.dumps(existing, indent=2, ensure_ascii=False))
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, target)
            os.chmod(target, 0o600)
        except Exception:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            raise


def server_enabled() -> bool:
    """One deployment mode per process. Malformed settings must not disable authentication."""
    mode = os.environ.get("VERITYPROBE_SERVER", "0")
    if mode not in {"0", "1"}:
        raise ValueError("VERITYPROBE_SERVER must be 0 or 1")
    return mode == "1"


def resolve_provider_key(preset_id: str, keys_file: Path | None = None) -> str:
    """Resolve API key from env, .env file, or local keys.json."""
    preset = PROVIDER_PRESETS.get(preset_id)
    if not preset:
        return ""
    env_var = preset["env_var"]
    if os.environ.get(env_var):
        return os.environ[env_var].strip()
    if server_enabled():
        secret = os.environ.get(env_var + "_FILE")
        return Path(secret).read_text(encoding="utf-8").strip() if secret else ""
    dotenv_vals = _read_dotenv()
    if dotenv_vals.get(env_var):
        return dotenv_vals[env_var]
    saved = load_saved_keys(keys_file)
    return saved.get(preset_id, "").strip()


def get_preset_status(keys_file: Path | None = None) -> list[dict[str, Any]]:
    """Return preset metadata with masked key status (never raw keys)."""
    items: list[dict[str, Any]] = []
    for pid, preset in PROVIDER_PRESETS.items():
        key = resolve_provider_key(pid, keys_file=keys_file)
        items.append(
            {
                **preset,
                "configured": bool(key),
                "masked_key": ("✓" if server_enabled() else mask_key(key)) if key else "",
            }
        )
    return items


def infer_family_from_model_name(model_name: str) -> ModelFamily:
    """Best-effort heuristic guess of claimed family from a model ID string."""
    lower = model_name.lower()
    if any(k in lower for k in ("gpt", "o1-", "o3-", "o4-", "chatgpt", "davinci", "codex")):
        return "openai"
    if "claude" in lower or "opus" in lower or "sonnet" in lower or "haiku" in lower:
        return "anthropic"
    if "gemini" in lower or "gemma" in lower:
        return "google"
    if "grok" in lower:
        return "xai"
    if "deepseek" in lower:
        return "deepseek"
    if "qwen" in lower or "qwq" in lower or "tongyi" in lower:
        return "qwen"
    if "kimi" in lower or "moonshot" in lower:
        return "kimi"
    if "glm" in lower or "chatglm" in lower or "zhipu" in lower:
        return "glm"
    if "doubao" in lower or "ep-20" in lower or "skylark" in lower:
        return "doubao"
    if "llama" in lower:
        return "llama"
    if "mistral" in lower or "mixtral" in lower:
        return "mistral"
    return "unknown"


def get_provider_type(preset_id: str) -> ProviderType:
    preset = PROVIDER_PRESETS.get(preset_id)
    if preset:
        return preset["provider"]
    return "openai_compat"
