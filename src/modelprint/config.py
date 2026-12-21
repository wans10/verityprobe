"""Configuration, provider presets, and secure local key storage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from modelprint.models import ModelFamily, ProviderType

DEFAULT_HOME = Path.home() / ".modelprint"
KEYS_FILE = DEFAULT_HOME / "keys.json"
USER_FINGERPRINTS_DIR = DEFAULT_HOME / "fingerprints"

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
        "example_models": ["gpt-4.1", "gpt-4o", "o3-mini"],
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
        "example_models": ["claude-opus-4-1", "claude-sonnet-4-5", "claude-3-7-sonnet-latest"],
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
        "example_models": ["gemini-2.5-pro", "gemini-2.5-flash"],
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
    """Load locally persisted provider keys from ~/.modelprint/keys.json."""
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
    tmp_path = target.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(target)
    os.chmod(target, 0o600)


def resolve_provider_key(preset_id: str, keys_file: Path | None = None) -> str:
    """Resolve API key from env, .env file, or local keys.json."""
    preset = PROVIDER_PRESETS.get(preset_id)
    if not preset:
        return ""
    env_var = preset["env_var"]
    if os.environ.get(env_var):
        return os.environ[env_var].strip()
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
                "masked_key": mask_key(key) if key else "",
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
