"""Optional, private total-output corroboration for two native protocol pairs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from verityprobe import reasoning
from verityprobe.coded import CodedRow
from verityprobe.probes.reasoning_tasks import EXPLICIT, SUFFIX, Candidate, candidates
from verityprobe.providers import ReferenceSettingsError

LIMIT = 4
TOKEN_STOP = 10_000
RANGE_SHA = "61944acb6db02c60c327d09bc1bfe96d7860dbcf8fecd7f373b525c785777cc1"
MODELS = {
    "anthropic": ("claude-haiku-5-5", "claude-opus-5-6"),
    "gemini": ("gemini-4-hydrogen", "gemini-4-carbon"),
}
TASK_SHA = {
    "anthropic": "4b40c0525cad6892be176b0cae53191684b45b4d3be70e70ead3ea84b960aab5",
    "gemini": "7bd854f02037baf4dea4ce6f37e6c879f9f382a0cc1630e742cda93e01a81f6e",
}


@dataclass(frozen=True)
class Panel:
    provider: str
    inputs: tuple[int, ...]
    outputs: tuple[tuple[int, int], tuple[int, int]]
    tasks: tuple[Candidate, ...]

    def direction(self, output: int) -> str | None:
        # Match only one expanded interval. Neither the claimed ID nor the score votes.
        if not reasoning._integer(output, 1, 2048):
            return None
        hits = [
            model
            for model, (low, high) in zip(MODELS[self.provider], self.outputs, strict=True)
            if low + 1 <= 2 * (output + 1) and output + 1 <= 2 * (high + 1)
        ]
        return hits[0] if len(hits) == 1 else None


@lru_cache(maxsize=2)
def tasks(provider: str) -> tuple[Candidate, ...]:
    if provider == "anthropic":
        items = tuple(
            replace(t, prompt=t.prompt.removesuffix(SUFFIX) + EXPLICIT)
            for t in candidates("confirm-queue-01")
            if t.name == "queue"
        )
    elif provider == "gemini":
        items = tuple(t for t in candidates("confirm-ledger-04") if t.name == "ledger")
    else:
        raise ValueError("unsupported panel")
    raw = json.dumps(
        [[t.name, t.variant, t.prompt, t.answer] for t in items],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    if len(items) != LIMIT or hashlib.sha256(raw).hexdigest() != TASK_SHA[provider]:
        raise ValueError("unexpected panel")
    return items


def _path() -> Path | None:
    configured = os.environ.get("VERITYPROBE_NATIVE_RANGES")
    if configured is not None:
        return Path(configured)
    root = Path(__file__).resolve().parents[2]
    return root / "dist" / "native-usage-ranges.json" if (root / ".git").exists() else None


def load_panel(provider: str) -> Panel | None:
    try:
        path = _path()
        if not path or not path.is_absolute() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096 or hashlib.sha256(raw).hexdigest() != RANGE_SHA:
            return None
        data = json.loads(raw, object_pairs_hook=reasoning._unique)
        if (
            set(data) != {"version", "panels"}
            or type(data["version"]) is not int
            or data["version"] != 1
            or set(data["panels"]) != set(MODELS)
        ):
            return None
        spec = data["panels"][provider]
        if set(spec) != {"models", "inputs", "outputs"} or spec["models"] != list(MODELS[provider]):
            return None
        inputs = spec["inputs"]
        if (
            not isinstance(inputs, list)
            or len(inputs) != LIMIT
            or not all(reasoning._integer(x, 1, 1_000_000) for x in inputs)
        ):
            return None
        (low, high), (other_low, other_high) = spec["outputs"]
        if (
            not all(type(x) is int for x in (low, high, other_low, other_high))
            or not 1 <= other_low <= other_high < low <= high <= 2048
            or low + 1 < 2 * (other_high + 1)
        ):
            return None
        return Panel(
            provider, tuple(inputs), ((low, high), (other_low, other_high)), tasks(provider)
        )
    except (OSError, AttributeError, TypeError, ValueError, KeyError, RecursionError):
        return None


def prepare(pair, endpoint):
    """Validate explicit opt-in before preflight. Legacy reasoning_check stays Responses-only."""
    if endpoint.provider in ("openai", "openai_compat"):
        return reasoning.require_ranges(pair)
    provider = endpoint.provider
    if provider not in MODELS or endpoint.api_mode != "auto":
        raise ReferenceSettingsError("模型用量复核需要匹配的原生协议。")
    if provider == "gemini" and not re.fullmatch(
        r"[A-Za-z0-9_][A-Za-z0-9_.:-]*", endpoint.model.removeprefix("models/")
    ):
        raise ReferenceSettingsError("请使用有效的 Gemini 型号或别名。")
    claude = provider == "anthropic"
    settings = {
        "api_mode": "messages" if claude else "generateContent",
        "token_param": "max_tokens" if claude else "maxOutputTokens",
        "reasoning_effort": None if claude else "low",
        "supports_temperature": False,
        "min_tokens_single": 256,
    }
    if (
        not pair
        or len(pair) != 2
        or {p.model_id for p in pair} != set(MODELS[provider])
        or any(
            p.provider != provider
            or p.family != ("anthropic" if claude else "google")
            or p.sampling_settings != settings
            or p.source != "official"
            or p.depth != "standard"
            or not p.single_token
            or not all(
                isinstance(row, CodedRow) and row._release_version == 2
                for row in p.single_token.values()
            )
            for p in pair
        )
    ):
        raise ReferenceSettingsError("用量复核需要协议和设置匹配的 V2 签名双型号基准。")
    panel = load_panel(provider)
    if panel is None:
        raise ReferenceSettingsError("缺少匹配的私有输出用量范围文件，已在请求前停止。")
    return panel


def _number(value: int) -> int:
    if not reasoning._integer(value, 0, 1_000_000):
        raise ValueError("invalid count")
    return value


def _counts(provider, usage):
    if provider == "anthropic":
        inputs = sum(
            _number(usage.get(k, 0))
            for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
        )
        inputs += _number(usage.get("input_tokens"))
        output = _number(usage.get("output_tokens"))
    else:
        inputs = _number(usage.get("promptTokenCount"))
        visible = usage.get("candidatesTokenCount")
        thoughts = usage.get("thoughtsTokenCount")
        if usage.get("totalTokenCount") is None:
            output = _number(visible) + _number(thoughts)
        else:
            output = _number(usage["totalTokenCount"]) - inputs
    if not 0 < inputs <= 1_000_000 or not 0 <= output <= 1_000_000:
        raise ValueError("invalid totals")
    return inputs, output


def _details(provider, usage, inputs, output):
    if provider == "anthropic":
        detail = usage.get("output_tokens_details")
        if detail is not None and not isinstance(detail, dict):
            raise ValueError("bad detail")
        count = (detail or {}).get("reasoning_tokens")
    else:
        if (
            _number(usage.get("toolUsePromptTokenCount", 0)) != 0
            or _number(usage.get("cachedContentTokenCount", 0)) > inputs
            or _number(usage.get("candidatesTokenCount", 0)) > output
        ):
            raise ValueError("bad detail")
        count = usage.get("thoughtsTokenCount")
        visible = usage.get("candidatesTokenCount")
        # Accept a separate or inclusive visible count. Never add thoughts twice.
        if (
            visible is not None
            and count is not None
            and output not in (visible, visible + _number(count))
        ):
            raise ValueError("inconsistent output detail")
    if count is not None and _number(count) > output:
        raise ValueError("bad reasoning count")
    return count


def _content(provider, data):
    if provider == "anthropic":
        stop = data.get("stop_reason")
        if stop == "max_tokens":
            return "truncated", None
        blocks = data.get("content")
        if (
            stop != "end_turn"
            or data.get("role", "assistant") != "assistant"
            or not isinstance(blocks, list)
        ):
            return "invalid", None
        if not all(isinstance(b, dict) for b in blocks):
            return "invalid", None
        plain = [b for b in blocks if b.get("type") not in ("thinking", "redacted_thinking")]
        if len(plain) != 1 or plain[0].get("type") != "text":
            return "invalid", None
    else:
        choices = data.get("candidates")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return "invalid", None
        choice = choices[0]
        if choice.get("finishReason") == "MAX_TOKENS":
            return "truncated", None
        msg = choice.get("content")
        if (
            choice.get("finishReason") != "STOP"
            or not isinstance(msg, dict)
            or msg.get("role", "model") != "model"
        ):
            return "invalid", None
        blocks = msg.get("parts")
        if not isinstance(blocks, list) or not all(isinstance(b, dict) for b in blocks):
            return "invalid", None
        plain = [b for b in blocks if b.get("thought") is not True]
        if (
            len(plain) != 1
            or set(plain[0]) - {"text", "thought", "thoughtSignature"}
            or plain[0].get("thought", False) is not False
        ):
            return "invalid", None
    text = plain[0].get("text")
    if not isinstance(text, str) or not re.fullmatch(r"0|[1-9][0-9]{0,5}", text.strip()):
        return "invalid", None
    return None, text.strip()


class NativeObservations:
    def __init__(self, panel: Panel, candidate: str):
        self.panel = panel
        self.candidate = candidate
        self.requests = self.metered = self.inputs = self.outputs = 0
        self.details = self.reasoning = 0
        self.correct = self.matching = self.opposite = 0
        self.excluded = Counter()
        self._ids = set()
        self._answers = Counter()
        self._outputs = set()

    def add(self, task, raw):
        try:
            data = json.loads(raw, object_pairs_hook=reasoning._unique)
        except (TypeError, ValueError, RecursionError):
            return "malformed"
        if not isinstance(data, dict):
            return "malformed"
        provider = self.panel.provider
        usage = data.get("usage" if provider == "anthropic" else "usageMetadata")
        if not isinstance(usage, dict):
            return "missing_usage"
        try:
            inputs, output = _counts(provider, usage)
            self.inputs += inputs
            self.outputs += output
            self.metered += 1
            if output > 2048:
                return "invalid_usage"
            detail = _details(provider, usage, inputs, output)
        except ValueError:
            return "invalid_usage"
        if detail is not None:
            self.details += 1
            self.reasoning += detail
        if inputs != self.panel.inputs[task.variant]:
            return "input_shift"
        rid = data.get("id" if provider == "anthropic" else "responseId")
        if not isinstance(rid, str) or not rid.strip() or len(rid) > 512 or rid in self._ids:
            return "request_id"
        self._ids.add(rid)
        if data.get("error"):
            return "malformed"
        reason, text = _content(provider, data)
        if reason:
            self.excluded[reason] += 1
            return reason
        if not output or detail == output:
            return "invalid_usage"
        self._answers[text] += 1
        self.correct += int(int(text) == task.answer)
        if self._answers[text] >= 4:
            return "template"
        return self.record_vote(output)

    def record_vote(self, output: int) -> str | None:
        """Only for complete, eligible measurements after all response checks."""
        self._outputs.add(output)
        model = self.panel.direction(output)
        if model is None:
            self.excluded["ambiguous"] += 1
            return "ambiguous"
        if model == self.candidate:
            self.matching += 1
        else:
            self.opposite += 1
        return None

    def result(self, reason=None):
        status = "limited"
        if reason == "no_candidate":
            status = "skipped"
        if not reason:
            if self.requests != LIMIT or self.matching + self.opposite != LIMIT:
                reason = "insufficient"
            elif len(self._outputs) < 2:
                reason = "flat_usage"
            elif self.matching and self.opposite:
                reason = "conflict"
            else:
                # A point reference gives no evidence about natural variation.
                # Small changes in the target's integer length cannot fix this.
                side = MODELS[self.panel.provider].index(self.candidate)
                low, high = self.panel.outputs[side if self.matching else 1 - side]
                if low == high:
                    reason = "flat_reference"
                else:
                    status = "consistent" if self.matching == LIMIT else "divergent"
        return {
            "metric": "total_output",
            "provider": self.panel.provider,
            "status": status,
            "reason": reason,
            "requests": self.requests,
            "metered": self.metered,
            "input_tokens": self.inputs,
            "output_tokens": self.outputs,
            "reasoning_tokens": self.reasoning
            if self.details and self.details == self.requests
            else None,
            "reasoning_reported": self.details,
            "matching": self.matching,
            "opposite": self.opposite,
            "decisive": self.matching + self.opposite,
            "correct": self.correct,
            "answered": sum(self._answers.values()),
            "excluded": dict(self.excluded),
            "by_task": {
                self.panel.tasks[0].name: {"matching": self.matching, "opposite": self.opposite}
            },
        }


async def check(client, endpoint, candidate, panel: Panel, on_progress):
    observed = NativeObservations(panel, candidate)
    if candidate not in MODELS[panel.provider]:
        return observed.result("no_candidate")
    return await reasoning.run_panel(
        client.native_usage_probe, endpoint, observed, panel.tasks, TOKEN_STOP, 0, on_progress
    )
