"""Observable properties of complete responses. No generated code is executed."""

from __future__ import annotations

import ast
import json
import re

from verityprobe.models import BehaviorCheck, LLMResponse, OutputExclusion, StylometryProfile

# The short-answer filter is too broad for prose, e.g. a legitimate discussion
# of "rate limits" in the rate limiter task. Match clear gateway prefixes only.
_SERVICE = re.compile(
    r"^(?:<!doctype\s+html|<html\b|(?:HTTP(?:/\d(?:\.\d)?)?\s+)?(?:429|50[0234])\b|"
    r"bad gateway\b|gateway timeout\b|internal server error\b|too many requests\b|"
    r"rate limit exceeded\b|service (?:temporarily )?unavailable\b|please wait\b|"
    r"processing your request\b|服务排队|服务器繁忙|系统过载|请稍候|正在处理|请稍后重试)",
    re.IGNORECASE,
)


def exclusion_reason(response: LLMResponse) -> OutputExclusion | None:
    if response.truncated:
        return "truncated"
    if response.raw_error:
        return "error"
    text = response.text.strip()
    if not text:
        return "empty"
    if _SERVICE.match(text):
        return "service"
    if text.startswith("{") and '"error"' in text:
        try:
            body = json.loads(text)
        except (ValueError, RecursionError):
            return None
        if isinstance(body, dict) and body.get("error"):
            return "service"
    return None


_LABELS = {
    "zh_explain": ("HTTPS 解释中含汉字", "Han characters in the HTTPS explanation"),
    "code_func": ("is_palindrome 函数含文档字符串", "is_palindrome function with a docstring"),
    "math_solve": ("明确给出 x + y = 26", "Explicit sum x + y = 26"),
    "zh_creative": ("三句带句末标点的中文", "Three punctuated Chinese sentences"),
    "edge_boundary": ("四个独立的列表行", "Four separate list items"),
    "structured_compare": ("表格或列表中提及两种数据库", "Both database names in a table or list"),
}
_HAN = re.compile(r"[\u3400-\u9fff]")
_ITEM = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)、）])\s+(.+)$")
_PYTHON = re.compile(r"^```(?:python|py)?[ \t]*\n(.*?)^```", re.M | re.S | re.I)
_ANSWER = re.compile(
    r"(?<![a-z0-9_])x\s*\+\s*y\s*=|\b(?:answer|correction|final)\s*(?:is\b|[:：=])|答案(?:是|为|[:：])",
    re.I,
)


def _sum_check(text: str) -> bool | None:
    # Only score explicit integers. Expressions, fractions and competing
    # conclusions are ambiguous. Do not accept a numeric prefix.
    text = re.sub(r"\\(?:boxed|mathbf|[()\[\]])|[$`{}]|\*\*", " ", text)
    values = set()
    for line in text.splitlines():
        for match in _ANSWER.finditer(line):
            rhs = line[match.end() :].strip()
            result = re.fullmatch(r"(?:5\s*\+\s*21\s*=\s*)?(-?[0-9]+)\s*[.。!]?", rhs)
            if not result:
                return None
            values.add(result[1].lstrip("0") or "0")
    return values.pop() == "26" if len(values) == 1 else None


def _documented_function(text: str) -> bool | None:
    if len(text) > 6000:
        return None
    blocks = _PYTHON.findall(text.replace("\r\n", "\n"))
    if len(blocks) > 1:
        return None
    try:
        tree = ast.parse(blocks[0] if blocks else text)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "is_palindrome"
    ]
    return len(functions) == 1 and bool((ast.get_docstring(functions[0]) or "").strip())


def _matches(probe_id: str, text: str) -> bool | None:
    if probe_id == "zh_explain":
        return bool(_HAN.search(text))
    if probe_id == "code_func":
        return _documented_function(text)
    if probe_id == "math_solve":
        return _sum_check(text)
    if probe_id == "zh_creative":
        parts = re.split(r"[。！？.!?]+[”’」』\"]*", text)
        return len(parts) == 4 and not parts[-1].strip() and all(_HAN.search(p) for p in parts[:-1])
    items = [
        m[1]
        for line in text.splitlines()
        if (m := _ITEM.match(line)) and any(ch.isalnum() for ch in m[1])
    ]
    if probe_id == "edge_boundary":
        return len(items) == 4
    if probe_id == "structured_compare":
        rows = [line for line in text.splitlines() if line.count("|") >= 2]
        return any(
            all(
                re.search(rf"(?<![a-z0-9_]){db}(?![a-z0-9_])", "\n".join(group), re.I)
                for db in ("sqlite", "postgresql")
            )
            for group in (items, rows)
            if len(group) >= 2
        )
    return None


def check_behavior(probe_id: str, text: str) -> BehaviorCheck:
    matched = _matches(probe_id, text.strip())
    if matched is None:
        return "unknown"
    return "pass" if matched else "fail"


def behavior_rows(target: StylometryProfile, reference: StylometryProfile) -> list[dict[str, str]]:
    """Use only saved categorical observations, never rescore a 280-character snippet."""
    return [
        dict(
            probe_id=pid,
            label_zh=zh,
            label_en=en,
            target=target.checks.get(pid, "unrecorded"),
            reference=reference.checks.get(pid, "unrecorded"),
        )
        for pid, (zh, en) in _LABELS.items()
        if pid in target.checks or pid in reference.checks
    ]
