"""Join distributed frequency tables to observed values without storing raw reference answers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from pydantic import PrivateAttr

from verityprobe.models import FingerprintProfile, SingleTokenDistribution


class CodedRow(SingleTokenDistribution):
    """In-memory marker created only by the verified bundle loader, never by JSON input."""

    _release_version: int | None = PrivateAttr(default=None)


def valid_output_controls(settings: dict) -> bool:
    """Check that a signed comparison records a possible protocol and token limit."""
    mode = settings.get("api_mode")
    param = settings.get("token_param")
    limit = settings.get("min_tokens_single")
    return (
        type(limit) is int
        and 1 <= limit <= 1_000_000
        and (
            (mode == "messages" and param == "max_tokens")
            or (mode == "generateContent" and param == "maxOutputTokens")
            or (mode == "responses" and param == "max_output_tokens")
            or (mode == "chat_completions" and param in ("max_tokens", "max_completion_tokens"))
        )
    )


def answer_code(probe: str, token: str) -> str:
    return "~" + hashlib.sha256(f"verityprobe-v1\0{probe}\0{token}".encode()).hexdigest()


def vocabulary(probe: str, tokens: Iterable[str]) -> list[str]:
    """Fix the order of random draws independently of the wire representation.

    A built-in normalized answer cannot start with '~'. Use the same sort key
    for raw words, joined words and opaque release keys. External panels have
    no wire encoding and keep their previous lexical order.
    """
    from verityprobe.probes.single_token import PROBE_BY_ID

    if probe not in PROBE_BY_ID:
        return sorted(tokens)
    return sorted(tokens, key=lambda w: w if w.startswith("~") else answer_code(probe, w))


def coded(p: FingerprintProfile) -> bool:
    return any(isinstance(d, CodedRow) for d in p.single_token.values())


def signed_version(p: FingerprintProfile) -> int | None:
    """Read a single in-memory release marker without trusting serialized metadata."""
    versions = {
        row._release_version if isinstance(row, CodedRow) else None
        for row in p.single_token.values()
    }
    if len(versions) != 1:
        return None
    v = versions.pop()
    return v if type(v) is int and v > 0 else None


def align_rows(rows, *observations):
    """Match only words already observed on this probe. Leave unmatched codes opaque."""
    if not any(isinstance(d, CodedRow) for d in rows.values()):
        return rows
    result = {}
    for pid, d in rows.items():
        known = {}
        for other in observations:
            if pid in other and not isinstance(other[pid], CodedRow):
                for word in other[pid].counts:
                    if not word.startswith("~"):
                        known[answer_code(pid, word)] = word
        result[pid] = d.model_copy(
            update={"counts": {known.get(w, w): n for w, n in d.counts.items()}}
        )
    return result


def align(p: FingerprintProfile, *others: FingerprintProfile) -> FingerprintProfile:
    if not coded(p):
        return p
    return p.model_copy(
        update={"single_token": align_rows(p.single_token, *(q.single_token for q in others))}
    )
