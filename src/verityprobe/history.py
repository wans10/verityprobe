"""Persistent, secret-free local history store for VerityProbe verification reports."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from verityprobe.config import DEFAULT_HOME, find_secret_value, sanitize_payload
from verityprobe.models import VerificationReport

DEFAULT_HISTORY_FILE = DEFAULT_HOME / "history.json"
_FORBIDDEN_MARKERS = ('"api_key"', '"x-api-key"', '"authorization"')
_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


def _get_file_lock(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[resolved] = lock
        return lock


def _assert_no_secrets(raw_json: str) -> None:
    lower = raw_json.lower()
    for marker in _FORBIDDEN_MARKERS:
        if marker in lower:
            raise ValueError(f"Refusing to persist history containing secret field {marker}")
    secret_kind = find_secret_value(raw_json)
    if secret_kind is not None:
        raise ValueError(f"Refusing to persist history containing secret value ({secret_kind})")


class HistoryStore:
    """Stores up to `max_items` verification reports locally with 0o600 permissions."""

    def __init__(self, history_file: Path | None = None, max_items: int = 200) -> None:
        self.history_file = history_file if history_file is not None else DEFAULT_HISTORY_FILE
        self.max_items = max(1, max_items)

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        try:
            data = json.loads(self.history_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            return []
        return []

    def _write_all(self, items: list[dict[str, Any]]) -> None:
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(items[: self.max_items], ensure_ascii=False, indent=2)
        _assert_no_secrets(raw)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.history_file.parent,
                prefix=".history.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(raw)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, self.history_file)
            os.chmod(self.history_file, 0o600)
        except Exception:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            raise

    def add_report(self, report: VerificationReport) -> None:
        lock = _get_file_lock(self.history_file)
        with lock:
            items = self._read_all()
            record = sanitize_payload(report.model_dump())
            # Deduplicate by report_id while keeping newest first
            filtered = [item for item in items if item.get("report_id") != report.report_id]
            filtered.insert(0, record)
            self._write_all(filtered)

    def list_summaries(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for item in self._read_all():
            # Derive the same availability as report details, including older
            # records that stored 0.0 when no candidates could be compared.
            try:
                report = VerificationReport.model_validate(item)
            except ValueError:
                continue
            ps = item.get("probe_stats") or {}
            status = report.similarity_status
            focused = any(
                layer.name == "single_token"
                and isinstance(layer.details.get("panel"), dict)
                and layer.details["panel"].get("name") == "focused"
                for layer in report.layers
            )
            delay = next((
                layer.details["split"].get("delay_seconds") for layer in report.layers
                if layer.name == "single_token" and isinstance(layer.details.get("split"), dict)
            ), None)
            contrast = next((
                layer.details["routing"].get("contrast") for layer in report.layers
                if layer.name == "single_token" and isinstance(layer.details.get("routing"), dict)
            ), None)
            task = report.reference_info.get("task_routing")
            usage = report.reference_info.get("reasoning_check")
            joint = report.reference_info.get("pair_consistency")
            review = usage.get("review") if isinstance(usage, dict) else None
            summaries.append(
                {
                    "report_id": item.get("report_id", ""),
                    "created_at": item.get("created_at", ""),
                    "mode": item.get("mode", ""),
                    **({"task_status": task["status"]} if isinstance(task, dict)
                       and task.get("status") in ("review", "clue", "limited") else {}),
                    **({"pair_review": True} if report.reference_info.get("pair_review") else {}),
                    **({"signed_pair": True} if report.reference_info.get("signed_pair") else {}),
                    **({"task_usage_review": True} if isinstance(joint, dict)
                       and joint.get("review") == "task_and_flat_usage"
                       and joint.get("status") == "limited" else {}),
                    **({"reasoning_check": True} if usage else {}),
                    **({"total_output_check": True} if isinstance(usage, dict)
                       and usage.get("metric") == "total_output" else {}),
                    **({"reasoning_review": True} if isinstance(review, dict)
                       and review.get("reason") == "single_opposite"
                       and usage.get("status") == "consistent" and usage.get("opposite") == 1 else {}),
                    **({"focused": True} if focused else {}),
                    **({"contrast_applied": contrast.get("applied") is True}
                       if isinstance(contrast, dict) else {}),
                    **({"split_delay": delay} if type(delay) is int and delay > 0 else {}),
                    "claimed_model": item.get("claimed_model", ""),
                    "target_base_url": item.get("target_base_url", ""),
                    "verdict": item.get("verdict", "INCONCLUSIVE"),
                    "identification": item.get("identification"),
                    "confidence": item.get("confidence", 0.0),
                    "similarity_status": status,
                    "composite_similarity": report.composite_similarity if status == "measured" else None,
                    "duration_s": ps.get("duration_s", 0.0),
                    "total_calls": ps.get("total_calls", 0),
                    "error_count": ps.get("error_count", 0),
                    "summary_zh": item.get("summary_zh", ""),
                    "summary_en": item.get("summary_en", ""),
                }
            )
        return summaries

    def get_report(self, report_id: str) -> VerificationReport | None:
        for item in self._read_all():
            if item.get("report_id") == report_id:
                try:
                    return VerificationReport.model_validate(item)
                except Exception:  # noqa: BLE001
                    return None
        return None

    def delete_report(self, report_id: str) -> bool:
        lock = _get_file_lock(self.history_file)
        with lock:
            items = self._read_all()
            kept = [item for item in items if item.get("report_id") != report_id]
            if len(kept) == len(items):
                return False
            self._write_all(kept)
            return True

    def clear_all(self) -> int:
        lock = _get_file_lock(self.history_file)
        with lock:
            items = self._read_all()
            count = len(items)
            self._write_all([])
            return count
