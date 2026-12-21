"""Persistent, secret-free local history store for ModelPrint verification reports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from modelprint.config import DEFAULT_HOME
from modelprint.models import VerificationReport

DEFAULT_HISTORY_FILE = DEFAULT_HOME / "history.json"
_FORBIDDEN_MARKERS = ('"api_key"', '"x-api-key"', '"authorization"')


def _assert_no_secrets(raw_json: str) -> None:
    lower = raw_json.lower()
    for marker in _FORBIDDEN_MARKERS:
        if marker in lower:
            raise ValueError(f"Refusing to persist history containing secret field {marker}")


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
        tmp = self.history_file.with_suffix(".tmp")
        tmp.write_text(raw, encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.history_file)
        os.chmod(self.history_file, 0o600)

    def add_report(self, report: VerificationReport) -> None:
        items = self._read_all()
        record = report.model_dump()
        # Deduplicate by report_id while keeping newest first
        filtered = [item for item in items if item.get("report_id") != report.report_id]
        filtered.insert(0, record)
        self._write_all(filtered)

    def list_summaries(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for item in self._read_all():
            ps = item.get("probe_stats") or {}
            summaries.append(
                {
                    "report_id": item.get("report_id", ""),
                    "created_at": item.get("created_at", ""),
                    "mode": item.get("mode", ""),
                    "claimed_model": item.get("claimed_model", ""),
                    "target_base_url": item.get("target_base_url", ""),
                    "verdict": item.get("verdict", "INCONCLUSIVE"),
                    "identification": item.get("identification"),
                    "confidence": item.get("confidence", 0.0),
                    "composite_similarity": item.get("composite_similarity", 0.0),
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
        items = self._read_all()
        kept = [item for item in items if item.get("report_id") != report_id]
        if len(kept) == len(items):
            return False
        self._write_all(kept)
        return True

    def clear_all(self) -> int:
        items = self._read_all()
        count = len(items)
        self._write_all([])
        return count
