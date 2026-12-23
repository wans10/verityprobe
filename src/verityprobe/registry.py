"""Fingerprint registry loader/writer (zero secrets allowed)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path

from verityprobe.config import USER_FINGERPRINTS_DIR, find_secret_value
from verityprobe.models import FingerprintProfile

_REPO_OFFICIAL_DIR = Path(__file__).resolve().parents[2] / "fingerprints" / "official"
_SAFE_SLUG = re.compile(r"[^a-zA-Z0-9._-]+")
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


def _compute_profile_sha256(profile: FingerprintProfile) -> str:
    payload = profile.model_dump(exclude={"content_sha256"})
    # Older v1.0 fingerprints predate capture of negotiated parameters.
    if not profile.sampling_settings:
        payload.pop("sampling_settings")
    # Preserve the original representation of profiles predating task checks.
    if not profile.stylometry.checks:
        payload["stylometry"].pop("checks")
    if not profile.hard_probes.excluded:
        payload["hard_probes"].pop("excluded")
    if profile.hard_probes.scoring_version == 1:
        payload["hard_probes"].pop("scoring_version")
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _assert_no_secrets(raw_json: str) -> None:
    forbidden_markers = ['"api_key"', '"x-api-key"', '"authorization"']
    lower = raw_json.lower()
    for marker in forbidden_markers:
        if marker in lower:
            raise ValueError(f"Refusing to save fingerprint containing secret field {marker}")
    secret_kind = find_secret_value(raw_json)
    if secret_kind is not None:
        raise ValueError(f"Refusing to save fingerprint containing secret value ({secret_kind})")


class FingerprintRegistry:
    """Loads official community fingerprints + user-enrolled local fingerprints."""

    def __init__(
        self,
        official_dir: Path | None = None,
        user_dir: Path | None = None,
    ) -> None:
        self.official_dir = official_dir if official_dir is not None else _REPO_OFFICIAL_DIR
        self.user_dir = user_dir if user_dir is not None else USER_FINGERPRINTS_DIR

    def _scan_dir(self, root: Path, default_source: str) -> list[FingerprintProfile]:
        results: list[FingerprintProfile] = []
        if not root.is_dir():
            return results
        for path in sorted(root.rglob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profile = FingerprintProfile.model_validate(data)
                if profile.content_sha256 and profile.content_sha256 != _compute_profile_sha256(profile):
                    continue
                if default_source == "official" and (
                    not profile.content_sha256 or profile.source == "demo" or profile.provider == "mock"
                ):
                    continue
                if profile.source != "demo" and profile.source != default_source:
                    profile.source = default_source  # type: ignore[assignment]
                    profile.content_sha256 = _compute_profile_sha256(profile)
                results.append(profile)
            except Exception:  # noqa: BLE001
                continue
        return results

    def list_profiles(self, include_user: bool = True) -> list[FingerprintProfile]:
        items: dict[str, FingerprintProfile] = {}
        for p in self._scan_dir(self.official_dir, "official"):
            items[p.profile_id] = p
        if include_user:
            for p in self._scan_dir(self.user_dir, "user"):
                items.setdefault(p.profile_id, p)
        return sorted(items.values(), key=lambda x: (x.family, x.model_id, x.created_at))

    def get_profile(self, profile_id: str) -> FingerprintProfile | None:
        for p in self.list_profiles():
            if p.profile_id == profile_id:
                return p
        return None

    def find_by_model_id(self, model_id: str) -> FingerprintProfile | None:
        target = model_id.strip().lower()
        profiles = self.list_profiles()
        # Exact match first (prefer newest)
        exact = [p for p in profiles if p.model_id.lower() == target]
        if exact:
            return sorted(exact, key=lambda x: x.created_at, reverse=True)[0]
        return None

    def save_profile(
        self,
        profile: FingerprintProfile,
        save_dir: Path | None = None,
    ) -> Path:
        base_dir = save_dir if save_dir is not None else self.user_dir
        family_slug = _SAFE_SLUG.sub("_", profile.family).strip("_") or "unknown"
        id_slug = _SAFE_SLUG.sub("_", profile.profile_id).strip("_") or "profile"
        out_dir = base_dir / family_slug
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{id_slug}.json"

        profile.content_sha256 = _compute_profile_sha256(profile)
        raw = json.dumps(profile.model_dump(), indent=2, ensure_ascii=False)
        _assert_no_secrets(raw)

        lock = _get_file_lock(out_path)
        with lock:
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=out_dir,
                    prefix=f".{id_slug}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    fh.write(raw)
                os.replace(tmp_path, out_path)
            except Exception:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                raise
        return out_path

    def delete_profile(self, profile_id: str) -> bool:
        if not self.user_dir.is_dir():
            return False
        for path in self.user_dir.rglob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("profile_id") == profile_id:
                    path.unlink()
                    return True
            except Exception:  # noqa: BLE001
                continue
        return False
