"""Fingerprint registry loader/writer (zero secrets allowed)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path

from verityprobe.config import USER_FINGERPRINTS_DIR, find_secret_value
from verityprobe.models import (
    PROBE_PACK_VERSION,
    FingerprintProfile,
    ScanDepth,
    SingleTokenDistribution,
)
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.profile_health import compare_revisions, profile_health
from verityprobe.task_coverage import task_coverage

_PACKAGE_ROOT = Path(__file__).resolve().parent
_PACKAGED_OFFICIAL = _PACKAGE_ROOT / "fingerprints" / "official"
_REPO_OFFICIAL_DIR = (
    _PACKAGE_ROOT.parents[1] / "fingerprints" / "official"
    if _PACKAGE_ROOT.parent.name == "src" else _PACKAGED_OFFICIAL
)
_SAFE_SLUG = re.compile(r"[^a-zA-Z0-9._-]+")
_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[Path, threading.Lock] = {}


class EnrollmentConflict(ValueError):
    """The requested destination cannot safely be updated."""


def enrollment_id(family: str, model: str, depth: ScanDepth) -> str:
    """Keep existing IDs, including the historical treatment of separators."""
    slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in model).strip("_")
    return f"{family}_{slug}_{depth}"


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
        self.use_distribution = official_dir is None and user_dir is None
        self.official_dir = official_dir if official_dir is not None else _REPO_OFFICIAL_DIR
        self.user_dir = user_dir if user_dir is not None else USER_FINGERPRINTS_DIR

    def _scan_dir(self, root: Path, default_source: str) -> list[FingerprintProfile]:
        results: list[FingerprintProfile] = []
        if not root.is_dir():
            return results
        if default_source=="official":
            # Public data uses the same strict validator in CI and at runtime.
            from verityprobe.public_registry import SubmissionError, audit_public
            try:
                return audit_public(root)[1]
            except (OSError, SubmissionError):
                return []
        for path in sorted(root.rglob("*.json")):
            if ".versions" in path.relative_to(root).parts:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                profile = FingerprintProfile.model_validate(data)
                if profile.content_sha256 and profile.content_sha256 != _compute_profile_sha256(
                    profile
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
        if self.use_distribution:
            from verityprobe.library import LibraryError
            from verityprobe.updates import LibraryStore

            with contextlib.suppress(LibraryError, OSError):
                for p in LibraryStore().current().profiles:
                    items.setdefault(p.profile_id, p)
        if include_user:
            for p in self._scan_dir(self.user_dir, "user"):
                items.setdefault(p.profile_id, p)
        return sorted(items.values(), key=lambda x: (x.family, x.model_id, x.created_at))

    def reference_profiles(self) -> list[FingerprintProfile]:
        """Check real library files against the declared panel before live comparisons.

        Invalid evidence must not resolve a cross-family label conflict by omission.
        Simulations and caller-supplied custom candidate sets keep their own panels.
        """
        profiles = self.list_profiles()
        assignments = {}
        excluded = set()
        result = []
        for p in profiles:
            if p.source == "demo" or p.provider == "mock":
                result.append(p)
                continue
            if p.schema_version != "1.0" or p.probe_pack_version != PROBE_PACK_VERSION:
                continue
            label = p.model_id.strip().casefold()
            if p.family != "unknown":
                assignments.setdefault(label, set()).add(p.family)
            if not profile_health(p)["usable"]:
                excluded.add(label)
                continue
            prompts, repeats = get_probes_for_depth(p.depth)
            # Pad missing trials in an in-memory copy only. Never count them as valid.
            rows = {}
            for probe in prompts:
                k = probe.probe_id
                row = p.single_token.get(k)
                if row is None:
                    row = SingleTokenDistribution(
                        probe_id=k, total_trials=repeats, error_count=repeats
                    )
                elif row.total_trials < repeats:
                    row = row.model_copy(
                        update={
                            "total_trials": repeats,
                            "error_count": row.error_count + repeats - row.total_trials,
                        }
                    )
                rows[k] = row
            result.append(p.model_copy(update={"single_token": rows}))
        ambiguous = {k for k in excluded if len(assignments.get(k, ())) > 1}
        return [
            p
            for p in result
            if p.source == "demo"
            or p.provider == "mock"
            or p.model_id.strip().casefold() not in ambiguous
        ]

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

    def destination(self, profile: FingerprintProfile, save_dir: Path | None = None) -> Path:
        root = save_dir if save_dir is not None else self.user_dir
        family = _SAFE_SLUG.sub("_", profile.family).strip("_") or "unknown"
        name = _SAFE_SLUG.sub("_", profile.profile_id).strip("_") or "profile"
        return root / family / f"{name}.json"

    def check_destination(self, profile: FingerprintProfile, save_dir: Path | None = None) -> bool:
        """Return True for a refresh, False for a new file. Never replace a different ID."""
        path = self.destination(profile, save_dir)
        if len(path.name.encode()) > 255 or path.is_symlink():
            raise EnrollmentConflict("指纹保存路径无效，请检查模型名称和保存目录。")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return False
        except OSError:
            raise EnrollmentConflict("指纹文件无法读取，请检查保存目录。") from None
        try:
            old = FingerprintProfile.model_validate_json(raw)
        except ValueError:
            raise EnrollmentConflict("已有指纹文件无法解析，已保留原文件。") from None
        if old.content_sha256 and old.content_sha256 != _compute_profile_sha256(old):
            raise EnrollmentConflict("已有指纹校验失败，已保留原文件。")
        fields = ("profile_id", "family", "model_id", "depth")
        old_demo = old.provider == "mock" or old.source == "demo"
        new_demo = profile.provider == "mock" or profile.source == "demo"
        if old_demo != new_demo or any(getattr(old, k) != getattr(profile, k) for k in fields):
            raise EnrollmentConflict(
                "不同模型或指纹映射到同一文件，已停止写入。请使用独立保存目录。"
            )
        return True

    @contextlib.contextmanager
    def _writer(self, path: Path, root: Path) -> Iterator[None]:
        """Serialize archive and publication, including across CLI and Web workers."""
        with _get_file_lock(path):
            folder = root / ".versions"
            if folder.is_symlink():
                raise EnrollmentConflict("历史目录异常，已停止写入。")
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                with contextlib.closing(
                    sqlite3.connect(folder / "writer.lock", timeout=10)
                ) as lock:
                    lock.execute("BEGIN IMMEDIATE")
                    yield
            except sqlite3.Error:
                raise EnrollmentConflict("无法锁定指纹目录，已停止写入。") from None

    @staticmethod
    def _archive_dir(root: Path, profile_id: str) -> Path:
        base = root / ".versions"
        folder = base / hashlib.sha256(profile_id.encode()).hexdigest()
        if base.is_symlink() or folder.is_symlink():
            raise EnrollmentConflict("历史目录异常，已停止读写。")
        return folder

    @staticmethod
    def _write_bytes(path: Path, data: bytes) -> None:
        temp = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=".enroll-", suffix=".tmp", delete=False
            ) as fh:
                temp = Path(fh.name)
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _archive(self, root: Path, profile_id: str, raw: bytes) -> None:
        """A duplicate snapshot stays one version. Reuse only verified bytes."""
        _assert_no_secrets(raw.decode("utf-8"))
        directory = self._archive_dir(root, profile_id)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        archived = directory / (hashlib.sha256(raw).hexdigest() + ".vp")
        if archived.is_symlink():
            raise EnrollmentConflict("历史文件异常，已保留原指纹。")
        if archived.exists():
            if archived.read_bytes() != raw:
                raise EnrollmentConflict("历史文件校验失败，已保留原指纹。")
            archived.touch()
        else:
            self._write_bytes(archived, raw)

    def _publish(self, profile: FingerprintProfile, raw: bytes, root: Path, path: Path) -> None:
        """Called with the writer lock. A failed backup must abort the update."""
        if self.check_destination(profile, root):
            previous = path.read_bytes()
            if previous == raw:
                return
            self._archive(root, profile.profile_id, previous)
        self._write_bytes(path, raw)

    def save_profile(self, profile: FingerprintProfile, save_dir: Path | None = None) -> Path:
        if (
            profile.depth in ("standard", "deep")
            and profile.provider != "mock" and profile.source != "demo"
            and task_coverage(profile)["limited"]
        ):
            raise EnrollmentConflict("行为题或难题完整样本不足，未覆盖原有指纹。")
        root = save_dir if save_dir is not None else self.user_dir
        path = self.destination(profile, root)
        profile.content_sha256 = _compute_profile_sha256(profile)
        raw = json.dumps(profile.model_dump(), indent=2, ensure_ascii=False)
        _assert_no_secrets(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._writer(path, root):
            self._publish(profile, raw.encode(), root, path)
        return path

    def _managed(self, profile_id: str) -> tuple[FingerprintProfile, Path]:
        active = self.get_profile(profile_id)
        if active is None or active.source == "official":
            raise EnrollmentConflict("仅可管理本机采集的指纹版本。")
        path = self.destination(active)
        if not self.check_destination(active):
            raise EnrollmentConflict("找不到本机对应的指纹文件。")
        return active, path

    def _read_version(
        self, active: FingerprintProfile, revision: str
    ) -> tuple[FingerprintProfile, bytes]:
        if not re.fullmatch("[0-9a-f]{64}", revision):
            raise EnrollmentConflict("版本编号无效。")
        archive = self._archive_dir(self.user_dir, active.profile_id) / (revision + ".vp")
        if archive.is_symlink():
            raise EnrollmentConflict("历史文件异常。")
        try:
            raw = archive.read_bytes()
            if hashlib.sha256(raw).hexdigest() != revision:
                raise ValueError
            _assert_no_secrets(raw.decode("utf-8"))
            old = FingerprintProfile.model_validate_json(raw)
            if old.content_sha256 and old.content_sha256 != _compute_profile_sha256(old):
                raise ValueError
            fields = ("profile_id", "family", "model_id", "depth", "provider", "source")
            if any(getattr(active, k) != getattr(old, k) for k in fields):
                raise ValueError
        except (OSError, ValueError):
            raise EnrollmentConflict("历史版本缺失、校验失败或与当前型号不匹配。") from None
        return old, raw

    def versions(self, profile_id: str) -> dict:
        """Return statistics only. Compare just the most recently displaced file."""
        active, path = self._managed(profile_id)
        raw = path.read_bytes()
        current = hashlib.sha256(raw).hexdigest()
        # Use the same bytes for both the comparison and the optimistic restore guard.
        try:
            active = FingerprintProfile.model_validate_json(raw)
        except ValueError:
            raise EnrollmentConflict("查看期间指纹已更新，请刷新版本列表。") from None
        if (
            active.profile_id != profile_id
            or active.source == "official"
            or (active.content_sha256 and _compute_profile_sha256(active) != active.content_sha256)
        ):
            raise EnrollmentConflict("本机指纹状态已变化，请刷新版本列表。")
        folder = self._archive_dir(self.user_dir, profile_id)
        entries = []
        drift = {"available": False, "reason": "no_history"}
        files = sorted(folder.glob("*.vp"), key=lambda p: p.lstat().st_mtime_ns, reverse=True)
        for archive in files:
            if archive.stem == current:
                continue
            try:
                previous, _ = self._read_version(active, archive.stem)
            except EnrollmentConflict:
                if not entries:
                    drift = {"available": False, "reason": "invalid_archive"}
                # Never reflect arbitrary file names in CLI output or responses.
                entries.append(
                    {
                        "version": archive.stem
                        if re.fullmatch("[a-f0-9]{64}", archive.stem)
                        else "",
                        "valid": False,
                        "restorable": False,
                    }
                )
                continue
            health = profile_health(previous)
            if not entries:
                drift = {**compare_revisions(active, previous), "against": archive.stem}
            entries.append(
                {
                    "version": archive.stem,
                    "valid": True,
                    "created_at": previous.created_at
                    if "created_at" in previous.model_fields_set
                    else "",
                    "health": health,
                    "restorable": health["usable"],
                }
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != current:
            raise EnrollmentConflict("查看期间指纹已更新，请刷新版本列表。")
        return {
            "profile_id": profile_id,
            "current": current,
            "created_at": active.created_at if "created_at" in active.model_fields_set else "",
            "health": profile_health(active),
            "versions": entries,
            "drift": drift,
        }

    def restore(self, profile_id: str, version: str, *, expected_current: str) -> None:
        """Restore verified original bytes. Preserve the previous file for undo."""
        active, path = self._managed(profile_id)
        with self._writer(path, self.user_dir):
            if (
                not self.check_destination(active)
                or version == expected_current
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected_current
            ):
                raise EnrollmentConflict("当前指纹已变化或目标版本已在使用，请刷新后重试。")
            old, raw = self._read_version(active, version)
            if not profile_health(old)["usable"] or task_coverage(old)["limited"]:
                raise EnrollmentConflict("历史版本不符合当前题组的短答质量要求。")
            self._publish(old, raw, self.user_dir, path)

    def delete_profile(self, profile_id: str) -> bool:
        if not self.user_dir.is_dir():
            return False
        for path in self.user_dir.rglob("*.json"):
            if ".versions" in path.relative_to(self.user_dir).parts:
                continue
            try:
                data = json.loads(path.read_bytes())
                if data.get("profile_id") != profile_id:
                    continue
            except (OSError, ValueError, AttributeError):
                continue
            with self._writer(path, self.user_dir):
                if json.loads(path.read_bytes()).get("profile_id") != profile_id:
                    raise EnrollmentConflict("指纹在删除前发生了变化。")
                for archive in self._archive_dir(self.user_dir, profile_id).glob("*.vp"):
                    archive.unlink()
                path.unlink()
                return True
        return False
