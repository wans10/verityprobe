"""A fixed HTTPS source and an atomic local store, independent of personal enrollments."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from contextlib import closing, contextmanager, suppress
from pathlib import Path

import httpx

from verityprobe.config import DEFAULT_HOME
from verityprobe.library import (
    BUNDLED,
    LEGACY_BUNDLE,
    MAX_SIZE,
    LibraryError,
    Release,
    decode_release,
)

# The original signed file stays available for calibrated V2 pair comparisons.
EXPANDED_BUNDLE = BUNDLED.with_name("library-expanded-v1.json")
CURRENT_BUNDLE = EXPANDED_BUNDLE
_BASE = "https://raw.githubusercontent.com/wans10/verityprobe/fingerprints/"
ORIGIN = _BASE + CURRENT_BUNDLE.name
INTERVAL = 86400


async def fetch_release(transport=None) -> bytes:
    async with (
        httpx.AsyncClient(
            timeout=15, follow_redirects=False, trust_env=False, transport=transport
        ) as client,
        client.stream("GET", ORIGIN, headers={"Accept-Encoding": "identity"}) as res,
    ):
        if res.status_code != 200 or res.headers.get("Content-Encoding", "identity") != "identity":
            raise LibraryError("download_failed")
        data = bytearray()
        async for chunk in res.aiter_bytes():
            if len(data) + len(chunk) > MAX_SIZE:
                raise LibraryError("invalid_size")
            data.extend(chunk)
        return bytes(data)


class LibraryStore:
    def __init__(self, root: Path | None = None, bundled: Path = CURRENT_BUNDLE):
        self.path = (root or DEFAULT_HOME) / "library.sqlite3"
        self.bundled = bundled

    @contextmanager
    def _db(self, write=False):
        if not write and not self.path.exists():
            yield None
            return
        if self.path.is_symlink():
            raise LibraryError("invalid_store")
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            if write:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS versions (version INTEGER PRIMARY KEY, raw BLOB NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, selected INTEGER, auto INTEGER, checked INTEGER, error TEXT)"
                )
                db.execute("INSERT OR IGNORE INTO settings VALUES (1,NULL,1,0,'')")
            yield db

    def _read(self, db):
        built = decode_release(self.bundled.read_bytes())
        available = {built.version: built}
        selected, enabled, checked, error = None, 1, 0, ""
        # Bundled snapshots are never written to the database. Keep earlier
        # pins and offline rollback working after upgrading the package.
        if self.bundled in (BUNDLED, EXPANDED_BUNDLE):
            for number, path in ((1, LEGACY_BUNDLE), (2, BUNDLED)):
                if number >= built.version:
                    continue
                try:
                    previous_bundle = decode_release(path.read_bytes())
                    if previous_bundle.version != number:
                        raise LibraryError("version_conflict")
                    available[number] = previous_bundle
                except (OSError, LibraryError):
                    error = "corrupt_cache"
        high = built.version
        if db is not None:
            settings = db.execute(
                "SELECT selected,auto,checked,error FROM settings WHERE id=1"
            ).fetchone()
            if not settings:
                raise LibraryError("invalid_store")
            selected, enabled, checked, last_error = settings
            if (
                enabled not in (0, 1)
                or (selected is not None and (type(selected) is not int or selected < 1 or enabled))
                or type(checked) is not int
                or checked < 0
                or last_error
                not in {
                    "",
                    "invalid_size",
                    "invalid_signature",
                    "invalid_format",
                    "insufficient_tasks",
                    "download_failed",
                    "version_conflict",
                    "older_version",
                    "invalid_store",
                }
            ):
                raise LibraryError("invalid_store")
            error = error or last_error
            for version, raw in db.execute(
                "SELECT version,raw FROM versions ORDER BY version DESC LIMIT 3"
            ):
                high = max(high, version)
                try:
                    newer = decode_release(raw)
                    if newer.version != version:
                        raise LibraryError("version_conflict")
                    if version > built.version:
                        available[version] = newer
                except LibraryError:
                    error = "corrupt_cache"
        # If a pinned copy is damaged, never silently promote the version the user rolled back.
        eligible = [v for v in available if selected is None or v <= selected]
        active = available[max(eligible, default=built.version)]
        previous = max((i for i in available if i < active.version), default=None)
        return active, {
            "version": active.version,
            "released": active.released,
            "count": len(active.profiles),
            "bundled": built.version,
            "previous": previous,
            "highest": high,
            "pinned": selected is not None,
            "automatic": bool(enabled) and not self.offline,
            "offline": self.offline,
            "last_check": checked,
            "error": error,
        }

    @property
    def offline(self):
        return os.environ.get("VERITYPROBE_OFFLINE") == "1"

    def snapshot(self):
        try:
            with self._db() as db:
                return self._read(db)
        except (OSError, sqlite3.Error, LibraryError, TypeError, ValueError):
            release, status = self._read(None)
            return release, {**status, "automatic": False, "error": "invalid_store"}

    def current(self) -> Release:
        return self.snapshot()[0]

    def status(self) -> dict:
        return self.snapshot()[1]

    def action(self, op: str) -> dict:
        with self._db(True) as db:
            _, info = self._read(db)
            if op == "rollback":
                if info["previous"] is None:
                    raise LibraryError("no_previous")
                db.execute("UPDATE settings SET selected=?, auto=0 WHERE id=1", (info["previous"],))
            elif op == "unpin":
                # Keep the user's automatic update preference. No network request.
                db.execute("UPDATE settings SET selected=NULL WHERE id=1")
            elif op in ("enable", "disable"):
                db.execute("UPDATE settings SET auto=? WHERE id=1", (int(op == "enable"),))
                if op == "enable":
                    db.execute("UPDATE settings SET selected=NULL WHERE id=1")
            else:
                raise LibraryError("unknown_action")
            return self._read(db)[1]

    def install(self, raw: bytes, *, automatic=False) -> dict:
        release = decode_release(raw)
        with self._db(True) as db:
            _, info = self._read(db)
            if automatic and not info["automatic"]:
                return info
            if release.version < info["highest"]:
                raise LibraryError("older_version")
            if release.version == info["bundled"] and self.bundled.read_bytes() != raw:
                raise LibraryError("version_conflict")
            old = db.execute(
                "SELECT raw FROM versions WHERE version=?", (release.version,)
            ).fetchone()
            if old and old[0] != raw:
                try:
                    decode_release(old[0])
                except LibraryError:
                    pass
                else:
                    raise LibraryError("version_conflict")
            if release.version > info["bundled"]:
                db.execute("INSERT OR REPLACE INTO versions VALUES (?,?)", (release.version, raw))
                db.execute(
                    "DELETE FROM versions WHERE version NOT IN (SELECT version FROM versions ORDER BY version DESC LIMIT 2)"
                )
            db.execute(
                "UPDATE settings SET selected=NULL, checked=?, error='' WHERE id=1",
                (int(time.time()),),
            )
            return self._read(db)[1]

    async def check(self, *, automatic=False, transport=None):
        info = await asyncio.to_thread(self.status)
        if self.offline:
            if automatic:
                return info
            raise LibraryError("offline")
        if automatic and (
            not info["automatic"] or 0 <= time.time() - info["last_check"] < INTERVAL
        ):
            return info
        try:
            raw = await asyncio.wait_for(fetch_release(transport), timeout=30)
            return await asyncio.to_thread(self.install, raw, automatic=automatic)
        except (LibraryError, httpx.HTTPError, TimeoutError) as exc:
            code = str(exc) if isinstance(exc, LibraryError) else "download_failed"
            await asyncio.to_thread(self._record_failure, code)
            raise LibraryError(code) from None

    def _record_failure(self, code: str) -> None:
        with self._db(True) as db:
            db.execute("UPDATE settings SET checked=?,error=? WHERE id=1", (int(time.time()), code))


async def periodic_updates():
    while True:
        with suppress(OSError, sqlite3.Error, LibraryError):
            await LibraryStore().check(automatic=True)
        await asyncio.sleep(3600)
