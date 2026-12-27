"""Exercise the real signed library upgrade with a local-only transport."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from verityprobe import updates
from verityprobe.library import (
    BUNDLED,
    LEGACY_BUNDLE,
    LEGACY_DIGEST,
    LibraryError,
    decode_release,
)
from verityprobe.task_coverage import task_coverage
from verityprobe.updates import LibraryStore
from verityprobe.web.app import app


def test_release_two_replaces_only_luna_and_opus():
    old, new = LEGACY_BUNDLE.read_bytes(), BUNDLED.read_bytes()
    assert hashlib.sha256(old).hexdigest() == LEGACY_DIGEST
    assert decode_release(old).version == 1
    current = decode_release(new)
    assert current.version == 2
    versions = [
        {p["model"]: p for p in json.loads(raw)["payload"]["profiles"]} for raw in (old, new)
    ]
    a, b = versions
    assert a.keys() == b.keys() and len(b) == 6
    assert {k for k in a if a[k] != b[k]} == {"gpt-6-luna", "claude-opus-5-6"}
    assert b["gpt-6-luna"]["settings"]["reasoning_effort"] == "low"
    for p in current.profiles:
        health = task_coverage(p)
        assert health["sufficient"] and not health["limited"]
        if p.model_id == "claude-opus-5-6":
            assert health["behavior_completed"] == 6
        (peer,) = [r for r in current.profiles if r.family == p.family and r is not p]
        assert peer.sampling_settings == p.sampling_settings
        assert len(p.tokenizer.deltas) == 12
        assert len(p.single_token) == 18
        assert sum(sum(x.counts.values()) for x in p.single_token.values()) == 180


async def test_pinned_legacy_selection_survives_upgrade(tmp_path, monkeypatch):
    monkeypatch.delenv("VERITYPROBE_OFFLINE", raising=False)
    old = LibraryStore(tmp_path, LEGACY_BUNDLE)
    requests = []

    def serve(req):
        requests.append(str(req.url))
        return httpx.Response(200, content=BUNDLED.read_bytes())

    transport = httpx.MockTransport(serve)
    assert old.status()["version"] == 1
    assert (await old.check(automatic=True, transport=transport))["version"] == 2
    assert old.action("rollback")["version"] == 1
    updated = LibraryStore(tmp_path, BUNDLED)
    status = await updated.check(automatic=True, transport=transport)
    assert status["pinned"] and status["version"] == 1 and status["bundled"] == 2
    assert requests == [updates.ORIGIN]
    assert updated.action("unpin")["version"] == 2
    assert not updated.status()["automatic"]
    with pytest.raises(LibraryError, match="older_version"):
        updated.install(LEGACY_BUNDLE.read_bytes())
    assert updated.current().version == 2


def test_offline_rollback_and_restore_do_not_enable_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(updates, "DEFAULT_HOME", tmp_path)
    monkeypatch.setenv("VERITYPROBE_OFFLINE", "1")
    with TestClient(app) as client:
        first = client.get("/api/library").json()
        assert first["version"] == 3 and first["previous"] == 2
        assert client.post("/api/library/rollback", json={}).json()["version"] == 2
        assert client.post("/api/library/rollback", json={}).json()["version"] == 1
        assert client.post("/api/library/update", json={}).status_code == 409
        status = client.post("/api/library/unpin", json={}).json()
        assert status["version"] == 3 and not status["automatic"] and not status["pinned"]
    monkeypatch.delenv("VERITYPROBE_OFFLINE")
    assert not LibraryStore(tmp_path).status()["automatic"]
