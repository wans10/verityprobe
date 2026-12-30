"""Offline tests of the production V3 signature, migration and sampling contracts."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from test_pair_id import fixtures, offline
from test_reference_controls import endpoint, response

from verityprobe import updates
from verityprobe.coded import signed_version
from verityprobe.library import BUNDLED, LEGACY_BUNDLE, LibraryError, decode_release
from verityprobe.pair_id import pair_snapshot, select_pair
from verityprobe.providers import ReferenceSettingsError, UnifiedLLMClient, reference_controls
from verityprobe.registry import FingerprintRegistry
from verityprobe.task_coverage import task_coverage
from verityprobe.updates import CURRENT_BUNDLE, LibraryStore
from verityprobe.web.app import app


def expanded():
    return list(decode_release(CURRENT_BUNDLE.read_bytes()).profiles)


def test_reviewed_bundle_and_retained_pair_sources():
    raw = CURRENT_BUNDLE.read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "95be4136a08f5f447658a1e9b2c08ff8fbf84f2126ab4c6061297e4614e17e55"
    )
    release = decode_release(raw)
    assert release.version == 3
    assert Counter(p.family for p in release.profiles) == {"openai": 4, "anthropic": 4, "google": 4}
    doc = json.loads(raw)["payload"]
    assert doc["profiles"][:6] == json.loads(BUNDLED.read_bytes())["payload"]["profiles"]
    plan = Path(__file__).resolve().parents[1] / "examples/p0-models.json"
    ids = {(d["model"], d["provider"]) for d in json.loads(plan.read_bytes())["models"]}
    assert ids == {(p.model_id, p.provider) for p in release.profiles}
    assert "task_panels" not in doc
    for p in release.profiles:
        assert signed_version(p) == 3 and task_coverage(p)["sufficient"]
        assert p.depth == "standard" and p.source == "official"
        assert len(p.tokenizer.deltas) == 12 and len(p.single_token) == 18
        assert all(
            sum(row.counts.values()) == 10 and all(w.startswith("~") for w in row.counts)
            for row in p.single_token.values()
        )
        assert not p.stylometry.sample_outputs and not p.notes
        assert not any(t.output_snippet for t in p.hard_probes.results.values())
    assert all(
        b not in raw.lower()
        for b in (b"llmhub", b"https:", b"api_key", b"vault/", b"sample_outputs", b"output_snippet")
    )


@pytest.mark.parametrize("provider", ["gemini", "openai", "anthropic"])
def test_pair_uses_verified_unchanged_snapshots_in_both_orders(provider):
    refs = expanded()
    old = list(decode_release(BUNDLED.read_bytes()).profiles)
    ep = endpoint(next(x for x in old if x.provider == provider), alias=True)
    for group in (refs, refs[::-1]):
        assert pair_snapshot(group) == old
        assert select_pair(ep, group) == select_pair(ep, old)
    assert all(signed_version(p) == 3 for p in refs)


@pytest.mark.parametrize(
    "bad", ["new_counts", "changed_id", "duplicate", "mixed", "untrusted", "incomplete", "missing"]
)
def test_invalid_v3_cannot_enable_the_fixed_comparison(bad):
    refs = expanded()
    ep = endpoint(refs[0])
    if bad == "new_counts":
        refs[0].tokenizer.deltas["digits_long"] += 1
    if bad == "changed_id":
        refs[0].model_id += ".modified"
    if bad == "duplicate":
        refs[10].profile_id = refs[9].profile_id
    if bad == "mixed":
        next(iter(refs[0].single_token.values()))._release_version = 2
    if bad == "untrusted":
        refs[0].source = "user"
    if bad == "incomplete":
        refs[0].single_token.pop("planet_en")
    if bad == "missing":
        refs.pop()
    with pytest.raises(ReferenceSettingsError):
        select_pair(ep, refs)


@pytest.mark.parametrize("index", range(6))
async def test_explicit_pair_preserves_ordinary_ranking(index, monkeypatch):
    refs = expanded()
    _, q, ep = fixtures(index)
    client = offline(monkeypatch, q)
    standard = await client.identify(ep, candidate_profiles=refs)
    paired = await client.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert paired.identification == standard.identification
    assert paired.closest_models == standard.closest_models
    assert paired.probe_stats["total_calls"] == standard.probe_stats["total_calls"] == 203
    info = paired.reference_info
    assert info["library_version"] == 2 and info["identification_library_version"] == 3
    assert info["candidates_compared"] == 12
    assert info["signed_pair"]["references"] == sorted(
        [refs[index].model_id, refs[index ^ 1].model_id]
    )
    assert "V3" in paired.summary_zh and "V2" in paired.summary_en


@pytest.mark.parametrize("index", range(12))
async def test_protocol_alias_and_long_task_limits(index):
    ref = expanded()[index]
    ep = endpoint(ref, alias=True)
    seen = []

    def reply(req):
        seen.append(json.loads(req.content))
        return response(req, ref.provider)

    async with UnifiedLLMClient(transport=httpx.MockTransport(reply)) as client:
        before = client.sampling_settings(ep)
        with client.use_reference(ep, ref) as active:
            assert client.sampling_settings(active) == ref.sampling_settings
            for kind in ("single_token", "tokenizer", "behavioral", "hard"):
                await client.complete(active, "test", probe_kind=kind, max_tokens=10)
            assert not client._get_caps(active).fixed_pair_limits
        assert client.sampling_settings(ep) == before
    cap = ref.sampling_settings["token_param"]
    limits = [d.get("generationConfig", d)[cap] for d in seen]
    assert limits[:2] == [256, 256]
    if index >= 6:
        assert limits[2:] == [1024, 1024]
    else:
        seed = decode_release(BUNDLED.read_bytes()).profiles[index]
        assert reference_controls(ep, seed)[1] == reference_controls(ep, ref)[1]
    assert all("temperature" not in d.get("generationConfig", d) for d in seen)


@pytest.mark.parametrize("index", range(6, 12))
@pytest.mark.parametrize("kind", ["behavioral", "hard"])
async def test_v3_long_output_limit_cannot_silently_expand(index, kind):
    ref = expanded()[index]
    ep = endpoint(ref, alias=True)
    calls = []

    def serve(req):
        calls.append(req)
        return httpx.Response(
            200,
            json={
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "stop_reason": "max_tokens",
                "content": [],
                "output": [],
                "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": []}}],
                "usage": {"input_tokens": 80, "output_tokens": 1024},
                "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 1024},
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        with client.use_reference(ep, ref) as active:
            r = await client.complete(active, "test", probe_kind=kind, max_tokens=10)
    assert len(calls) == 1 and r.truncated and r.raw_error


@pytest.mark.parametrize("index", range(12))
async def test_registry_routes_all_twelve_claims(monkeypatch, index):
    refs = expanded()
    ref = refs[index]
    _, q, _ = fixtures({"openai": 0, "anthropic": 2, "gemini": 4}[ref.provider])
    ep = endpoint(ref, alias=True)
    result = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=ref.model_id, candidate_profiles=refs, match_settings=True
    )
    assert result.reference_info["candidates_compared"] == 12
    assert result.reference_info["model_id"] == ref.model_id
    assert result.reference_info["library_version"] == 3
    assert result.reference_info["matched_settings"]
    assert result.probe_stats["total_calls"] == 203


async def test_update_keeps_real_snapshots_and_rollbacks(tmp_path, monkeypatch):
    monkeypatch.delenv("VERITYPROBE_OFFLINE", raising=False)
    calls = []

    def serve(req):
        assert str(req.url).endswith("/fingerprints/library-expanded-v1.json")
        assert not {"cookie", "authorization", "x-api-key"} & set(req.headers)
        calls.append(1)
        return httpx.Response(200, content=CURRENT_BUNDLE.read_bytes())

    wire = httpx.MockTransport(serve)
    old = LibraryStore(tmp_path, BUNDLED)
    assert old.status()["version"] == 2
    assert (await old.check(automatic=True, transport=wire))["version"] == 3
    assert old.action("rollback")["version"] == 2
    new = LibraryStore(tmp_path)
    assert new.status()["version"] == 2 and new.status()["pinned"]
    assert (await new.check(automatic=True, transport=wire))["version"] == 2 and calls == [1]
    assert new.action("rollback")["version"] == 1
    assert new.current() == decode_release(LEGACY_BUNDLE.read_bytes())
    assert new.action("unpin")["version"] == 3
    assert not new.status()["automatic"]
    assert new.action("enable")["version"] == 3
    with pytest.raises(LibraryError, match="older_version"):
        new.install(BUNDLED.read_bytes())
    tampered = CURRENT_BUNDLE.read_bytes().replace(b'"version":3', b'"version":4')
    with pytest.raises(LibraryError, match="invalid_signature"):
        new.install(tampered)
    assert new.status()["count"] == 12


def test_web_inventory_and_offline_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(updates, "DEFAULT_HOME", tmp_path)
    monkeypatch.setenv("VERITYPROBE_OFFLINE", "1")
    with TestClient(app) as tc:
        for op, n, version in [
            ("", 12, 3),
            ("rollback", 6, 2),
            ("rollback", 6, 1),
            ("unpin", 12, 3),
        ]:
            r = tc.post("/api/library/" + op, json={}) if op else tc.get("/api/library")
            assert (
                r.status_code == 200 and r.json()["version"] == version and r.json()["count"] == n
            )
            rows = tc.get("/api/profiles").json()["profiles"]
            assert len([row for row in rows if row["distributed"]]) == n
            assert {row["library_version"] for row in rows if row["distributed"]} == {version}
            assert sum(row["pair_reference"] for row in rows) == 6
            assert len(FingerprintRegistry().reference_profiles()) == n
