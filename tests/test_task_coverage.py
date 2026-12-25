"""Reference eligibility and screening-only compatibility. No provider, signing key or live calls."""

from __future__ import annotations

import json
from itertools import product

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from verityprobe import library
from verityprobe.cli import _health_text
from verityprobe.engine import VerityProbeEngine, _compare_layers
from verityprobe.enrollment_plan import PlanItem, _usage
from verityprobe.library import (
    BUNDLED,
    LEGACY_BUNDLE,
    LibraryError,
    canonical,
    decode_release,
    validate_for_signing,
)
from verityprobe.models import EndpointConfig
from verityprobe.profile_health import profile_health
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry
from verityprobe.stats import (
    compare_stylometry_profiles,
    fuse_verification_verdict,
    select_references,
)
from verityprobe.task_coverage import MIN_BEHAVIOR, task_coverage
from verityprobe.updates import LibraryStore


def opus():
    return next(
        p for p in decode_release(LEGACY_BUNDLE.read_bytes()).profiles if p.model_id == "claude-opus-5-6"
    )


def test_v1_legacy_is_explicitly_limited_and_impossible_to_clear():
    ref = opus()
    health = profile_health(ref)
    assert health["usable"] and health["valid"] == 180 and health["tasks"]["limited"]
    assert "仅可筛查差异" in _health_text(health)
    style = ref.stylometry
    for pattern in product(("pass", "truncated"), repeat=6):
        observed = style.model_copy(
            update={"checks": dict(zip(style.checks, pattern, strict=True))}
        )
        check = compare_stylometry_profiles(observed, style)
        assert check["insufficient_tasks"] and check["shared_tasks"] <= 2
    # With all other evidence identical the gate still blocks a clean result.
    st, tok, sty, hard, tail = _compare_layers(ref, ref, [ref], registry=True)
    assert (
        fuse_verification_verdict(st, tok, sty, ref.protocol_dna, hard, tail)[0] == "INCONCLUSIVE"
    )


@pytest.mark.parametrize(
    "condition", ["two_behavior", "missing_status", "one_hard", "no_features", "old_repack"]
)
def test_invalid_candidate_blocked_before_signing_and_after_verification(
    tmp_path, monkeypatch, condition
):
    original = json.loads(LEGACY_BUNDLE.read_bytes())["payload"]
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())
    body = json.loads(canonical(original))
    p = next(x for x in body["profiles"] if x["model"] == "claude-opus-5-6")
    p["checks"] = dict.fromkeys(p["checks"], "unknown")

    def signed():
        return canonical({"payload": body, "signature": key.sign(canonical(body)).hex()})

    seed = tmp_path / "seed.json"
    seed.write_bytes(signed())
    store = LibraryStore(tmp_path, seed)
    assert store.status()["version"] == 1
    if condition != "old_repack":
        body["version"] = 2
    if condition in ("two_behavior", "old_repack"):
        for k in list(p["checks"])[:4]:
            p["checks"][k] = "truncated"
    elif condition == "missing_status":
        p["checks"].popitem()
    elif condition == "no_features":
        p["features"].clear()
    elif condition == "one_hard":
        while len(p["scores"]) > 1:
            k, _ = p["scores"].popitem()
            p["excluded"][k] = "truncated"
    with pytest.raises(LibraryError, match="insufficient_tasks"):
        validate_for_signing(body)
    with pytest.raises(LibraryError, match="insufficient_tasks"):
        store.install(signed())
    assert store.status()["version"] == 1


@pytest.mark.parametrize("done", range(7))
def test_completeness_is_not_correctness(done):
    p = opus()
    p.stylometry.checks = {
        k: "fail" if i < done else "service" for i, k in enumerate(p.stylometry.checks)
    }
    q = task_coverage(p)
    assert q["behavior_completed"] == done
    assert q["sufficient"] == (done >= MIN_BEHAVIOR)


def test_limited_version_cannot_replace_a_sound_reference(tmp_path):
    bad = opus()
    fresh = bad.model_copy(deep=True)
    fresh.stylometry.checks = dict.fromkeys(fresh.stylometry.checks, "unknown")
    fresh.created_at = "2025-02-02T00:00:00+00:00"
    for pair in ([fresh, bad], [bad, fresh]):
        assert select_references(
            pair, probe_pack_version=fresh.probe_pack_version, simulated=False
        ) == [fresh]
    reg = FingerprintRegistry(user_dir=tmp_path)
    with pytest.raises(EnrollmentConflict):
        reg.save_profile(bad)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("text", ["", "partial"])
async def test_opus_behavior_ceiling_applies_to_aliases_and_cannot_double(alias, text):
    req = []

    def service(r):
        req.append(json.loads(r.content))
        return httpx.Response(
            200, json={"content": [{"type": "text", "text": text}], "stop_reason": "max_tokens"}
        )

    ref = opus()
    ep = EndpointConfig(
        model="opaque" if alias else ref.model_id,
        base_url="https://example.invalid",
        provider="anthropic",
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(service)) as client:
        if alias:
            client.configure_alias(ep, ref)
        for _ in range(2):
            result = await client.complete(ep, "test", probe_kind="behavioral", max_tokens=220)
            assert result.truncated
        with client.use_reference(ep, ref) as bound:
            assert (
                await client.complete(bound, "test", probe_kind="behavioral", max_tokens=220)
            ).truncated
    assert [r["max_tokens"] for r in req] == [1024] * 3
    assert all(r["model"] == ep.model for r in req)


def test_forecast_accounts_for_six_larger_tasks():
    def cost(model):
        return _usage(PlanItem(provider="anthropic", model=model, depth="standard"))

    first, second = cost("claude-opus-5-6"), cost("claude-haiku-5-5")
    assert first["output_limit"] - second["output_limit"] == 6 * (1024 - 220)
    assert first["requests"] == second["requests"] == 205


async def test_v1_report_preserves_unknown_and_records_reference_limit(monkeypatch):
    e = VerityProbeEngine()
    p = opus()

    async def check(ep):
        return {"ok": True}

    async def collect(ep, **kwargs):
        return p.model_copy(deep=True), {
            "sampling_settings": p.sampling_settings,
            "total_calls": 203,
            "usable_answers": 180,
            "rejected_answers": 0,
            "sample_errors": [],
            "error_count": 0,
            "empty_count": 0,
        }

    monkeypatch.setattr(e.client, "preflight", check)
    monkeypatch.setattr(e, "collect_fingerprint", collect)
    ep = EndpointConfig(base_url="https://example.invalid", model=p.model_id, provider=p.provider)
    report = await e.verify_against_registry(ep, candidate_profiles=[p])
    assert report.similarity_status == "insufficient_tasks" and report.verdict == "INCONCLUSIVE"
    assert report.reference_info["tasks"]["limited"] and "2/6" in report.summary_zh
    assert report.model_dump()["composite_similarity"] is None


@pytest.mark.parametrize(
    "kind",
    [
        "settings",
        "partial",
        "tokenizer",
        "sparse",
        "tampered",
        "tasks",
        "no_baseline",
        "no_features",
        "no_check",
        "excluded_and_scored",
        "bad_protocol",
        "different_limit",
        "different_protocol",
        "bad_param",
        "bad_limit",
    ],
)
def test_less_information_cannot_promote_a_signed_id(kind):
    from verityprobe.stats import assess_identification, rank_candidate_models

    refs = list(decode_release(BUNDLED.read_bytes()).profiles)
    # Synthetic compatibility fixture only. No actual ID accuracy claim.
    assert refs[0].sampling_settings == refs[1].sampling_settings
    query = refs[0].model_copy(deep=True)
    assert assess_identification(rank_candidate_models(query, refs)[1]).model_id == query.model_id
    if kind == "settings":
        query.sampling_settings.clear()
    elif kind == "partial":
        del query.sampling_settings["reasoning_effort"]
    elif kind == "no_features":
        query.stylometry.features.clear()
    elif kind == "no_check":
        query.stylometry.checks.popitem()
    elif kind == "excluded_and_scored":
        query.hard_probes.excluded[next(iter(query.hard_probes.results))] = "truncated"
    elif kind == "bad_protocol":
        query.sampling_settings["api_mode"] = "messages"
    elif kind == "bad_param":
        query.sampling_settings["token_param"] = "maxOutputTokens"
    elif kind == "bad_limit":
        query.sampling_settings["min_tokens_single"] = True
    elif kind == "different_limit":
        query.sampling_settings["min_tokens_single"] = 16
    elif kind == "different_protocol":
        query.sampling_settings.update(api_mode="chat_completions", token_param="max_tokens")
    elif kind == "no_baseline":
        query.tokenizer.baseline_prompt_tokens = None
    elif kind == "tokenizer":
        query.tokenizer.available = False
    elif kind == "sparse":
        query.tokenizer.deltas = dict(list(query.tokenizer.deltas.items())[:9])
    elif kind == "tampered":
        query.tokenizer.deltas[next(iter(query.tokenizer.deltas))] += 1
    else:
        query.stylometry.checks = dict.fromkeys(query.stylometry.checks, "truncated")
    _, rank = rank_candidate_models(query, refs)
    assert rank[0].reference_gap is not None
    for optional in (True, False):
        assert assess_identification(rank, recheck_siblings=optional).model_id is None


def test_insufficient_candidate_never_reads_signing_key(tmp_path, monkeypatch):
    import sys

    from scripts import sign_library

    body = json.loads(LEGACY_BUNDLE.read_bytes())["payload"]
    src = tmp_path / "synthetic.json"
    src.write_text(json.dumps({k: body[k] for k in ("pack", "profiles")}))
    out = tmp_path / "release.json"
    monkeypatch.setattr(
        sys, "argv", ["sign", "--input", str(src), "--output", str(out), "--version", "2"]
    )
    monkeypatch.setattr(
        sign_library, "keyfile", lambda *a: pytest.fail("Publisher key should not be read")
    )
    with pytest.raises(LibraryError, match="insufficient_tasks"):
        sign_library.main()
    assert not out.exists()


def test_screening_reference_preserves_independent_drift_alert():
    ref = opus()
    query = next(p for p in decode_release(LEGACY_BUNDLE.read_bytes()).profiles if "haiku" in p.model_id)
    st, tok, sty, hard, tail = _compare_layers(query, ref, [ref], registry=True)
    assert sty["insufficient_tasks"]
    verdict = fuse_verification_verdict(st, tok, sty, query.protocol_dna, hard, tail)[0]
    assert verdict in {"FAKE_SPOOFED", "SUSPICIOUS_MODIFIED"}


@pytest.mark.parametrize("case", ["limited", "missing", "contradiction"])
async def test_real_enrollment_fails_before_write_for_incomplete_records(
    tmp_path, monkeypatch, case
):
    subject = VerityProbeEngine(registry=FingerprintRegistry(user_dir=tmp_path))
    p = opus()
    p.source = "user"
    if case != "limited":
        p.stylometry.checks = dict.fromkeys(p.stylometry.checks, "unknown")
    if case == "missing":
        p.stylometry.checks.popitem()
    elif case == "contradiction":
        p.hard_probes.excluded[next(iter(p.hard_probes.results))] = "truncated"

    async def preflight(ep):
        return {"ok": True}

    async def models(ep):
        return [p.model_id]

    async def collect(ep, **kw):
        return p.model_copy(deep=True), {}

    monkeypatch.setattr(subject.client, "preflight", preflight)
    monkeypatch.setattr(subject.client, "list_models", models)
    monkeypatch.setattr(subject, "collect_fingerprint", collect)
    monkeypatch.setattr(
        subject.registry, "save_profile", lambda *a, **kw: pytest.fail("Unexpected write")
    )
    ep = EndpointConfig(base_url="https://example.invalid", model=p.model_id, provider=p.provider)
    with pytest.raises(RuntimeError, match="基准任务不完整"):
        await subject.enroll_official(ep, family=p.family)
    assert not list(tmp_path.rglob("*.json"))
