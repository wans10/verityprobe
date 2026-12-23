"""Public files are generated only in temporary directories, entirely offline."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from typer.testing import CliRunner

import verityprobe.web.app as web
from benchmarks.five_family_blind import masked
from benchmarks.version_drift import sample
from verityprobe import cli
from verityprobe.config import PROVIDER_PRESETS
from verityprobe.models import HardProbeResult
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES, extract_stylometry_features
from verityprobe.public_registry import (
    MAX_BYTES,
    SubmissionError,
    audit_public,
    prepare_public,
    public_bytes,
)
from verityprobe.registry import FingerprintRegistry, _compute_profile_sha256, enrollment_id
from verityprobe.stats import compare_stylometry_profiles, compute_self_split_half_jsd

PRIVATE = "PRIVATE_ONLY_SENTINEL"


def sign(p):
    p.content_sha256 = _compute_profile_sha256(p)
    return p


def local(seed=23, provider="deepseek", name=None, depth="standard"):
    # Synthetic structure fixture. Never write this to the project's actual library.
    p = sample(seed, depth=depth)
    p.model_id = name or ("grok" if provider == "xai" else provider) + "-fixture"
    preset = PROVIDER_PRESETS[provider]
    p.family = preset["family"]
    p.provider = preset["provider"]
    p.profile_id = enrollment_id(p.family, p.model_id, p.depth)
    p.sampling_settings["api_mode"] = {"anthropic": "messages", "gemini": "generateContent"}.get(
        provider, "chat_completions"
    )
    p.self_jsd_baseline = compute_self_split_half_jsd(p.single_token)
    p.source = "user"
    p.created_at = datetime.now(UTC).isoformat()
    p.notes = p.display_name = PRIVATE
    p.protocol_dna.system_fingerprints = [PRIVATE]
    p.protocol_dna.echoed_models = [PRIVATE]
    p.protocol_dna.red_flags = [PRIVATE]
    p.stylometry.sample_outputs = {q.probe_id: PRIVATE for q in BEHAVIORAL_PROBES}
    p.stylometry.checks = dict.fromkeys(p.stylometry.sample_outputs, "pass")
    p.stylometry.features = extract_stylometry_features(p.stylometry.sample_outputs)
    p.hard_probes.scoring_version = 2
    for k in ("long_context_multi_needle", "adversarial_logic_trap"):
        p.hard_probes.results[k] = HardProbeResult(
            probe_id=k,
            label_en=PRIVATE,
            label_zh=PRIVATE,
            score=0.5,
            output_snippet=PRIVATE,
            checks_failed=[PRIVATE],
            latency_ms=22.5,
        )
    p.hard_probes.available = True
    p.hard_probes.avg_score = 0.5
    return sign(p)


def write(root, p, raw=None):
    path = root / p.family / (p.profile_id + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(public_bytes(p) if raw is None else raw)
    return path


@pytest.mark.parametrize("provider", list(PROVIDER_PRESETS))
def test_public_copy_keeps_only_required_observations(tmp_path, provider):
    src = local(provider=provider)
    before = src.model_dump_json()
    safe = prepare_public(src)
    assert PRIVATE not in safe.model_dump_json() and src.model_dump_json() == before
    assert safe.single_token == src.single_token
    assert compare_stylometry_profiles(src.stylometry, safe.stylometry)["similarity"] == 1
    assert not safe.stylometry.sample_outputs and not safe.protocol_dna.red_flags
    assert all(not r.output_snippet and not r.latency_ms for r in safe.hard_probes.results.values())
    assert prepare_public(safe) == safe
    write(tmp_path, safe)
    report, items = audit_public(tmp_path)
    assert report["accepted"] == len(items) == 1 and not report["provenance_verified"]
    assert items[0].source == "official"
    reg = FingerprintRegistry(tmp_path, tmp_path.parent / "none")
    (full,) = reg.reference_profiles()
    assert full.model_id == src.model_id
    full.notes = "modified object"
    assert not reg.reference_profiles()[0].notes


@pytest.mark.parametrize(
    "case",
    [
        "demo",
        "quick",
        "mock",
        "old",
        "wrong-provider",
        "id",
        "label",
        "deployment",
        "invalid-date",
        "missing-probe",
        "negative",
        "unaccounted",
        "wrong-trials",
        "unusable",
        "mixed",
        "template",
        "missing-settings",
        "mode",
        "tokenizer",
        "hard-score",
        "style",
        "baseline",
        "token-oscillation",
    ],
)
def test_invalid_profiles_rejected_even_with_recomputed_checksum(case):
    p = local()
    row = p.single_token["fruit_en"]
    if case == "demo":
        p.source = "demo"
    if case == "quick":
        p.depth = "quick"
    if case == "mock":
        p.provider = "mock"
    if case == "old":
        p.probe_pack_version = "0"
    if case == "wrong-provider":
        p.provider = "anthropic"
    if case == "id":
        p.profile_id = "different"
    if case == "label":
        p = local(name="qwen-relabelled")
    if case == "deployment":
        p = local(name="ep-202512121212")
    if case == "invalid-date":
        p.created_at = "not a timestamp"
    if case == "missing-probe":
        del p.single_token["fruit_en"]
    if case == "negative":
        row.counts = {"apple": 11, "orange": -1}
    if case == "unaccounted":
        row.counts = {"apple": 5}
    if case == "wrong-trials":
        row.total_trials = 30
    if case == "unusable":
        row.counts = {"service unavailable": 10}
    if case == "mixed":
        p.protocol_dna.mixed_backend_suspect = True
    if case == "template":
        p.protocol_dna.constant_template_suspect = True
    if case == "missing-settings":
        p.sampling_settings = {}
    if case == "mode":
        p.sampling_settings["api_mode"] = "messages"
    if case == "tokenizer":
        p.tokenizer.available = True
    if case == "hard-score":
        p.hard_probes.results["adversarial_logic_trap"].score = 1.01
    if case == "style":
        p.stylometry.features["arbitrary"] = 0.2
    if case == "baseline":
        p.self_jsd_baseline = {}
    if case == "token-oscillation":
        row.prompt_token_variants = [10, 11]
    with pytest.raises(SubmissionError):
        prepare_public(sign(p))


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "unknown",
        "nested",
        "secret",
        "raw",
        "tamper",
        "nan",
        "infinite",
        "bad-json",
        "large",
        "baseline",
        "float",
        "string",
        "bool",
        "name",
        "family",
        "symlink",
        "not-json",
        "hidden",
        "filename",
    ],
)
def test_bad_raw_file_not_loaded_or_reflected(tmp_path, case):
    root = tmp_path / "public"
    p = prepare_public(local())
    path = write(root, p)
    obj = json.loads(path.read_bytes())
    if case == "duplicate":
        path.write_bytes(b'{"family":"other",' + path.read_bytes()[1:])
    if case in ("unknown", "nested", "secret", "nan", "infinite", "float", "string", "bool"):
        if case == "unknown":
            obj["extra"] = PRIVATE
        if case == "nested":
            obj["tokenizer"]["extra"] = PRIVATE
        if case == "secret":
            obj["sampling_settings"]["api_key"] = "sk-" + PRIVATE * 3
        if case == "nan":
            obj["self_jsd_baseline"]["mean"] = float("nan")
        if case == "infinite":
            obj["self_jsd_baseline"]["mean"] = float("inf")
        if case == "float":
            obj["single_token"]["fruit_en"]["total_trials"] = 10.0
        if case == "string":
            obj["single_token"]["fruit_en"]["total_trials"] = "10"
        if case == "bool":
            obj["single_token"]["fruit_en"]["error_count"] = False
        path.write_text(json.dumps(obj))
    if case == "raw":
        write(root, local())
    if case == "tamper":
        p.created_at = "2025-01-01T00:00:00+00:00"
        write(root, p)
    if case == "bad-json":
        path.write_text("{" + PRIVATE)
    if case == "large":
        path.write_bytes(b" " * (MAX_BYTES + 1))
    if case == "baseline":
        p.self_jsd_baseline["mean"] += 0.01
        write(root, sign(p))
    if case == "name":
        p.notes = PRIVATE
        write(root, sign(p))
    if case == "family":
        path.parent.rename(root / "qwen")
    if case == "symlink":
        other = tmp_path / "copy.json"
        path.rename(other)
        path.symlink_to(other)
    if case == "not-json":
        path.rename(path.parent / "config.txt")
    if case == "hidden":
        path.parent.rename(root / ".versions")
    if case == "filename":
        path.rename(path.parent / (PRIVATE + ".json"))
    report, refs = audit_public(root)
    assert report["files"] == report["rejected"] == 1 and not refs
    assert not FingerprintRegistry(root, tmp_path / "local").list_profiles()
    assert PRIVATE not in json.dumps(report)


@pytest.mark.parametrize("case", ["model", "answers", "casefold"])
def test_conflicts_remove_both_but_keep_independent_file(tmp_path, case):
    a = prepare_public(local(name="neutral"))
    b = (
        prepare_public(local(54, provider="qwen", name="neutral"))
        if case == "model"
        else (
            prepare_public(local(name="other"))
            if case == "answers"
            else prepare_public(local(22, name="NEUTRAL"))
        )
    )
    write(tmp_path, a)
    if case == "casefold" and (tmp_path / b.family / (b.profile_id + ".json")).exists():
        # Cannot create both names on a case-insensitive filesystem.
        pytest.skip("case-insensitive filesystem")
    write(tmp_path, b)
    c = prepare_public(local(32, provider="glm"))
    write(tmp_path, c)
    result, refs = audit_public(tmp_path)
    assert [p.model_id for p in refs] == [c.model_id]
    assert result["rejected"] == 2 and result["accepted"] == 1


def test_age_and_account_alias_warn_without_provenance_claim(tmp_path):
    p = local(depth="deep")
    p.created_at = (datetime.now(UTC) - timedelta(days=45)).isoformat()
    p.protocol_dna.model_echo_mismatch = True
    write(tmp_path, prepare_public(sign(p)))
    report, _ = audit_public(tmp_path)
    assert report["accepted"] == 1
    assert {r["code"] for r in report["warnings"]} == {"review_age", "review_alias"}
    assert not report["provenance_verified"]


def test_cli_one_bad_file_fails_audit_without_printing_it(tmp_path):
    root = tmp_path / "official"
    root.mkdir()
    (root / ".gitkeep").write_text("\n")
    runner = CliRunner()
    args = ["audit-public", str(root), "--json"]
    assert json.loads(runner.invoke(cli.app, args).output)["files"] == 0
    (root / (PRIVATE + ".txt")).write_text(PRIVATE)
    r = runner.invoke(cli.app, args)
    assert r.exit_code == 1 and PRIVATE not in r.output
    assert json.loads(r.output)["rejected"] == 1


async def test_sanitized_web_and_cli_exports_match_without_overwrite(tmp_path, monkeypatch):
    reg = FingerprintRegistry(tmp_path / "official", tmp_path / "local")
    p = local()
    file = reg.save_profile(p)
    before = file.read_bytes()
    monkeypatch.setattr(cli, "FingerprintRegistry", lambda: reg)
    monkeypatch.setattr(web, "_get_registry", lambda: reg)
    runner = CliRunner()
    out = tmp_path / "out"
    args = ["export-public", p.profile_id, "--output-dir", str(out)]
    assert runner.invoke(cli.app, args).exit_code == 0
    path = out / p.family / (p.profile_id + ".json")
    safe = path.read_bytes()
    assert runner.invoke(cli.app, args).exit_code == 2 and path.read_bytes() == safe
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=web.app), base_url="http://test"
    ) as c:
        r = await c.get("/api/profiles/" + p.profile_id + "/public")
        assert r.status_code == 200 and r.content == safe and PRIVATE not in r.text
        assert (await c.get("/api/profiles/missing/public")).status_code == 404
        assert PRIVATE in (await c.get("/api/profiles/" + p.profile_id + "/download")).text
    assert file.read_bytes() == before
    assert (
        json.loads(runner.invoke(cli.app, ["audit-public", str(out), "--json"]).output)["accepted"]
        == 1
    )


def test_masked_queries_hide_truth():
    p = local()
    blind = masked(p)
    assert {blind.family, blind.display_name, blind.model_id} == {"unknown"}
    assert blind.profile_id == "held-out" and blind.single_token == p.single_token
