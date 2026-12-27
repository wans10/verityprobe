"""Signed count clues must stay separate from authentication and attribution."""

import io
import json
from itertools import combinations, product

import pytest
from rich.console import Console

from verityprobe import cli, engine
from verityprobe.count_conflict import count_conflict
from verityprobe.library import BUNDLED, decode_release
from verityprobe.models import EndpointConfig, SingleTokenDistribution
from verityprobe.report import report_to_json, report_to_markdown


@pytest.fixture
def refs():
    return list(decode_release(BUNDLED.read_bytes()).profiles)


def query(p):
    return p.model_copy(
        deep=True,
        update={
            "profile_id": "hidden",
            "model_id": "hidden",
            "family": "unknown",
            "source": "user",
            "provider": "openai_compat",
            "single_token": {
                k: SingleTokenDistribution(probe_id=k, counts={str(i + 1): 10}, total_trials=10)
                for i, k in enumerate(p.single_token)
            },
        },
    )


def test_all_directed_controls_and_missing_counts(refs):
    for target, claim in product(refs, repeat=2):
        q = query(target)
        check = count_conflict(q, claim, refs)
        if target.family == claim.family:
            assert check is None
            continue
        assert check == count_conflict(q, claim, refs[::-1])
        assert check["matched_family"] == target.family
        assert check["matching_references"] == 2
        assert check["claim_exact"] in (1, 2)
        assert check["common"] == 12
    for f in {p.family for p in refs}:
        q = query(next(p for p in refs if p.family == f))
        claim = next(p for p in refs if p.family != f)
        original = q.tokenizer.deltas
        for n in (1, 2, 3):
            for dropped in combinations(original, n):
                q.tokenizer.deltas = {k: v for k, v in original.items() if k not in dropped}
                clue = count_conflict(q, claim, refs)
                if n < 3:
                    assert clue["matched_family"] == f
                else:
                    assert clue is None


@pytest.mark.parametrize(
    "case",
    [
        "mixed",
        "missing",
        "template",
        "duplicate",
        "versions",
        "unsigned",
        "constant",
        "shift",
        "one",
        "unknown",
        "ambiguous",
        "unstable_ref",
        "spoofed_label",
        "offset",
        "partial_ref",
        "absent_family",
    ],
)
def test_refuse_spurious_count_evidence(case, refs):
    target, claim = refs[0], refs[2]
    q = query(target)
    if case == "mixed":
        q.protocol_dna.mixed_backend_suspect = True
    if case == "template":
        q.protocol_dna.constant_template_suspect = True
    if case == "missing":
        q.tokenizer.available = False
    if case == "duplicate":
        refs.append(target)
    if case == "versions":
        next(iter(refs[-1].single_token.values()))._release_version = 9
    if case == "unsigned":
        refs[1].single_token = query(target).single_token
    if case == "constant":
        q.tokenizer.deltas = dict.fromkeys(q.tokenizer.deltas, 45)
    if case == "shift":
        q.tokenizer.deltas = {k: v + 1 for k, v in q.tokenizer.deltas.items()}
    if case == "one":
        q.tokenizer.deltas["cjk_common"] += 1
    if case == "unknown":
        q.tokenizer.deltas["extra"] = 42
    if case == "ambiguous":
        refs[-1].tokenizer = q.tokenizer
    if case == "unstable_ref":
        refs[-1].protocol_dna.mixed_backend_suspect = True
    if case == "spoofed_label":
        claim.source = "user"
    if case == "offset":
        claim.tokenizer.deltas = {k: v + 50 for k, v in q.tokenizer.deltas.items()}
    if case == "partial_ref":
        refs[-1].tokenizer.deltas.pop("cjk_common")
    if case == "absent_family":
        refs = refs[2:]
    assert count_conflict(q, claim, refs) is None


@pytest.mark.parametrize("idx", [0, 2, 4])
async def test_signed_registry_verdict_and_blind_identity_unchanged(refs, idx, monkeypatch):
    client = engine.VerityProbeEngine()
    q = query(refs[0])
    calls = []

    async def preflight(ep):
        return {"ok": True}

    async def collect(ep, **kwargs):
        calls.append(ep.model)
        return q.model_copy(deep=True), dict(
            sampling_settings=q.sampling_settings,
            total_calls=203,
            usable_answers=180,
            rejected_answers=0,
            sample_errors=[],
            error_count=0,
            empty_count=0,
            within_scan={},
        )

    client.client.preflight = preflight
    client.collect_fingerprint = collect
    claim = refs[idx]
    ep = EndpointConfig(provider=claim.provider, model="hidden", base_url="https://example.invalid")

    async def run():
        return await client.verify_against_registry(
            ep, claimed_model=claim.model_id, candidate_profiles=refs
        )

    result = await run()
    assert calls == ["hidden"]
    monkeypatch.setattr(engine, "attach_count_conflict", lambda *args: None)
    before = await run()
    assert (
        result.verdict,
        result.identification,
        result.confidence,
        result.composite_similarity,
        result.layers,
    ) == (
        before.verdict,
        before.identification,
        before.confidence,
        before.composite_similarity,
        before.layers,
    )
    if idx == 0:
        assert "count_conflict" not in result.reference_info
        return
    if idx == 2:
        assert result.verdict == "INCONCLUSIVE" and result.similarity_status == "sampling_mismatch"
    assert (
        json.loads(report_to_json(result))["reference_info"]["count_conflict"]["matched_family"]
        == "openai"
    )
    assert "Token count conflict" in result.summary_en
    assert "分词计数冲突" in report_to_markdown(result)
    buf = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=buf, width=200))
    cli._render_report(result)
    assert "分词计数冲突" in buf.getvalue()
