"""Test sibling retest suggestions without contacting an API or giving identity credit."""

import io
import json
import math
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from rich.console import Console
from test_pair_id import fixtures, offline

from verityprobe import cli, engine
from verityprobe import sibling_retest as retest
from verityprobe.coded import align
from verityprobe.history import HistoryStore
from verityprobe.report import report_to_json, report_to_markdown, sibling_evidence


def setup(index=0):
    refs, q, ep = fixtures(index)
    refs = [align(p, q) for p in refs]
    actual = refs[index]
    claim = next(x for x in refs if x.family == actual.family and x is not actual)
    short = engine._compare_layers(q, claim, refs, registry=True)[0]
    return refs, q, actual, claim, short


@pytest.mark.parametrize("index", range(6))
async def test_signed_comparison_is_advisory(index, monkeypatch, tmp_path):
    refs, q, ep = fixtures(index)
    actual = refs[index]
    other = next(p for p in refs if p.family == actual.family and p is not actual)
    eng = offline(monkeypatch, q)
    capture = eng.collect_fingerprint
    seen = []

    async def observe(*args, **kw):
        seen.append(kw["depth"])
        return await capture(*args, **kw)

    eng.collect_fingerprint = observe

    async def verify(references):
        return await eng.verify_against_registry(
            ep, claimed_model=other.model_id, candidate_profiles=references
        )

    report = await verify(refs)
    assert seen == ["standard"] and report.probe_stats["total_calls"] == 203
    lead = report.reference_info["sibling_retest"]
    assert lead["alternative"] == actual.model_id and lead["claim_p"] <= 0.002
    assert (
        lead["alternative_p"] >= 0.05 and lead["stable_prompts"] == 18 and lead["separation"] >= 3
    )
    assert lead["same_samples"] and "Retest against" in report.summary_en
    assert (await verify(refs[::-1])).reference_info["sibling_retest"] == lead
    hist = HistoryStore(tmp_path / "history.json")
    hist.add_report(report)
    saved = hist.get_report(report.report_id)
    assert json.loads(report_to_json(saved))["reference_info"]["sibling_retest"] == lead
    text = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=text, width=250))
    cli._render_report(saved)
    for out in (report_to_markdown(saved), text.getvalue()):
        assert "建议优先对照" in out and "18 次逐题移除" in out
        assert actual.model_id in out and "pair-test-key" not in out
    monkeypatch.setattr(engine, "sibling_retest", lambda *args, **kwargs: None)
    old = await verify(refs)
    assert "sibling_retest" not in old.reference_info
    assert (
        old.verdict,
        old.confidence,
        old.composite_similarity,
        old.layers,
        old.identification,
    ) == (
        report.verdict,
        report.confidence,
        report.composite_similarity,
        report.layers,
        report.identification,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "normal",
        "uncertain",
        "template",
        "incomplete",
        "counts",
        "missing",
        "unsigned",
        "third",
        "different_version",
        "missing_tasks",
        "shift",
        "config",
        "floor",
        "p",
        "nan",
        "echo_only",
        "both",
        "unknown",
        "mismatch",
        "weak",
        "unstable",
    ],
)
def test_no_extra_candidate_when_evidence_is_insufficient(bad, monkeypatch):
    refs, q, near, far, short = setup()
    verdict = "SUSPICIOUS_MODIFIED"
    if bad == "normal":
        verdict = "VERIFIED_GENUINE"
    elif bad == "uncertain":
        verdict = "INCONCLUSIVE"
    elif bad == "template":
        q.protocol_dna.constant_template_suspect = True
    elif bad == "incomplete":
        short["paired_answers"] = 179
    elif bad == "counts":
        q.tokenizer.deltas["digits_long"] += 1
    elif bad == "missing":
        refs.remove(near)
    elif bad == "unsigned":
        near.single_token = deepcopy(q.single_token)
    elif bad == "third":
        refs.append(near.model_copy(update={"profile_id": "third"}))
    elif bad == "different_version":
        next(iter(far.single_token.values()))._release_version = 500
    elif bad == "missing_tasks":
        near.stylometry.features.clear()
    elif bad == "shift":
        short["within_scan"] = {"suspect": True}
    elif bad == "config":
        q.sampling_settings = {**q.sampling_settings, "reasoning_effort": "high"}
    elif bad == "floor":
        short["excess_jsd"] = 0.0599
    elif bad == "p":
        short["permutation_p"] = 0.00201
    elif bad == "nan":
        short["permutation_p"] = math.nan
    elif bad == "echo_only":
        q.protocol_dna.echoed_models = [near.model_id]
        short["permutation_p"] = 0.45
    elif bad == "both":
        monkeypatch.setattr(
            retest, "sibling_check", lambda *a, **kw: {"available": True, "reason": "both"}
        )
    elif bad == "unknown":
        q.tokenizer.available = False
    elif bad == "mismatch":
        near.provider = "anthropic"
    elif bad == "weak":
        monkeypatch.setattr(retest, "separation", lambda *args: 2.999)
    elif bad == "unstable":
        monkeypatch.setattr(retest, "stable_direction", lambda *args: False)

    def forbid(*args, **kw):
        pytest.fail("unnecessary second comparison")

    assert retest.sibling_retest(q, far, refs, short, verdict, compare=forbid) is None


@pytest.mark.parametrize("p", [None, -1, 0, 0.04999, 1.001, math.nan, math.inf, True])
def test_unusable_alternative_p(p):
    refs, q, near, far, short = setup()

    def compare(*args, **kwargs):
        layers = engine._compare_layers(*args, **kwargs)
        layers[0]["permutation_p"] = p
        return layers

    assert retest.sibling_retest(q, far, refs, short, "FAKE_SPOOFED", compare=compare) is None


async def test_no_lead_on_clean_or_shifted_input(monkeypatch):
    refs, q, ep = fixtures(0)
    clean = await offline(monkeypatch, q).verify_against_registry(
        ep, claimed_model=refs[0].model_id, candidate_profiles=refs
    )
    assert "sibling_retest" not in clean.reference_info
    shifted = await offline(monkeypatch, q, shift=True).verify_against_registry(
        ep, claimed_model=refs[1].model_id, candidate_profiles=refs
    )
    assert "sibling_retest" not in shifted.reference_info
    for bad in [None, {}, {"alternative": "bad", "same_samples": True}]:
        clean.reference_info["sibling_retest"] = bad
        assert "18 次逐题移除" not in sibling_evidence(clean)


def test_disagreement_on_long_tasks_vetoes_retest(monkeypatch):
    refs, q, near, far, short = setup()
    monkeypatch.setattr(retest, "task_routing", lambda *a, **kw: {"status": "review"})
    assert (
        retest.sibling_retest(
            q, far, refs, short, "SUSPICIOUS_MODIFIED", compare=engine._compare_layers
        )
        is None
    )


@pytest.mark.skipif(not shutil.which("node"), reason="Requires node")
def test_sibling_display_is_bilingual_and_escaped():
    path = Path(__file__).resolve().parents[1] / "src/verityprobe/web/static/app.js"
    body = (
        path.read_text().split("function siblingPanel(", 1)[1].split("function renderReport(", 1)[0]
    )
    js = (
        """const assert=require('node:assert/strict'), state={lang:"zh"};
    const escapeHtml=s=>s.replaceAll('<','&lt;').replaceAll('>','&gt;');
    function siblingPanel("""
        + body
        + """
    const other="<sample>";
    const item={mode:"registry", verdict:"SUSPICIOUS_MODIFIED",reference_info:{
      sibling_check:{claim:"test",other,reason:"other",available:true},
      sibling_retest:{alternative:other,same_samples:true,stable_prompts:18,alternative_p:0.58}
    }};
    for (const compact of [false,true]) {
      for (const lang of ["en","zh"]){
        state.lang=lang;
        const html=siblingPanel(item,compact);
        assert.ok(html.includes(lang==="zh"?"建议优先对照":"Retest against"));
        assert.ok(!html.includes(other));
      }
    }
    item.verdict="INCONCLUSIVE";assert.ok(!siblingPanel(item).includes("Retest against"));
    item.verdict="FAKE_SPOOFED"; item.reference_info.sibling_retest.alternative_p=Infinity;
    assert.ok(!siblingPanel(item,true).includes("Retest against"));
    """
    )
    subprocess.run(["node", "-e", js], check=True)
