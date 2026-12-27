"""A numerically unstable alert must remain visible without extra model calls."""

import io
import json
from copy import deepcopy

import pytest
from rich.console import Console

from benchmarks.version_drift import sample
from verityprobe import cli, engine, routing
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig
from verityprobe.report import report_to_json, report_to_markdown


def fixture():
    a, b = sample(15, rate=10), sample(10015)
    sh = engine._compare_layers(a, b, [b], registry=True)[0]
    joint = sh["routing"]["supplement"]["joint"]
    assert joint["suspect"] and joint["permutation_p"] == 0.006
    return a, b, sh


def test_precision_oracle_and_stable_order():
    a, b, sh = fixture()
    original = deepcopy(sh)
    info = routing.registry_precision(a, b, [b], sh)
    oracle = routing.routing_test(
        a.single_token,
        b.single_token,
        {},
        registry=True,
        supplemental=True,
        n_permutations=49999,
        seed=216,
    )
    assert info["joint_p"] == oracle["supplement"]["joint"]["permutation_p"]
    assert info["initial_joint_p"] == 0.006 and not info["alert_repeated"]
    assert info["seed"] == 216 and info["same_samples"]
    a.single_token = dict(reversed(a.single_token.items()))
    assert routing.registry_precision(a, b, [b], sh) == info
    assert sh == original


@pytest.mark.parametrize(
    "issue",
    [
        "weak",
        "history",
        "missing_p",
        "bad_p",
        "unstable",
        "time",
        "deep",
        "size",
        "counts",
        "contrast",
        "ordinary",
        "missing",
        "setting",
    ],
)
def test_skip_inapplicable_checks(issue, monkeypatch):
    a, b, sh = fixture()
    route = sh["routing"]
    extra = route["supplement"]
    if issue == "weak":
        sh["sufficient_data"] = False
    elif issue == "history":
        extra["method"] = "history"
    elif issue == "missing_p":
        del route["permutation_p"]
    elif issue == "bad_p":
        extra["permutation_p"] = float("nan")
    elif issue == "unstable":
        a.protocol_dna.mixed_backend_suspect = True
    elif issue == "time":
        sh["within_scan"] = {"suspect": True}
    elif issue == "deep":
        a.depth = "deep"
    elif issue == "size":
        b.single_token.pop(next(iter(b.single_token)))
    elif issue == "counts":
        next(iter(a.single_token.values())).total_trials = 99
    elif issue == "contrast":
        route["contrast"] = {}
    elif issue == "ordinary":
        extra["joint"]["suspect"] = False
    elif issue == "missing":
        del route["supplement"]
    elif issue == "setting":
        a.sampling_settings["reasoning_effort"] = "high"
    monkeypatch.setattr(
        routing, "routing_test", lambda *args, **kwargs: pytest.fail("Unexpected extra computation")
    )
    assert routing.registry_precision(a, b, [b], sh) is None


def test_repeated_alert_uses_only_observed_second_stage():
    zh, en = routing.precision_note(
        {
            "initial_joint_p": 0.006,
            "joint_p": 0.002,
            "alert_repeated": True,
            "initial_permutations": 999,
            "n_permutations": 49999,
        }
    )
    assert "仍触发告警" in zh and "reproduced the alert" in en
    assert "同一批" in zh and "same answers" in en


async def test_registry_report_keeps_warning_and_identity(tmp_path, monkeypatch):
    a, b, sh = fixture()
    app = engine.VerityProbeEngine()
    calls = []

    async def preflight(ep):
        calls.append("check")
        return {"ok": True}

    async def collect(ep, **kwargs):
        calls.append("collect")
        return a.model_copy(deep=True), {
            "total_calls": 203,
            "usable_answers": 180,
            "sample_errors": [],
            "error_count": 0,
            "empty_count": 0,
            "rejected_answers": 0,
            "within_scan": {},
            "sampling_settings": a.sampling_settings,
        }

    app.client.preflight = preflight
    app.collect_fingerprint = collect
    endpoint = EndpointConfig(model=b.model_id, provider="mock", base_url="mock://offline")

    async def run():
        return await app.verify_against_registry(endpoint, candidate_profiles=[b])

    report = await run()
    assert calls == ["check", "collect"]
    monkeypatch.setattr(engine, "registry_precision", lambda *args: None)
    before = await run()
    assert report.verdict == before.verdict == "SUSPICIOUS_MODIFIED"
    assert report.composite_similarity == before.composite_similarity
    assert report.confidence == before.confidence
    assert report.identification == before.identification
    assert report.layers == before.layers
    assert report.probe_stats["total_calls"] == 203
    assert report.layers[0].details["routing"] == sh["routing"]
    assert "49,999" in report.summary_zh and "did not reproduce" in report.summary_en
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    saved = store.get_report(report.report_id)
    assert "结果对置换次数敏感" in report_to_markdown(saved)
    raw = json.loads(report_to_json(saved))
    assert raw["reference_info"]["routing_precision"]["alert_repeated"] is False
    out = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out, width=250))
    cli._render_report(saved)
    assert "49,999" in out.getvalue()


@pytest.mark.parametrize("channel", ["direction", "extra"])
def test_precision_handles_individual_alerts(channel):
    a, b, short = fixture()
    route = short["routing"]
    extra = route["supplement"]
    selected = route if channel == "direction" else extra
    selected.update(suspect=True, permutation_p=0.001)
    snapshot = deepcopy(short)
    info = routing.registry_precision(a, b, [b], short)
    assert info["initial_direction_p"] == route["permutation_p"]
    assert info["initial_supplement_p"] == extra["permutation_p"]
    assert short == snapshot
