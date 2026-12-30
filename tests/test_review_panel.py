"""Local control checks use fictional answer counts and never call a model."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy

import pytest
from test_answer_review import query
from test_release_three import expanded

from verityprobe import answer_review, review_panel
from verityprobe.coded import answer_code
from verityprobe.models import PROBE_PACK_VERSION, VerificationReport
from verityprobe.report import control_note, report_to_markdown

PANEL = "VERITYPROBE_REVIEW_PANEL"
PIN = "VERITYPROBE_REVIEW_SHA256"


def fixture():
    rows = answer_review._rows(query())
    controls = {}
    for n, name in enumerate(review_panel.MEMBERS):
        controls[name] = {
            k: dict(zip(row.counts, (6, 4), strict=True))
            if n == 0
            else {answer_code(k, "synthetic" + str(n)): 10}
            for k, row in rows.items()
        }
    return {"controls": controls, "format": review_panel.FORMAT, "pack": PROBE_PACK_VERSION}


def pin(tmp_path, monkeypatch, doc):
    data = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    f = tmp_path / "private-control.json"
    f.write_bytes(data)
    monkeypatch.setenv(PANEL, str(f))
    monkeypatch.setenv(PIN, hashlib.sha256(data).hexdigest())
    return f


def attach(q):
    report = VerificationReport(
        mode="registry",
        report_id="example",
        claimed_model=q.model_id,
        target_base_url="https://test.invalid",
        verdict="SUSPICIOUS_MODIFIED",
        confidence=0.47,
        composite_similarity=0.59,
        summary_en="Example.",
        summary_zh="示例。",
        probe_stats={
            "depth": "standard",
            "usable_answers": 180,
            "within_scan": {"available": True, "suspect": False},
        },
        reference_info={
            "matched_settings": True,
            "sampling_mismatch": False,
            "sampling_settings": q.sampling_settings,
            "direct_check": {"long_limit": 1024},
            "library_version": 3,
            "model_id": expanded()[0].model_id,
        },
    )
    answer_review.attach_answer_review(report, q)
    return report


def test_optional_status_and_no_leak(tmp_path, monkeypatch):
    monkeypatch.delenv(PANEL, raising=False)
    monkeypatch.delenv(PIN, raising=False)
    q = query()
    original = attach(q)
    assert original.reference_info["answer_review"]["corroboration"] == "disabled"
    doc = fixture()
    f = pin(tmp_path, monkeypatch, doc)
    report = attach(q)
    assert report.reference_info["answer_review"]["corroboration"] == "supported"
    rendered = report_to_markdown(report)
    assert "独立采集" in rendered and "separately collected" in rendered
    assert all(
        x not in rendered + report.model_dump_json() for x in [str(f), *review_panel.MEMBERS, "~"]
    )
    # This supplement must not change even the existing retest decision.
    report.reference_info["answer_review"]["corroboration"] = "disabled"
    for name in (
        "verdict",
        "confidence",
        "composite_similarity",
        "identification",
        "summary_zh",
        "summary_en",
        "reference_info",
        "red_flags",
    ):
        assert getattr(report, name) == getattr(original, name)
    doc["controls"][review_panel.MEMBERS[0]] = {
        k: {answer_code(k, "absent"): 10} for k in q.single_token
    }
    pin(tmp_path, monkeypatch, doc)
    assert "未能印证" in control_note(attach(q))
    f.write_bytes(b"{}")
    assert "未通过校验" in control_note(attach(q))


@pytest.mark.parametrize(
    "case",
    [
        "digest",
        "no_pin",
        "no_file",
        "symlink",
        "directory",
        "relative",
        "invalid_json",
        "large",
        "duplicates",
        "float",
        "bool",
        "bad_code",
        "negative",
        "raw",
        "unknown",
        "wrong_pack",
        "missing_control",
        "missing_question",
        "wrong_total",
        "duplicate_panel",
        "nested",
        "null",
    ],
)
def test_fail_closed(tmp_path, monkeypatch, case):
    doc = fixture()
    fields = doc["controls"]
    rows = fields[review_panel.MEMBERS[0]]
    first = next(iter(rows))
    keys = list(rows[first])
    if case == "missing_control":
        fields.pop(review_panel.MEMBERS[2])
    if case == "duplicate_panel":
        fields[review_panel.MEMBERS[2]] = rows
    if case == "unknown":
        doc["name"] = "unwanted"
    if case == "missing_question":
        del rows[first]
    if case == "wrong_pack":
        doc["pack"] = "different"
    if case in ("wrong_total", "float", "bool", "negative"):
        counts = {"wrong_total": (1, 1), "float": (6.0, 4), "bool": (True, 9), "negative": (-1, 11)}
        rows[first] = dict(zip(keys, counts[case], strict=True))
    if case in ("raw", "bad_code"):
        rows[first] = {"raw" if case == "raw" else "~" + "g" * 64: 10}
    if case == "duplicates":
        doc = json.dumps(doc).replace('"controls":', '"controls": {}, "controls":').encode()
    if case == "invalid_json":
        doc = b"\xff"
    if case == "nested":
        doc = b"[" * 2000 + b"]" * 2000
    if case == "large":
        doc = json.dumps(doc).encode() + b" " * review_panel.MAX_BYTES
    if case == "null":
        doc = b"null"
    f = pin(tmp_path, monkeypatch, doc)
    if case == "digest":
        monkeypatch.setenv(PIN, "f" * 64)
    if case == "no_pin":
        monkeypatch.delenv(PIN)
    if case == "no_file":
        monkeypatch.delenv(PANEL)
    if case == "relative":
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(PANEL, f.name)
    if case == "symlink":
        link = tmp_path / "link"
        link.symlink_to(f)
        monkeypatch.setenv(PANEL, str(link))
    if case == "directory":
        monkeypatch.setenv(PANEL, str(tmp_path))
    assert review_panel.corroborate({}, []) == "unavailable"


def test_duplicate_tie_missing_and_close_official():
    q = answer_review._rows(query())
    refs = [answer_review._rows(p) for p in expanded()]
    raw = json.dumps(fixture()).encode()
    controls = review_panel._decode(raw, hashlib.sha256(raw).hexdigest())
    check = review_panel._supports
    assert check(q, refs, controls) and check(q, refs, controls[::-1])
    assert not check(q, refs, controls[1:])
    assert not check(q, refs[1:], controls)
    for ref in refs:
        assert not check(ref, refs, controls)
    assert not check(q, [*refs[1:], deepcopy(q)], controls)
    assert not check(q, refs, [q, *controls[1:]])
    # Same distance with a different distribution must veto, regardless of order.
    tied = deepcopy(controls[0])
    for row in tied.values():
        row.counts = {k: 10 - v for k, v in row.counts.items()}
    assert not check(q, refs, [*controls[:3], tied])
    almost = deepcopy(q)
    for k in sorted(q)[:2]:
        almost[k] = controls[0][k]
    assert not check(q, refs, [almost, *controls[1:]])


def test_no_input_or_cross_check_without_retest(monkeypatch):
    def unexpected(*args):
        pytest.fail("read local panel without a retest")

    monkeypatch.setattr(review_panel, "corroborate", unexpected)
    model = expanded()[0]
    for sample, stable, expected in [(query(), False, "unavailable"), (model, True, "no_signal")]:
        v = answer_review.review(sample, model.model_id, stable=stable, local_controls=True)
        assert v.status == expected and v.corroboration is None
    assert answer_review.review(query(), model.model_id, stable=True).corroboration is None


def test_broken_history_cannot_assert_support(monkeypatch):
    monkeypatch.setattr(review_panel, "corroborate", lambda *_: "supported")
    r = attach(query())
    assert control_note(r)
    row = r.reference_info["answer_review"]
    for name, value in (
        ("changes_verdict", True),
        ("status", "unavailable"),
        ("corroboration", ["supported"]),
        ("same_samples", 1),
        ("uses_billing_counts", True),
    ):
        previous = row[name]
        row[name] = value
        assert not control_note(r)
        row[name] = previous
    r.reference_info["sampling_mismatch"] = True
    assert not control_note(r)


def extended():
    from test_settings_review import metered

    doc = metered()
    doc["format"] = review_panel.EXTENDED_FORMAT
    old, newest = review_panel.MEMBERS[0], review_panel.EXTENDED_MEMBERS[-1]
    assert newest == "doubao-seed-2-1-turbo-260628"
    for field in ("controls", "deltas"):
        doc[field][newest] = doc[field][old]
    doc["controls"][old] = {k: {answer_code(k, "unrelated"): 10} for k in doc["controls"][newest]}
    doc["deltas"][old] = {k: x + 8 for k, x in doc["deltas"][newest].items()}
    return doc


@pytest.mark.parametrize("reverse", [False, True])
async def test_extended_control_joins_deltas_without_disclosing_identity(
    tmp_path, monkeypatch, reverse
):
    from test_settings_review import profile, scan

    data = extended()
    if reverse:
        data["deltas"] = dict(reversed(data["deltas"].items()))
    else:
        data["controls"] = dict(reversed(data["controls"].items()))
    path = pin(tmp_path, monkeypatch, data)
    q = profile()
    report = await scan(monkeypatch, q)
    assert report.reference_info["settings_review"]["reason"] == "priority"
    assert report.verdict == "INCONCLUSIVE" and report.confidence == 0
    assert report.identification.model_id is None and report.composite_similarity is None
    assert report.probe_stats["total_calls"] == 203
    rendered = report.model_dump_json() + report_to_markdown(report)
    assert all(x not in rendered for x in [str(path), *review_panel.EXTENDED_MEMBERS])
    assert not re.search(r"~[0-9a-f]{64}", rendered)
    assert all(
        value not in rendered
        for rows in data["controls"].values()
        for row in rows.values()
        for value in row
    )
    assert attach(query()).reference_info["answer_review"]["corroboration"] == "supported"
    # Deliberately give a different competitor the correct meter.
    m = data["deltas"]
    first, fifth = review_panel.MEMBERS[0], review_panel.EXTENDED_MEMBERS[-1]
    m[first], m[fifth] = m[fifth], m[first]
    pin(tmp_path, monkeypatch, data)
    report = await scan(monkeypatch, q)
    assert report.reference_info["settings_review"]["corroboration"] == "no_support"
    assert report.verdict == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "case",
    [
        "wrong_format",
        "v2",
        "v1",
        "alias",
        "other_version",
        "missing_deltas",
        "missing_peer",
        "missing_meter",
        "only_alias",
        "unrelated",
        "duplicate_meter",
        "duplicate_control",
        "malformed_meter",
        "missing_answer",
        "raw",
        "unknown_version",
        "wrong_pin",
    ],
)
def test_reject_partial_or_ambiguous_extension(case, tmp_path, monkeypatch):
    d = extended()
    first, fifth = review_panel.MEMBERS[0], review_panel.EXTENDED_MEMBERS[-1]
    peers, meters = d["controls"], d["deltas"]
    if case == "wrong_format":
        d["format"] = []
    if case == "v1":
        d["format"] = review_panel.FORMAT
        del d["deltas"]
    if case == "v2":
        d["format"] = review_panel.METERED_FORMAT
    if case == "unknown_version":
        d["format"] = "verityprobe-review-v4"
    if case in ("alias", "other_version"):
        name = "doubao-seed-2.1-turbo" if case == "alias" else "doubao-seed-2-2-turbo-261215"
        for obj in (peers, meters):
            obj[name] = obj.pop(fifth)
    if case == "only_alias":
        del peers[first], meters[first]
    if case == "missing_deltas":
        del d["deltas"]
    if case == "missing_peer":
        del peers[fifth]
    if case == "missing_meter":
        del meters[fifth]
    if case == "duplicate_control":
        peers[fifth] = peers[first]
    if case == "duplicate_meter":
        meters[fifth] = meters[first]
    if case == "malformed_meter":
        meters[fifth][next(iter(meters[fifth]))] = True
    if case == "missing_answer":
        peers[fifth]["animal_en"] = {answer_code("animal_en", "bear"): 9}
    if case == "raw":
        peers[fifth]["animal_en"] = {"secret": 10}
    if case == "unrelated":
        peers["another"] = peers[first]
        meters["another"] = meters[first]
    pin(tmp_path, monkeypatch, d)
    if case == "wrong_pin":
        monkeypatch.setenv(PIN, "0" * 64)
    assert review_panel.corroborate({}, []) == "unavailable"


def test_extended_controls_cannot_rescue_tie_or_reuse(tmp_path, monkeypatch):
    rows = answer_review._rows(query())
    refs = [answer_review._rows(r) for r in expanded()]
    d = extended()
    first, fifth = review_panel.MEMBERS[0], review_panel.EXTENDED_MEMBERS[-1]
    q = d["controls"][fifth]
    d["controls"][first] = {k: {v: 10 - n for v, n in item.items()} for k, item in q.items()}
    pin(tmp_path, monkeypatch, d)
    assert review_panel.corroborate(rows, refs, deltas=d["deltas"][fifth]) == "no_support"
    d = extended()
    d["controls"][fifth] = {k: v.counts for k, v in rows.items()}
    pin(tmp_path, monkeypatch, d)
    assert review_panel.corroborate(rows, refs) == "no_support"


def test_extended_repeat_uses_distinct_official_control(tmp_path, monkeypatch):
    from test_repeat_check import _three_samples

    from verityprobe import repeat_check

    a, b, refs, legacy = _three_samples()
    doc = extended()
    fifth = review_panel.EXTENDED_MEMBERS[-1]
    doc["controls"][fifth] = legacy["controls"][review_panel.MEMBERS[0]]
    pin(tmp_path, monkeypatch, doc)
    assert repeat_check.control_support(a, b, refs)
    assert repeat_check.control_support(b, a, refs)
    doc["controls"][fifth] = {k: v.counts for k, v in a.single_token.items()}
    pin(tmp_path, monkeypatch, doc)
    assert not repeat_check.control_support(a, b, refs)
