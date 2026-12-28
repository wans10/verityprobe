"""Check unmetered retest leads without submitting a provider request."""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations

import httpx
import pytest
from test_reference_controls import PROMPTS, SECRET, endpoint, response
from test_release_three import expanded

from verityprobe import answer_review as ar
from verityprobe import engine
from verityprobe.coded import CodedRow, answer_code
from verityprobe.models import SingleTokenDistribution, TokenizerProfile
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.providers import UnifiedLLMClient
from verityprobe.report import report_to_markdown

OPTIONS = (
    "98 91",
    "94 93",
    "8 9",
    "heads tails",
    "正面 反面",
    "paper rock",
    "石头 布",
    "teal amber",
    "绛紫色 银灰色",
    "lima oslo",
    "铜陵 鹤岗",
    "裴 阮",
    "quince persimmon",
    "marten lynx",
    "fortran cobol",
    "x j",
    "february november",
    "venus uranus",
)

ANSWERS = {
    q.probe_id: pair.split()
    for q, pair in zip(get_probes_for_depth("standard")[0], OPTIONS, strict=True)
}


def query():
    q = expanded()[0].model_copy(deep=True)
    q.model_id = q.profile_id = q.display_name = "hidden"
    q.family = "unknown"
    q.source = "user"
    q.single_token = {
        k: SingleTokenDistribution(probe_id=k, counts=dict.fromkeys(pair, 5), total_trials=10)
        for k, pair in ANSWERS.items()
    }
    q.tokenizer = TokenizerProfile()
    return q


def test_normalization_and_opaque_equivalence():
    q = query()
    rows = ar._rows(q)
    assert rows and rows.keys() == ar.STANDARD
    assert all(x.counts == {answer_code(k, s): 5 for s in ANSWERS[k]} for k, x in rows.items())
    q.single_token = rows
    assert ar._rows(q) == rows
    bad = next(iter(rows))
    q.single_token[bad] = SingleTokenDistribution(**rows[bad].model_dump())
    assert ar._rows(q) is None


@pytest.mark.parametrize(
    "err",
    (
        "demo",
        "missing",
        "negative",
        "bool",
        "status",
        "count",
        "partial",
        "template",
        "mixed",
        "version",
        "unicode",
        "empty",
        "unknown",
        "depth",
    ),
)
def test_bad_input(err):
    sample = query()
    one = next(iter(sample.single_token.values()))
    if err == "demo":
        sample.source = "demo"
    if err == "missing":
        sample.single_token.pop(one.probe_id)
    if err == "negative":
        one.counts = {"7": 11, "8": -1}
    if err == "bool":
        one.counts = {"7": 9, "8": True}
    if err == "status":
        one.error_count = 1
    if err == "count":
        one.total_trials = 9
    if err == "partial":
        one.counts = {"7": 9}
    if err == "template":
        sample.protocol_dna.constant_template_suspect = True
    if err == "mixed":
        sample.protocol_dna.mixed_backend_suspect = True
    if err == "version":
        sample.probe_pack_version = "other"
    if err == "unicode":
        one.counts = {"not an integer": 10}
    if err == "empty":
        one.counts = {"": 10}
    if err == "unknown":
        one.probe_id = "x"
    if err == "depth":
        sample.depth = "quick"
    assert ar._rows(sample) is None


@pytest.mark.parametrize("stable", [None, False, 0, 1, "yes"])
def test_unstable(stable):
    assert ar.review(query(), "gpt-6-luna", stable=stable).reason == "stability"


def test_all_153_pairs_must_pass(monkeypatch):
    called = []

    def tail(_, group):
        called.append(group)
        return 0.001

    monkeypatch.setattr(ar, "_tail", tail)
    assert not ar._separated({}, ar.STANDARD)
    assert len(called) == 157
    assert Counter(ar.STANDARD - g for g in called[4:]) == Counter(
        frozenset(pair) for pair in combinations(ar.STANDARD, 2)
    )
    last = called[-1]
    monkeypatch.setattr(ar, "_tail", lambda _, g: 0.011 if g == last else 0.001)
    assert ar._separated({}, ar.STANDARD) == "two_omitted"


@pytest.mark.parametrize("n", [0.0, -1.0, float("nan"), float("inf"), 1.5, 0.0011])
def test_no_invalid_probability(monkeypatch, n):
    monkeypatch.setattr(ar, "_tail", lambda *_: n)
    assert ar._separated({}, ar.STANDARD) == "overall"


def test_no_siblings_accused():
    refs = expanded()
    for claim in refs:
        assert ar._review(claim, claim.model_id, refs).status == "no_signal"
    for a, b in combinations([p for p in refs if p.family == "google"], 2):
        assert ar._review(a, b.model_id, refs).status == "no_signal"
    assert ar._review(query(), "qwen", refs).status == "unavailable"
    assert ar._review(query(), refs[0].model_id, refs[1:]).status == "unavailable"
    assert ar._review(query(), refs[0].model_id, [refs[0]] * 4).status == "unavailable"


def test_source_neutral_and_unmetered():
    q = query()
    ref = expanded()[0]
    score = ar.review(q, ref.model_id, stable=True)
    assert score.status == "retest"
    q.single_token = ar._rows(q)
    assert all(isinstance(r, CodedRow) for r in q.single_token.values())
    q.tokenizer = ref.tokenizer
    q.model_id = ref.model_id
    q.family = ref.family
    assert ar.review(q, ref.model_id, stable=True) == score


async def test_integration_without_usage(monkeypatch):
    refs = expanded()
    ref = next(q for q in refs if q.model_id == "gpt-6-luna")

    async def scan(enabled):
        out = Counter()
        target = endpoint(ref, alias=True)
        target.api_mode = "responses"

        def serve(req):
            data = json.loads(req.content)
            message = data["input"]
            key = PROMPTS.get(message)
            out[key] += 1
            if key:
                return httpx.Response(
                    200, json={"status": "completed", "output_text": ANSWERS[key][out[key] % 2]}
                )
            payload = response(req, "openai").json()
            payload.pop("usage", None)
            return httpx.Response(200, json=payload)

        async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
            result = await engine.VerityProbeEngine(client=client).verify_against_registry(
                target,
                claimed_model=ref.model_id,
                candidate_profiles=refs,
                direct_check=enabled,
            )
        assert sum(out.values()) == 204
        return result

    report = await scan(True)
    assert report.reference_info["answer_review"]["status"] == "retest"
    assert "未使用接口用量" in report_to_markdown(report)
    assert SECRET not in report.model_dump_json()
    assert "answer_review" not in (await scan(False)).reference_info
    monkeypatch.setattr(engine, "attach_answer_review", lambda *args: None)
    control = await scan(True)
    for field in ("verdict", "confidence", "composite_similarity", "identification", "red_flags"):
        assert getattr(report, field) == getattr(control, field)
