"""Check complete-response observations and guards against invalid comparisons."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from rich.console import Console

from benchmarks.behavior_checks import Relay, fixed_examples
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig, HardProbeProfile, LLMResponse, StylometryProfile
from verityprobe.probes.behavior_checks import check_behavior, exclusion_reason
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES, extract_stylometry_features
from verityprobe.probes.hard_probes import evaluate_hard_probe
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import behavior_table, report_to_json, report_to_markdown
from verityprobe.stats import (
    compare_hard_probe_profiles,
    compare_stylometry_profiles,
    rank_candidate_models,
)

DIRECT = EndpointConfig(provider="mock", base_url="mock://direct", model="sim-gpt-flagship")
TARGET = DIRECT.model_copy(update={"base_url": "mock://relay"})


def engine(tmp_path, backend):
    registry = FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    return VerityProbeEngine(registry, UnifiedLLMClient(mock_backend=backend))


@pytest.mark.parametrize(
    ("probe", "response", "outcome"),
    [
        ("zh_explain", "HTTPS 会加密通信。", "pass"),
        ("zh_explain", "HTTPS uses encryption.", "fail"),
        ("zh_creative", "门开了。\n猫抬头！“醒了？”", "pass"),
        ("zh_creative", "门开了。\n猫抬头！", "fail"),
        ("zh_creative", "门开了。猫来了。灯灭了。还有一句", "fail"),
        ("zh_creative", "。。。", "fail"),
        ("math_solve", "x + y = 5 + 21 = 26.", "pass"),
        ("math_solve", r"\(x+y=\boxed{26}\)", "pass"),
        ("math_solve", "答案是 26。", "pass"),
        ("math_solve", "**Answer:** $25$", "fail"),
        ("math_solve", "x+y=26.1", "unknown"),
        ("math_solve", "x+y=2*6", "unknown"),
        ("math_solve", "x+y=2**6", "unknown"),
        ("math_solve", "x+y=26/2", "unknown"),
        ("math_solve", "x+y=26\nFinal answer: 27", "unknown"),
        ("math_solve", "x = 5, y = 21", "unknown"),
        ("edge_boundary", "1. a\n2. b\n3. c\n4. d", "pass"),
        ("edge_boundary", "- aa\n- bb\n- cc\n- ...", "fail"),
        ("edge_boundary", "1) a 2) b 3) c 4) d", "fail"),
        ("structured_compare", "|SQLite|PostgreSQL|\n|---|---|\n|A|B|", "pass"),
        ("structured_compare", "* sqlite\n* PostgreSQL", "pass"),
        ("structured_compare", "SQLite and PostgreSQL", "fail"),
        ("structured_compare", "- SQLite3\n- PostgreSQL", "fail"),
        ("code_func", "def is_palindrome(text):\n    return True", "fail"),
        ("code_func", "def is_palindrome(text):\n    '   '", "fail"),
        ("code_func", "def is_palindrome(:", "unknown"),
        ("code_func", "x" * 6001, "unknown"),
        ("future_prompt", "yes", "unknown"),
    ],
)
def test_observation(probe, response, outcome):
    assert check_behavior(probe, response) == outcome


def test_only_parse_code_and_never_execute_it(tmp_path):
    path = tmp_path / "side-effect"
    program = f"""Example
```python
from pathlib import Path
Path({str(path)!r}).touch()
def is_palindrome(text: str) -> bool:
    'Palindrome example.'
    return False
```"""
    assert check_behavior("code_func", program) == "pass"
    assert not path.exists()


@pytest.mark.parametrize(
    "text",
    ["Please wait 3 seconds", "服务排队中", "HTTP/1.1 503", "<HTML>busy", '{"error":{"code":429}}'],
)
def test_gateway_status_and_prose(text):
    assert exclusion_reason(LLMResponse(text=text)) == "service"
    assert (
        exclusion_reason(LLMResponse(text="The rate limit involves asynchronous requests.")) is None
    )
    assert (
        exclusion_reason(LLMResponse(text=" ", truncated=True, raw_error="clipped")) == "truncated"
    )
    assert exclusion_reason(LLMResponse(text=" ")) == "empty"
    assert exclusion_reason(LLMResponse(text="valid", raw_error="failed")) == "error"


def test_styles_require_the_same_set_of_completed_tasks():
    def profile(keys):
        texts = {pid: "same text" for pid in keys}
        return StylometryProfile(features=extract_stylometry_features(texts), sample_outputs=texts)

    for left, right in [("abc", "def"), ("ab", "ab"), ("abc", "abcd"), ("abc", "abd")]:
        result = compare_stylometry_profiles(profile(left), profile(right))
        assert not result["available"]
    result = compare_stylometry_profiles(profile("abc"), profile("cba"))
    assert result["available"] and result["similarity"] == 1.0


def test_hard_scores_require_a_pair_and_shared_long_context():
    a = evaluate_hard_probe("adversarial_logic_trap", "Total 53\nFINAL_ANSWER: 53")
    b = evaluate_hard_probe("strict_tool_call_schema", "{}")
    target = HardProbeProfile(
        results={a.probe_id: a}, long_context_prompt_tokens=100, available=True
    )
    ref = target.model_copy(deep=True)
    ref.long_context_prompt_tokens = 999
    assert not compare_hard_probe_profiles(target, ref)["available"]
    target.results[b.probe_id] = ref.results[b.probe_id] = b
    data = compare_hard_probe_profiles(target, ref)
    assert data["available"] and data["long_context_token_rel_diff"] is None
    ref.scoring_version += 1
    assert not compare_hard_probe_profiles(target, ref)["available"]


@pytest.mark.parametrize("scenario", ["clip_style", "clip_hard", "clip_both", "switch_clip_hard"])
@pytest.mark.parametrize("depth,calls", [("quick", 142), ("standard", 406), ("deep", 1008)])
async def test_unusable_layers_are_neither_a_mismatch_nor_a_clean_scan(
    tmp_path, scenario, depth, calls
):
    result = await engine(tmp_path, Relay(21191, scenario)).verify_live_ab(
        TARGET, DIRECT, depth=depth
    )
    assert result.verdict == "INCONCLUSIVE" and result.similarity_status == "insufficient_tasks"
    assert result.composite_similarity is None and result.confidence == 0
    assert result.probe_stats["total_calls"] == calls
    assert set(result.probe_stats["target"]["excluded_outputs"].values()) == {"truncated"}
    assert not result.probe_stats["official"]["excluded_outputs"]
    for layer in result.layers:
        if layer.name in {"stylometry", "hard_probes"}:
            skip = scenario == "clip_both" or ("hard" in scenario) == (layer.name == "hard_probes")
            assert layer.available != skip
            assert (layer.weight == 0.0) == skip
    assert not result.hard_probe_comparison or scenario == "clip_style"
    assert len(behavior_table(result)) == 6


async def test_independent_alerts_survive_missing_answers(tmp_path):
    e = engine(tmp_path, Relay(21191, "clip_both"))
    other = TARGET.model_copy(update={"model": "sim-deepseek-v3"})
    result = await e.verify_live_ab(other, DIRECT)
    assert result.verdict == "FAKE_SPOOFED"
    switched = await engine(tmp_path, Relay(21191, "switch_hard")).verify_live_ab(TARGET, DIRECT)
    assert switched.verdict == "FAKE_SPOOFED"


class PartialBackend(MockLLMBackend):
    async def complete(self, endpoint, prompt, **kw):
        response = await super().complete(endpoint, prompt, **kw)
        if endpoint == DIRECT:
            if kw["probe_id"] == "zh_creative":
                response.text = "Please wait 2 seconds"
            if kw["probe_id"] == "long_context_multi_needle":
                response.truncated = True
                response.text = "CLIPPED_SENTINEL"
            if kw["probe_id"] == "math_solve":
                response.text = "PRIVATE_SENTINEL " * 24 + "\nx + y = 23"
        return response


async def test_partial_reference_and_saved_checks_do_not_rescore_fragments(tmp_path):
    e = engine(tmp_path, PartialBackend(seed=21191))
    ref, _ = await e.enroll_official(DIRECT, family="openai")
    saved = e.registry.get_profile(ref.profile_id)
    assert saved == ref
    assert "CLIPPED_SENTINEL" not in saved.model_dump_json()
    assert saved.hard_probes.long_context_prompt_tokens is None
    assert saved.hard_probes.avg_score == 1 and len(saved.hard_probes.results) == 3
    assert "zh_creative" not in saved.stylometry.sample_outputs
    assert saved.stylometry.checks["zh_creative"] == "service"
    assert saved.stylometry.checks["math_solve"] == "fail"
    assert "23" not in saved.stylometry.sample_outputs["math_solve"]
    report = await e.verify_against_registry(TARGET)
    layers = {layer.name: layer for layer in report.layers}
    assert not layers["stylometry"].available
    assert layers["hard_probes"].details["num_tasks"] == 3
    assert layers["hard_probes"].details["ref_excluded"] == {
        "long_context_multi_needle": "truncated"
    }
    assert report.closest_models[0].stylometry_distance is None
    assert "PRIVATE_SENTINEL" not in report_to_json(report)
    assert ("明确给出 x + y = 26", "符合", "不符合") in behavior_table(report)


async def test_check_results_do_not_change_ranking_or_verdict(tmp_path):
    e = engine(tmp_path, MockLLMBackend(seed=21191))
    saved, _ = await e.collect_fingerprint(DIRECT, family="openai")
    target, _ = await e.collect_fingerprint(TARGET)
    original = rank_candidate_models(target, [saved])
    ref2 = saved.model_copy(deep=True)
    ref2.stylometry.checks = dict.fromkeys(saved.stylometry.checks, "fail")
    assert rank_candidate_models(target, [ref2]) == original
    reports = [
        await engine(tmp_path, MockLLMBackend(seed=21191)).verify_against_registry(
            TARGET, candidate_profiles=[ref]
        )
        for ref in (saved, ref2)
    ]
    assert behavior_table(reports[0]) != behavior_table(reports[1])
    assert reports[0].verdict == reports[1].verdict
    assert reports[0].composite_similarity == reports[1].composite_similarity


async def test_read_legacy_fingerprint_and_reject_changed_checks(tmp_path):
    e = engine(tmp_path, MockLLMBackend(seed=21191))
    fp, path = await e.enroll_official(DIRECT, family="openai")
    raw = json.loads(path.read_text())
    raw["stylometry"]["checks"]["zh_explain"] = "fail"
    path.write_text(json.dumps(raw))
    assert e.registry.get_profile(fp.profile_id) is None
    del raw["content_sha256"], raw["stylometry"]["checks"]
    del raw["hard_probes"]["scoring_version"], raw["hard_probes"]["excluded"]
    if not raw["sampling_settings"]:
        del raw["sampling_settings"]
    previous = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    raw["content_sha256"] = hashlib.sha256(previous.encode()).hexdigest()
    path.write_text(json.dumps(raw))
    old = e.registry.get_profile(fp.profile_id)
    assert old is not None and not old.stylometry.checks
    result = await e.verify_against_registry(TARGET)
    assert all(ref == "未记录" for _, _, ref in behavior_table(result))
    hard = next(layer for layer in result.layers if layer.name == "hard_probes")
    assert hard.details["scoring_mismatch"] and not hard.available


def test_mock_examples_include_indistinguishable_pairs():
    data = fixed_examples()
    assert data["pairs"] == 21 and len(data["identical"]) == 2
    assert all(
        set(row) == {p.probe_id for p in BEHAVIORAL_PROBES} for row in data["observations"].values()
    )


async def test_missing_scores_in_history_cli_and_markdown(tmp_path, monkeypatch):
    r = await engine(tmp_path, Relay(21191, "clip_both")).verify_live_ab(TARGET, DIRECT)
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(r)
    assert history.list_summaries()[0]["composite_similarity"] is None
    saved = history.get_report(r.report_id)
    assert saved.similarity_status == "insufficient_tasks"
    assert behavior_table(saved) == behavior_table(r)
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=210, force_terminal=False))
    cli._render_report(saved)
    for text in (report_to_markdown(saved), stream.getvalue()):
        assert "行为题逐项对照" in text and text.count("已截断") == 6
        assert "完整行为题或难题回答不足" in text
        assert all("—" in line for line in text.splitlines() if "跳过" in line)
    assert json.loads(report_to_json(saved))["composite_similarity"] is None


@pytest.mark.skipif(not shutil.which("node"), reason="Requires Node.js")
async def test_browser_displays_saved_and_legacy_observations(tmp_path):
    report = await engine(tmp_path, Relay(21191, "clip_both")).verify_live_ab(TARGET, DIRECT)
    script = """
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const report = JSON.parse(fs.readFileSync(0, "utf8"));
const el = {scrollIntoView(){},querySelectorAll(){return []},classList:{add(){},remove(){}}};
const document = {addEventListener(){},getElementById(){return el}};
const ctx = vm.createContext({document, report});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"),ctx);
const render = () => vm.runInContext("state.lang=lang; renderReport(report,'panel','job')",ctx);
const data = report.layers.find(l => l.name === 'stylometry').details;
for (const lang of ["zh", "en"]) {
    ctx.lang=lang;
    render();
    assert.ok(el.innerHTML.includes(lang==="zh" ? "行为题逐项对照" : "Behavioral observations"));
    assert.equal(el.innerHTML.split(lang==="zh" ? ">已截断<" : ">Truncated<").length,7);
    assert.match(el.innerHTML,/metric-val">—/);
}
data.checks[0].label_en = '<b>test</b>';
render();
assert.ok(el.innerHTML.includes("&lt;b&gt;test"));
delete data.checks;
render();
assert.ok(!el.innerHTML.includes("Behavioral observations"));
"""
    subprocess.run(
        ["node", "-e", script, str(Path(cli.__file__).parent / "web/static/app.js")],
        input=report_to_json(report),
        text=True,
        check=True,
    )
