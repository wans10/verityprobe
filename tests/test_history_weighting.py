"""Data separation, quality gates and full-path checks for supplemental screening."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from benchmarks.history_weighting import public_blocks, simulations, summarize
from benchmarks.routing_simulation import ROUTES, HiddenUsage, endpoint
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import FingerprintProfile, ProtocolDNA, SingleTokenDistribution
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.routing import historical_answers, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict


def answers(a=7, b=3, count=12):
    return {
        f"test_{i}": SingleTokenDistribution(
            probe_id=f"test_{i}", counts={f"a{i}": a, f"b{i}": b}, total_trials=a + b
        )
        for i in range(count)
    }


def profile(label, **updates):
    return FingerprintProfile(
        profile_id=label,
        model_id="Ver-3",
        family="glm",
        provider="openai_compat",
        display_name=label,
        single_token=answers(),
        sampling_settings={
            "api_mode": "chat",
            "supports_temperature": True,
            "reasoning_effort": None,
        },
    ).model_copy(update=updates)


@pytest.mark.parametrize(
    "change",
    [
        {"provider": "mock"},
        {"provider": "anthropic"},
        {"source": "demo"},
        {"model_id": "ver-3"},
        {"model_id": "alias"},
        {"family": "unknown"},
        {"probe_pack_version": "0.1"},
        {"schema_version": "0.9"},
        {"sampling_settings": {}},
        {
            "sampling_settings": {
                "api_mode": "chat",
                "supports_temperature": False,
                "reasoning_effort": None,
            }
        },
        {"protocol_dna": ProtocolDNA(constant_template_suspect=True)},
        {"protocol_dna": ProtocolDNA(mixed_backend_suspect=True)},
    ],
)
def test_history_gates(change):
    assert historical_answers(profile("official"), [profile("old", **change)]) == {}


def test_conflict_rejection_and_selection_do_not_depend_on_live_answers():
    current = profile("live")
    good = profile("standard")
    deep = profile("deep", single_token=answers(18, 2))
    for candidates in [[deep, good], [good, deep]]:
        selected = historical_answers(current, candidates)
        assert selected == deep.single_token
        assert (
            historical_answers(profile("live", single_token=answers(2, 8)), candidates) == selected
        )
    assert not historical_answers(current, [current])
    assert not historical_answers(current, [deep, profile("conflict", family="kimi")])
    assert not historical_answers(current, [profile("low", single_token=answers(4, 1))])
    poor = profile("poor")
    for k in list(poor.single_token)[:3]:
        poor.single_token[k].error_count = 1
    assert not historical_answers(current, [poor])


def test_supplement_preserves_original_statistic_and_excludes_old_counts():
    t, r, old = answers(4, 6), answers(8, 2), answers(18, 2)
    group = {k: Counter(d.counts) for k, d in t.items()}
    baseline = routing_test(t, r, {"kimi": group})
    for history, method in [(None, "rare"), (old, "history")]:
        result = routing_test(t, r, {"kimi": group}, supplemental=True, history=history)
        extra = result.pop("supplement")
        assert result == baseline
        assert extra["method"] == method
        assert extra["threshold"] == 0.001 and extra["num_probes"] == 12
        assert extra["suspect"] == (extra["permutation_p"] <= 0.001)
        assert "family_direction" not in result
    for history in (t, r):
        with pytest.raises(ValueError, match="separate batches"):
            routing_test(t, r, supplemental=True, history=history)
    with pytest.raises(ValueError, match="first batch"):
        routing_test(t, r, supplemental=True, pilot_reference=old)


def test_no_extra_screen_for_quick_sparse_or_underpowered_permutations():
    for t, r, perms in [
        (answers(3, 2), answers(4, 1), 999),
        (answers(count=9), answers(2, 8, count=9), 999),
        (answers(), answers(2, 8), 998),
        (answers(5, 5), answers(5, 5), 999),
    ]:
        assert "supplement" not in routing_test(t, r, n_permutations=perms, supplemental=True)


def test_supplement_cannot_prove_substitution_or_override_data_quality():
    short = compare_single_token_profiles(answers(), answers())
    short["routing"] = routing_test(answers(), answers(), supplemental=True)
    short["routing"]["supplement"]["suspect"] = True
    short["routing"]["supplement"]["permutation_p"] = 0.001
    reply = fuse_verification_verdict(short, {}, {}, ProtocolDNA())
    assert reply[0] == "SUSPICIOUS_MODIFIED"
    assert reply[3][0].status == "warn"
    assert sum(row.weight for row in reply[3]) == pytest.approx(1)
    assert (
        fuse_verification_verdict(short, {}, {}, ProtocolDNA(), sampling_mismatch=True)[0]
        == "INCONCLUSIVE"
    )
    short["sufficient_data"] = False
    assert fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0] == "INCONCLUSIVE"


@pytest.mark.parametrize(("enroll", "seed", "label"), [(True, 5, "history"), (False, 8, "rare")])
async def test_live_warning_same_budget_and_snapshot(tmp_path, monkeypatch, enroll, seed, label):
    reg = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    direct = endpoint("official-gpt")
    if enroll:
        async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=50000)) as client:
            await VerityProbeEngine(reg, client).enroll_official(direct, depth="deep")
    original = reg.list_profiles
    reads = []

    def snapshot():
        reads.append(1)
        return original()

    monkeypatch.setattr(reg, "list_profiles", snapshot)
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=seed)) as client:
        engine = VerityProbeEngine(reg, client)
        collect = engine.collect_fingerprint

        async def checked(ep, **kwargs):
            assert reads == [1]
            return await collect(ep, **kwargs)

        monkeypatch.setattr(engine, "collect_fingerprint", checked)
        report = await engine.verify_live_ab(
            endpoint(ROUTES["mixed"]), direct, adaptive=True, use_enrollment=enroll
        )
    assert report.probe_stats["total_calls"] == 406
    assert report.verdict == "SUSPICIOUS_MODIFIED"
    details = report.layers[0].details
    screen = details["routing"]
    assert details["paired_answers"] == 180 and "followup" not in screen
    assert not screen["suspect"] and screen["supplement"]["suspect"]
    assert screen["supplement"]["method"] == label
    assert "补充检查" in report_to_markdown(report)
    assert "family_direction" not in report_to_json(report)
    if enroll:
        assert report.identification.reason == "distribution_shift"
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(report)
    assert store.get_report(report.report_id).layers[0].details["routing"] == screen


async def test_registry_never_reuses_the_reference_as_history(tmp_path):
    reg = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=50000)) as client:
        engine = VerityProbeEngine(reg, client)
        await engine.enroll_official(endpoint("official-gpt"), depth="deep")
        result = await engine.verify_against_registry(endpoint(ROUTES["genuine"]))
    assert result.probe_stats["total_calls"] == 203
    assert result.layers[0].details["routing"]["supplement"]["method"] == "rare"


def test_offline_splits_keep_missing_repetitions(tmp_path):
    path = tmp_path / "samples.jsonl"
    rows = [
        dict(
            model="openai/one",
            run_id="main-02",
            temperature=1,
            lang="en",
            task_id="p",
            rep=i,
            answer_class="valid" if i != 11 else "bad",
            normalized=f"v{i}",
        )
        for i in [0, 9, 10, 11, 19, 20, 29]
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    blocks, _ = public_blocks(path, ["en"])
    sample = blocks["openai/one"]["p.en"]
    assert [set(sample[i : i + 10]) for i in (0, 10, 20)] == [
        {"", "v0", "v9"},
        {"", "v10", "v19"},
        {"", "v20", "v29"},
    ]
    with path.open("a") as f:
        f.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        public_blocks(path, ["en"])


def test_paired_benchmark_no_loss_or_hidden_denominator():
    rows = summarize(
        simulations([("sim-qwen-max", "sim-glm-4")], 333, 2, [0, 10], "standard", True)
    )
    for r in rows:
        assert r["trials"] == 2
        assert r["before"] <= r["after"] <= r["trials"] - r["inconclusive"]
        assert r["gained"] == r["after"] - r["before"]
        assert r["lost"] == r["rare_lost"] == 0


async def test_history_opt_in_and_fallback_are_reported_without_more_calls(tmp_path):
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    direct = endpoint("official-gpt")

    async def run(**options):
        async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=18)) as client:
            engine = VerityProbeEngine(registry, client)
            rep = await engine.verify_live_ab(endpoint(ROUTES["mixed"]), direct, **options)
            assert rep.probe_stats["total_calls"] == 406
            return rep.layers[0].details

    fallback = await run(use_enrollment=True)
    assert fallback["enrollment_weighting"] == "no_compatible_profile"
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=21)) as client:
        await VerityProbeEngine(registry, client).enroll_official(direct, depth="standard")
    default = await run()
    assert default["routing"] == fallback["routing"]
    assert default["routing"]["supplement"]["method"] == "rare"
    assert "enrollment_weighting" not in default
    opt = await run(use_enrollment=True)
    assert opt["enrollment_weighting"] == "applied"
    assert opt["routing"]["supplement"]["method"] == "history"
    assert opt["routing"]["permutation_p"] == default["routing"]["permutation_p"]


async def test_invalid_mode_refused_before_jobs_or_network():
    from fastapi import HTTPException
    from pydantic import ValidationError
    from typer.testing import CliRunner

    from verityprobe.cli import app
    from verityprobe.web.app import VerifyJobRequest, start_verify_job

    params = dict(target_base_url="mock://target", target_api_key="mock", target_model="X")
    assert not VerifyJobRequest(**params).use_enrollment
    with pytest.raises(ValidationError):
        VerifyJobRequest(**params, use_enrollment="true")
    for bad in ({"mode": "registry"}, {"depth": "quick"}):
        req = VerifyJobRequest(**params, **bad, use_enrollment=True)
        with pytest.raises(HTTPException, match="历史指纹加权"):
            await start_verify_job(req)
    result = CliRunner().invoke(
        app,
        [
            "verify",
            "--base-url",
            "mock://target",
            "--api-key",
            "mock",
            "--model",
            "X",
            "--use-enrollment",
        ],
    )
    assert result.exit_code != 0 and "实时对照" in result.output


def test_supplemental_null_probability_matches_independent_exact_oracle():
    # Each prompt has one rare answer among 20 observations. All ten land
    # in the target with probability 2**-10 in an independent label shuffle.
    t, r = answers(9, 1, 10), answers(10, 0, 10)
    for history in [None, answers(8, 2, 10)]:
        result = routing_test(t, r, n_permutations=49999, supplemental=True, history=history)
        assert result["supplement"]["permutation_p"] == pytest.approx(2**-10, abs=0.0006)


def test_web_weighting_and_bursts_only_in_live_standard_and_deep(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    from verityprobe.web.app import STATIC_DIR

    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline UI test")
    html = (Path(STATIC_DIR) / "index.html").read_text()
    assert '<input id="vEnrollment" type="checkbox" />' in html
    assert '<input id="vFocus" type="checkbox" />' in html
    assert '<input id="vBurst" type="checkbox" />' in html
    assert '<input id="vPool" type="checkbox" disabled />' in html
    assert '<input id="iRecheck" type="checkbox" autocomplete="off" />' in html
    code = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const elements={}, jobs=[];
let mode="live_ab", boot;
function element(id) {
  return elements[id] ??= {checked:false,disabled:false,value:"",listeners:{},
    addEventListener(name, fn){ this.listeners[name]=fn; },
    classList:{add(){}, remove(){}, toggle(){}}, querySelectorAll(){return []}};
}
const document={getElementById:element,querySelectorAll(){return []},
  querySelector(){return {value:mode};},addEventListener(name,cb){boot=cb;}};
const ctx=vm.createContext({document,fetch:async (url,init)=>{
  if(url==="/api/jobs/verify" || url==="/api/jobs/identify"){
    jobs.push(JSON.parse(init.body));
    throw new Error("offline form check");
  }
  return {ok:true,json:async()=>({})};
}});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
vm.runInContext("loadProfiles=loadHistory=loadPresets=()=>{}",ctx);
const depth=element("vDepth"),option=element("vEnrollment"),burst=element("vBurst");
const pool = element("vPool"),focus=element("vFocus");
depth.value="standard";
boot();
async function submit(expected,expectedBurst=false,expectedPool=false,expectedFocus=false) {
  await element("verifyForm").listeners.submit({preventDefault(){}});
  const request=jobs.at(-1);
  assert.equal(request.use_enrollment,expected);
  assert.equal(request.focused,expectedFocus);
  assert.equal(request.check_bursts,expectedBurst);
  assert.equal(request.pool_history,expectedPool);
  assert.equal(request.adaptive,false);
}
(async()=>{
  await submit(false);
  focus.checked=true;
  await submit(false,false,false,true);
  mode="registry"; await submit(false);
  mode="live_ab"; focus.checked=false;
  burst.checked=true;
  await submit(false,true);
  assert.ok(pool.disabled);
  option.checked=true; option.listeners.change();
  assert.ok(!pool.disabled);
  await submit(true,true);
  pool.checked=true; await submit(true,true,true);
  option.checked=false; option.listeners.change(); await submit(false,true);
  assert.ok(pool.disabled && !pool.checked);
  option.checked=true; option.listeners.change(); pool.checked=true;
  focus.checked=true; await submit(true,true,true,true);
  depth.value="quick"; depth.listeners.change();
  assert.ok(focus.disabled && !focus.checked);
  assert.ok(option.disabled && burst.disabled && pool.disabled); await submit(false);
  depth.value="deep"; depth.listeners.change(); await submit(true,true);
  assert.ok(focus.disabled);
  pool.checked=true; await submit(true,true,true);
  mode="registry"; await submit(false);
  const iDepth=element("iDepth"), recheck=element("iRecheck");
  async function identify(value, expected){
    iDepth.value=value; iDepth.listeners.change();
    await element("identifyForm").listeners.submit({preventDefault(){}});
    assert.equal(jobs.at(-1).recheck_siblings,expected);
  }
  await identify("standard",false);
  recheck.checked=true; await identify("standard",true);
  await identify("deep",true);
  await identify("quick",false);
  assert.ok(recheck.disabled && !recheck.checked);
  await identify("standard",false);
})().catch(err=>{ console.error(err);process.exitCode=1; });
"""
    subprocess.run(["node", "-e", code, str(STATIC_DIR / "app.js")], cwd=tmp_path, check=True)


def test_history_weights_prioritize_repeatable_prompts_and_unseen_answers():
    from verityprobe.routing import _history_weights

    concentrated = answers(9, 1)["test_0"]
    dispersed = SingleTokenDistribution(
        probe_id="test_0", counts={str(i): 1 for i in range(10)}, total_trials=10
    )
    unseen, once, common = _history_weights(concentrated, ["new", "b0", "a0"])
    assert unseen > once > common > 0
    assert once == pytest.approx(unseen / 21)
    assert unseen == pytest.approx((10 / 12) * (0.82**0.25))
    assert 0 < _history_weights(dispersed, ["new"])[0] < unseen


@pytest.mark.parametrize(
    "bad_row",
    [
        {"counts": {}},
        {"counts": {"bad": 0}},
        {"counts": {"bad": 0, "good": 10}},
        {"counts": {"bad": -1, "good": 11}},
        {"counts": {" ": 1, "good": 9}},
        {"counts": {"x": 7}, "total_trials": 7},
        {"counts": {"x": 8}, "total_trials": 11},
        {"probe_id": "wrong"},
        {"error_count": 1},
        {"error_count": -1},
    ],
)
def test_invalid_prior_cannot_change_default_result(bad_row):
    t, r = answers(7, 3), answers(8, 2)
    expected = routing_test(t, r, supplemental=True)
    assert expected["supplement"]["method"] == "rare"
    # Leave 9/12 usable prompts, just under the required 80% coverage.
    prior = answers()
    for key in list(prior)[:3]:
        prior[key] = prior[key].model_copy(update=bad_row)
    assert not historical_answers(profile("direct"), [profile("old", single_token=prior)])
    for history in (prior, {}, dict(list(answers().items())[:9])):
        assert routing_test(t, r, supplemental=True, history=history) == expected


def test_copied_rows_with_shared_live_counts_are_not_independent():
    t, r = answers(), answers()
    for current in (t, r):
        prior = answers()
        prior["test_0"] = current["test_0"].model_copy()
        with pytest.raises(ValueError, match="separate batches"):
            routing_test(t, r, supplemental=True, history=prior)


def test_history_counts_use_matching_prompts_and_include_repeated_and_constant_answers():
    t, r, h = answers(7, 3), answers(6, 2), answers(9, 1)
    for k in t:
        # The same answer on a different prompt must not affect membership.
        i = int(k.split("_")[1])
        h[k].counts = {f"a{i}": 9, f"b{(i + 1) % 12}": 1}
    t["test_0"].counts = {"constant": 10}
    r["test_0"].counts = {"constant": 8}
    del h["test_1"]
    t["test_2"] = answers(4, 3)["test_2"]
    report = routing_test(t, r, supplemental=True, history=h)
    extra = report["supplement"]
    assert extra["num_probes"] == 9 and extra["weighting"] == "repeatability"
    assert extra["novelty"] == {
        "num_probes": 10,
        "target_unseen": 10 + 9 * 3,
        "target_total": 100,
        "ref_unseen": 8 + 9 * 2,
        "ref_total": 80,
    }
    short = compare_single_token_profiles(t, r)
    short["routing"] = report
    result = fuse_verification_verdict(short, {}, {}, ProtocolDNA())
    assert "中转端占 37/100，在官方对照占 26/80" in result[3][0].summary_zh
    assert "37/100 valid relay answers and 26/80 reference" in result[3][0].summary_en
    extra.pop("novelty")
    legacy = fuse_verification_verdict(short, {}, {}, ProtocolDNA())
    assert result[:3] == legacy[:3]
    assert "历史指纹未记录" not in legacy[3][0].summary_zh


@pytest.fixture
async def weighted_report(tmp_path):
    direct = endpoint("official-gpt")
    registry = FingerprintRegistry(tmp_path / "o", tmp_path / "u")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=21)) as client:
        await VerityProbeEngine(registry, client).enroll_official(direct, depth="standard")
    async with UnifiedLLMClient(mock_backend=HiddenUsage(seed=18)) as client:
        report = await VerityProbeEngine(registry, client).verify_live_ab(
            endpoint(ROUTES["mixed"]), direct, use_enrollment=True
        )
    assert report.probe_stats["total_calls"] == 406
    return report


def test_history_novelty_in_exports_and_cli(weighted_report, monkeypatch):
    import io

    from rich.console import Console

    from verityprobe import cli

    report = weighted_report
    exported = report_to_json(report)
    details = json.loads(exported)["layers"][0]["details"]
    counts = details["routing"]["supplement"]["novelty"]
    assert counts["num_probes"] == 18
    assert counts["target_total"] == counts["ref_total"] == 180
    assert all(type(v) is int for v in counts.values())
    stream = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=stream, width=500, force_terminal=False))
    cli._render_report(report)
    for rendered in [stream.getvalue(), report_to_markdown(report), exported]:
        assert f"中转端占 {counts['target_unseen']}/180" in rendered
        assert f"官方对照占 {counts['ref_unseen']}/180" in rendered
        assert "正常波动" in rendered


def test_history_novelty_in_both_web_languages(weighted_report):
    import shutil
    import subprocess

    from verityprobe.web.app import STATIC_DIR

    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline UI test")
    code = r"""
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict");
const report=JSON.parse(fs.readFileSync(0,"utf8"));
const el={classList:{remove(){}},scrollIntoView(){}};
const document={addEventListener(){},getElementById:()=>el};
const ctx=vm.createContext({document,report});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
const n=report.layers[0].details.routing.supplement.novelty;
for (const lang of ["zh","en"]) {
  ctx.lang=lang;
  vm.runInContext("state.lang=lang;renderReport(report,'result')",ctx);
  const layer=el.innerHTML.split('class="layer-desc">')[1].split("</p>")[0];
  assert.ok(layer.includes(n.target_unseen+"/"+n.target_total));
  assert.ok(layer.includes(n.ref_unseen+"/"+n.ref_total));
  assert.ok(layer.includes(lang==="zh"?"正常波动":"Normal variation"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(STATIC_DIR / "app.js")],
        check=True,
        input=report_to_json(weighted_report),
        text=True,
    )
