"""Fixed-budget A/B panels and paired replay controls."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from typer.testing import CliRunner

from benchmarks.focus_replay import TASKS, panels, samples
from benchmarks.live_focus import SlotRelay, evaluate, record
from verityprobe import cli
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.models import EndpointConfig
from verityprobe.probes.single_token import CONSTRAINED_PROBES, get_probes_for_depth
from verityprobe.providers import MockLLMBackend, UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.web.app import VerifyJobRequest, start_verify_job

MODEL = "sim-gpt-flagship"
ALTERNATE = "sim-deepseek-v3"


def ids(focused):
    return [p.probe_id for p in get_probes_for_depth("standard", focused=focused)[0]]


def test_fixed_subset_has_full_budget_and_checkable_controls():
    standard, a = get_probes_for_depth("standard")
    focused, b = get_probes_for_depth("standard", focused=True)
    assert len(standard) == 18 and a == 10
    assert len(focused) == len(set(focused)) == 12 and b == 15
    assert set(focused) < set(standard)
    assert len(standard) * a == len(focused) * b == 180
    assert set(ids(False)) - set(ids(True)) == {
        "coin_flip_en",
        "coin_flip_zh",
        "rps_en",
        "rps_zh",
        "planet_en",
        "num_1_10_en",
    }
    assert {p.lang for p in focused if p.probe_id in CONSTRAINED_PROBES} == {"en", "zh"}
    focused.clear()
    assert len(ids(True)) == 12


def endpoints():
    direct = EndpointConfig(base_url="mock://direct", model=MODEL, provider="mock")
    return direct.model_copy(update={"base_url": "mock://relay"}), direct


def registry(tmp_path):
    return FingerprintRegistry(tmp_path / "o", tmp_path / "u")


@pytest.mark.parametrize("depth", ["quick", "deep"])
async def test_reject_unsupported_depth_before_discovery_or_sampling(tmp_path, depth, monkeypatch):
    engine = VerityProbeEngine(registry(tmp_path))

    def fail(*args, **kwargs):
        pytest.fail("Unexpected client call")

    monkeypatch.setattr(engine.client, "list_models", fail)
    with pytest.raises(ValueError, match="standard"):
        await engine.verify_live_ab(*endpoints(), focused=True, depth=depth)
    for extra in ({"followup_ids": ids(True)[:6]}, {"tokenizer_only": True}):
        with pytest.raises(ValueError, match="initial"):
            await engine.collect_fingerprint(endpoints()[0], focused=True, **extra)


@pytest.mark.parametrize("focused", [True, False])
async def test_exact_plan_seen_by_both_endpoints_and_saved_reports(tmp_path, focused):
    class Capture(MockLLMBackend):
        calls = Counter()

        async def complete(self, endpoint, prompt, **kwargs):
            if kwargs["probe_kind"] == "single_token":
                self.calls[endpoint.base_url, kwargs["probe_id"]] += 1
            return await super().complete(endpoint, prompt, **kwargs)

    backend = Capture(seed=901)
    events = []
    async with UnifiedLLMClient(mock_backend=backend) as client:
        engine = VerityProbeEngine(registry(tmp_path), client)
        result = await engine.verify_live_ab(
            *endpoints(), focused=focused, progress_cb=events.append
        )
    n = 15 if focused else 10
    assert backend.calls == Counter(
        {(ep.base_url, k): n for ep in endpoints() for k in ids(focused)}
    )
    assert result.probe_stats["total_calls"] == 406
    assert events[-1]["done"] == events[-1]["total"] == 406
    details = result.layers[0].details
    assert details["paired_answers"] == 180 and details["coverage"] == 1
    assert details["num_probes"] == len(ids(focused))
    assert "enrollment_weighting" not in details
    assert result.identification is None
    store = HistoryStore(tmp_path / "history.json")
    store.add_report(result)
    assert store.get_report(result.report_id).layers[0].details == details
    assert store.list_summaries()[0].get("focused", False) == focused
    if focused:
        assert details["panel"] == {"name": "focused", "repeats": 15, "probe_ids": ids(True)}
        assert "12 题 × 15 次" in report_to_markdown(result)
        assert "12 prompts × 15 attempts" in report_to_json(result)
    else:
        assert "panel" not in details and "集中采样" not in report_to_markdown(result)


async def test_retest_is_a_separate_budget_and_stays_on_selected_prompts(tmp_path):
    backend = SlotRelay(1, MODEL, ALTERNATE, 5)
    async with UnifiedLLMClient(mock_backend=backend) as client:
        report = await VerityProbeEngine(registry(tmp_path), client).verify_live_ab(
            *endpoints(), focused=True, adaptive=True
        )
    details = report.layers[0].details
    followup = details["routing"]["followup"]
    assert set(followup["probe_ids"]) <= set(ids(True))
    assert len(followup["probe_ids"]) == 10 and followup["paired_answers"] == 100
    assert details["paired_answers"] == 180 and followup["calls"] == 200
    assert report.probe_stats["total_calls"] == 606


async def test_prior_standard_enrollment_still_usable_and_bursts_have_correct_schedule(tmp_path):
    target, direct = endpoints()
    reg = registry(tmp_path)
    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=544)) as client:
        prior, path = await VerityProbeEngine(reg, client).enroll_official(direct, depth="standard")
    original = path.read_bytes()
    assert set(prior.single_token) == set(ids(False))
    async with UnifiedLLMClient(mock_backend=MockLLMBackend(seed=18)) as client:
        report = await VerityProbeEngine(reg, client).verify_live_ab(
            target, direct, focused=True, pool_history=True, check_bursts=True
        )
    st = report.layers[0].details
    assert st["enrollment_weighting"] == "applied"
    assert st["burst"]["total_slots"] == 180 and st["burst"]["num_probes"] == 12
    assert st["routing"]["supplement"]["novelty"]["num_probes"] == 12
    assert report.probe_stats["total_calls"] == 406
    assert path.read_bytes() == original


async def test_invalid_short_answers_cannot_pass_even_if_repeated(tmp_path):
    class Queue(MockLLMBackend):
        async def complete(self, endpoint, prompt, **kwargs):
            response = await super().complete(endpoint, prompt, **kwargs)
            if kwargs["probe_kind"] == "single_token" and endpoint.base_url == "mock://relay":
                response.text = "Please wait"
            return response

    async with UnifiedLLMClient(mock_backend=Queue()) as client:
        report = await VerityProbeEngine(registry(tmp_path), client).verify_live_ab(
            *endpoints(), focused=True, check_bursts=True
        )
    assert report.verdict == "INCONCLUSIVE"
    assert report.probe_stats["target"]["rejected_answers"] == 180
    assert report.layers[0].details["burst"] == {"available": False}
    assert "12 题 × 15 次" in report.layers[0].summary_zh


async def test_narrower_panel_can_miss_drift_confined_to_omitted_tasks(tmp_path):
    variants = {
        "num_1_10_en": ("1", "9"),
        "planet_en": ("mars", "venus"),
        "coin_flip_en": ("heads", "tails"),
        "coin_flip_zh": ("正面", "反面"),
        "rps_en": ("paper", "rock"),
        "rps_zh": ("布", "石头"),
    }

    class Selective(MockLLMBackend):
        async def complete(self, endpoint, prompt, **kwargs):
            response = await super().complete(endpoint, prompt, **kwargs)
            key = kwargs["probe_id"]
            if kwargs["probe_kind"] == "single_token" and key in variants:
                response.text = variants[key][int(endpoint.base_url == "mock://relay")]
            return response

    labels = []
    for focused in (False, True):
        async with UnifiedLLMClient(mock_backend=Selective(seed=901)) as client:
            report = await VerityProbeEngine(registry(tmp_path), client).verify_live_ab(
                *endpoints(), focused=focused
            )
            labels.append(report.verdict)
    assert labels[0] in ("SUSPICIOUS_MODIFIED", "FAKE_SPOOFED")
    assert labels[1] == "VERIFIED_GENUINE"


async def test_web_and_cli_mode_validation_before_any_job():
    params = dict(target_base_url="mock://relay", target_api_key="test", target_model=MODEL)
    assert not VerifyJobRequest(**params).focused
    with pytest.raises(ValidationError):
        VerifyJobRequest(**params, focused="true")
    for bad in ({"mode": "registry"}, {"depth": "quick"}, {"depth": "deep"}):
        with pytest.raises(HTTPException, match="集中采样"):
            await start_verify_job(VerifyJobRequest(**params, **bad, focused=True))
    args = [
        "verify",
        "--base-url",
        "mock://relay",
        "--model",
        MODEL,
        "--api-key",
        "mock",
        "--focused",
    ]
    for extra in ([], ["--official-provider", "openai", "--depth", "deep"]):
        result = CliRunner().invoke(cli.app, [*args, *extra])
        assert result.exit_code != 0 and "标准档实时对照" in result.output


def test_paired_replay_keeps_missing_slots_separate_and_counts_losses():
    tasks = (*TASKS, "num10-random", "coin-flip", "color-favorite", "other")
    keys = [f"{task}.{lang}" for lang in ("en", "zh") for task in tasks]
    choices = panels(keys, ["en", "zh"], 56, "label")
    assert choices == panels(keys[::-1], ["en", "zh"], 56, "label")
    assert set(choices["random12"]) < set(choices["standard"])
    assert set(choices["focused"]) < set(choices["matched18"])
    direct = {k: [f"d{i}" for i in range(15)] for k in keys}
    primary = {k: [f"r{i}" for i in range(15)] for k in keys}
    other = {k: [""] + ["changed"] * 14 for k in keys}
    mask = [i % 7 == 0 for i in range(180)]
    for panel in choices.values():
        target, ref = samples(panel, direct, primary, other, mask)
        assert sum(r.total_trials for r in target.values()) == 180
        assert sum(r.total_trials for r in ref.values()) == 180
        assert sum(r.counts.get("changed", 0) + r.error_count for r in target.values()) == sum(mask)
        assert sum(r.error_count for r in target.values()) > 0
        assert all(t.startswith("d") for row in ref.values() for t in row.counts)
        assert all(not t.startswith("d") for row in target.values() for t in row.counts)
    with pytest.raises(ValueError):
        samples(keys[:11], direct, primary, other, mask)
    assert record("SUSPICIOUS_MODIFIED", "INCONCLUSIVE")["lost"] == 1


async def test_full_replay_uses_identical_independent_route_schedule():
    rows = await evaluate("original", 11, 1, [0, 100])
    assert len(rows) == 4
    for row in rows:
        assert row["trials"] == 1
        assert row["replacements"] == (203 if row["rate"] == 100 else 0)
        assert row["standard"] + row["gained"] - row["lost"] == row["focused"]


@pytest.fixture
def mock_service(tmp_path, monkeypatch):
    import verityprobe.web.app as web

    reg = registry(tmp_path)
    monkeypatch.setitem(
        cli.PROVIDER_PRESETS, "offline-focus", {"base_url": "mock://direct", "provider": "mock"}
    )
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(web, "_get_registry", lambda: reg)
    monkeypatch.setattr(cli, "VerityProbeEngine", lambda: VerityProbeEngine(reg))
    return web


def test_cli_focus_exports_correct_panel(mock_service, tmp_path):
    out = tmp_path / "verify.json"
    result = CliRunner().invoke(
        cli.app,
        [
            "verify",
            "--base-url",
            "mock://relay",
            "--provider",
            "mock",
            "--model",
            MODEL,
            "--api-key",
            "mock-key",
            "--official-provider",
            "offline-focus",
            "--official-key",
            "mock-key",
            "--focused",
            "--json-out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.read_text())
    assert payload["layers"][0]["details"]["panel"]["probe_ids"] == ids(True)
    assert payload["probe_stats"]["total_calls"] == 406


async def test_web_job_history_and_rendering(mock_service):
    import shutil
    import subprocess

    import httpx

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_service.app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "mock://relay",
                "target_api_key": "mock-key",
                "target_provider": "mock",
                "target_model": MODEL,
                "official_preset": "offline-focus",
                "official_api_key": "mock-direct",
                "focused": True,
                "depth": "standard",
            },
        )
        url = "/api/jobs/" + response.json()["job_id"]
        assert "completed" in (await client.get(url + "/events")).text
        payload = (await client.get(url + "/export?format=json")).json()
        assert payload["probe_stats"]["total_calls"] == 406
        assert payload["layers"][0]["details"]["panel"]["repeats"] == 15
        assert "集中采样" in (await client.get(url + "/export?format=markdown")).text
        items = (await client.get("/api/history")).json()["items"]
        assert items[0]["focused"] and items[0]["report_id"] == payload["report_id"]
    if not shutil.which("node"):
        pytest.skip("Node is needed for the offline renderer")
    code = r"""
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const els={};
const document={addEventListener(){},getElementById(id){
  return els[id]??={innerHTML:"",classList:{add(){},remove(){}},querySelectorAll(){return []},scrollIntoView(){}};
}};
const ctx=vm.createContext({document,...JSON.parse(fs.readFileSync(0,"utf8"))});
vm.runInContext(fs.readFileSync(process.argv[1],"utf8"),ctx);
for (const lang of ["zh","en"]) {
  ctx.lang=lang;
  vm.runInContext("state.lang=lang;state.history=items;renderHistoryTable();renderReport(report,'full')",ctx);
  const hint=lang==="zh"?"集中采样":"Focused";
  assert.ok(els.historyTableWrap.innerHTML.includes(hint));
  assert.ok(els.historyChart.innerHTML.includes(hint));
  assert.ok(els.full.innerHTML.includes(lang==="zh"?"12 题 × 15 次":"12 prompts × 15 attempts"));
}
"""
    subprocess.run(
        ["node", "-e", code, str(mock_service.STATIC_DIR / "app.js")],
        input=json.dumps({"items": items, "report": payload}),
        check=True,
        text=True,
    )


def test_sibling_labels_are_distinct_and_order_independent():
    from benchmarks.focus_replay import sibling_pairs

    labels = {"a": "qwen", "b": "qwen", "c": "qwen", "d": "glm"}
    choices = sibling_pairs(labels, 13)
    assert choices == sibling_pairs(dict(reversed(list(labels.items()))), 13)
    assert {x for x, _ in choices} == {"a", "b", "c"}
    assert all(a != b and labels[a] == labels[b] for a, b in choices)


async def test_reverse_controls_have_distinct_draws(monkeypatch):
    from benchmarks import live_focus

    seen = []

    class Recording(SlotRelay):
        def __init__(self, seed, claimed, substitute, rate):
            super().__init__(seed, claimed, substitute, rate)
            seen.append((seed, claimed))

    monkeypatch.setattr(live_focus, "SlotRelay", Recording)
    await evaluate("reverse", 111, 1, [0])
    assert len(seen) == 8 and len(set(seen)) == 4
    assert seen[::2] == seen[1::2]


@pytest.mark.parametrize("swap", [True, False])
def test_public_splits_are_disjoint_and_keep_missing_attempts(tmp_path, monkeypatch, swap):
    from benchmarks import focus_replay

    labels = ("openai/a", "deepseek/b", "deepseek/c")
    tasks = (*TASKS, "num10-random", "coin-flip", "color-favorite")
    path = tmp_path / "rows.jsonl"
    with path.open("w") as f:
        for name in labels:
            for lang in ("en", "zh"):
                for task in tasks:
                    for i in range(30):
                        f.write(
                            json.dumps(
                                dict(
                                    run_id="main-02",
                                    model=name,
                                    lang=lang,
                                    temperature=1,
                                    answer_class="valid" if i % 15 else "bad",
                                    rep=i,
                                    task_id=task,
                                    normalized=f"answer{i}",
                                )
                            )
                            + "\n"
                        )
    checks = []

    def capture(target, base):
        for k in target:
            assert target[k].counts.keys().isdisjoint(base[k].counts)
            assert target[k].error_count == base[k].error_count == 1
            assert ("answer16" in base[k].counts) == swap
            assert ("answer1" in target[k].counts) == swap
        checks.append(len(target))
        return "INCONCLUSIVE"

    monkeypatch.setattr(focus_replay, "verdict", capture)
    controls, changed = focus_replay.evaluate(
        path, ["en", "zh"], "original", 321, [0, 0, 10], swap=swap
    )
    assert controls["trials"] == 1 and changed["trials"] == 2
    assert len(checks) == 12
    assert changed["focused_inconclusive"] == changed["standard_inconclusive"] == 2
