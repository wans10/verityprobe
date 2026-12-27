"""Repeated long tasks on synthetic data only. No real keys, clients or releases."""

import json
from collections import Counter
from copy import deepcopy

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_pair_id import fixtures
from test_reference_controls import endpoint, response

from benchmarks.task_panels import reply, run, train
from verityprobe import library
from verityprobe.engine import VerityProbeEngine
from verityprobe.history import HistoryStore
from verityprobe.library import BUNDLED, LibraryError, canonical, decode_release
from verityprobe.models import FingerprintProfile, LLMResponse
from verityprobe.providers import UnifiedLLMClient
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.task_panel import (
    BEHAVIOR_IDS,
    FEATURES,
    GROUPS,
    TASKS,
    RoundSet,
    collect_panel,
    compare_panel,
    observe,
    task_limit,
    validate_panel,
)
from verityprobe.task_routing import TaskObservations
from verityprobe.updates import LibraryStore


def data():
    return json.loads(BUNDLED.read_bytes())["payload"]


@pytest.fixture
def signed(tmp_path, monkeypatch):
    # Use an ephemeral test key and re-sign the V2 seed locally.
    key = Ed25519PrivateKey.generate()
    monkeypatch.setattr(library, "PUBLIC_KEY", key.public_key().public_bytes_raw())

    def sign(body):
        return canonical({"payload": body, "signature": key.sign(canonical(body)).hex()})

    seed = tmp_path / "bundle"
    seed.write_bytes(sign(data()))
    store = LibraryStore(tmp_path, seed)
    body = data()
    body["version"] = 3
    body["task_panels"] = {
        r["model"]: train(r, i % 2, "outcomes") for i, r in enumerate(body["profiles"])
    }
    return body, store, sign


def test_rollback_anonymous_panel_and_cache_isolation(signed):
    body, store, sign = signed
    library.validate_for_signing(body)
    assert store.install(sign(body))["version"] == 3
    first = store.current().profiles[0]
    assert first._task_panel and "task_panel" not in first.model_dump_json()
    forged = FingerprintProfile.model_validate(
        dict(first.model_dump(), _task_panel=first._task_panel)
    )
    assert forged._task_panel is None
    first._task_panel.clear()
    assert store.current().profiles[0]._task_panel
    assert store.action("rollback")["version"] == 2
    assert all(p._task_panel is None for p in store.current().profiles)
    assert store.action("unpin")["version"] == 3
    assert all(p._task_panel for p in store.current().profiles)


@pytest.mark.parametrize(
    "defect",
    [
        "signature",
        "old",
        "extra",
        "missing",
        "new_id",
        "mixed",
        "unknown",
        "private",
        "base",
        "short",
        "radius",
        "bad_count",
        "bool",
        "range",
        "precision",
        "invalid_score",
        "bad_score_count",
        "bad_reason",
        "unpaired",
        "no_overlap",
        "missing_tasks",
        "bad_binding",
        "cache",
        "bad_distinct",
        "wrong_version",
        "no_variation",
        "impossible_hard_score",
    ],
)
def test_malformed_signed_panels_cannot_replace_existing_release(signed, defect):
    body, store, sign = signed
    panels = body["task_panels"]
    a, b = list(panels)[:2]
    panel = panels[a]
    tasks = panel["tasks"]
    row = tasks["zh_creative"]
    if defect == "old":
        body["version"] = 2
    if defect == "extra":
        panel["answers"] = []
    if defect == "missing":
        tasks.pop("math_solve")
    if defect == "new_id":
        panels["nonexistent"] = deepcopy(panel)
    if defect == "mixed":
        panels[a], panels[b] = panels[b], panels[a]
    if defect == "unknown":
        tasks["random"] = {}
    if defect == "private":
        row["response_id"] = "raw"
    if defect == "base":
        body["profiles"][0]["baseline_tokens"] += 1
    if defect == "short":
        row["center"].pop()
    if defect == "radius":
        row["radius"] = -1
    if defect == "bad_count":
        row["tokens"] = 0
    if defect == "bool":
        row["tokens"] = True
    if defect == "range":
        row["center"][0] = 1.5001
    if defect == "precision":
        row["center"][1] = 0.00001
    if defect == "invalid_score":
        row["scores"] = [True] * 3
    if defect == "bad_score_count":
        row["scores"].pop()
    if defect == "bad_reason":
        tasks["zh_creative"] = {"excluded": {"not_a_reason": 1}}
    if defect == "unpaired":
        del panels[b]
    if defect == "no_overlap":
        for i, pid in enumerate(sorted(BEHAVIOR_IDS)):
            panels[[a, b][i % 2]]["tasks"][pid] = {"excluded": {"service": 1}}
    if defect == "missing_tasks":
        for pid in sorted(BEHAVIOR_IDS)[:4]:
            tasks[pid] = {"excluded": {"truncated": 3}}
    if defect == "bad_binding":
        panel["binding"] = "0" * 64
    if defect == "cache":
        row.update(distinct=1, scores=[0, 0, 1])
    if defect == "bad_distinct":
        row["distinct"] = 4
    if defect == "wrong_version":
        body["profiles"][0]["scoring"] = 1
    if defect == "no_variation":
        for t in tasks.values():
            t["distinct"] = 1
    if defect == "impossible_hard_score":
        tasks["adversarial_logic_trap"]["scores"] = [0.55] * 3
    raw = sign(body)
    if defect == "signature":
        raw = raw.replace(b'"version":3', b'"version":4')
    with pytest.raises(LibraryError):
        store.install(raw)
    assert store.current().version == 2


@pytest.mark.parametrize(
    "invalid", [float("nan"), float("inf"), float("-inf"), True, -0.1, "1", None]
)
def test_numeric_types(invalid):
    row = data()["profiles"][0]
    panel = train(row, 0)
    panel["tasks"]["zh_creative"]["center"][2] = invalid
    with pytest.raises(ValueError):
        validate_panel(row, panel)


@pytest.mark.parametrize(
    ("expected", "changes"),
    [
        ("empty", {"text": ""}),
        ("truncated", {"truncated": True}),
        ("error", {"raw_error": "private"}),
        ("service", {"text": "Please wait 9 seconds"}),
        ("missing_usage", {"prompt_tokens": None}),
        ("meter_shift", {"prompt_tokens": 900}),
    ],
)
async def test_partial_task_dropped_no_retries_or_excerpts(expected, changes):
    row = data()["profiles"][0]
    order = []

    async def complete(probe):
        pid = probe.probe_id
        res = reply(pid, 0, len(order) // 10)
        order.append(pid)
        if len(order) == 1:
            res = res.model_copy(update=changes)
        return res

    panel = await collect_panel(row, complete)
    assert order == [t.probe_id for t in TASKS] * 3
    assert panel["tasks"][order[0]] == {
        "excluded": {expected: 3 if expected == "meter_shift" else 1}
    }
    assert not any(s in json.dumps(panel) for s in ("Example", "mock-", "private", "Please wait"))
    assert all("excluded" not in panel["tasks"][pid] for pid in order[1:10])


def test_full_answer_and_no_cross_prompt_or_id_replay():
    text = "a" * 350
    r = LLMResponse(text=text, prompt_tokens=10, response_id="unique")
    a = observe("zh_explain", r)
    b = observe("zh_explain", r.model_copy(update={"text": text + "中文。"}))
    assert a["score"] == 0 and b["score"] == 1 and a["style"] != b["style"]
    assert len(a["style"]) == len(FEATURES) == 20
    series = RoundSet()
    series.add("zh_explain", r)
    with pytest.raises(ValueError, match="replayed_response_id"):
        series.add("zh_explain", r)
    with pytest.raises(ValueError, match="cross_task_template"):
        series.add("math_solve", r.model_copy(update={"response_id": "different"}))
    obs = TaskObservations(capture_panel=True)
    obs.add("behavior", "zh_explain", r)
    obs.add("behavior", "math_solve", r)
    assert "panel_items" not in obs.summary()


@pytest.mark.parametrize("index", range(6))
async def test_task_only_requests_use_pair_controls(index):
    ref = decode_release(BUNDLED.read_bytes()).profiles[index]
    sent = []

    def receive(req):
        task = TASKS[len(sent) % 10]
        body = json.loads(req.content)
        cfg = body.get("generationConfig", body)
        assert "temperature" not in cfg
        assert cfg[ref.sampling_settings["token_param"]] == task_limit(ref.provider, task.probe_id)
        sent.append(task.probe_id)
        result = response(req, ref.provider)
        text = f"wire-response-{len(sent)}"
        return httpx.Response(
            200,
            json={
                **result.json(),
                "output_text": text,
                "content": [{"type": "text", "text": text}],
                "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            },
        )

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        with client.use_reference(endpoint(ref), ref, pair=True) as ep:

            async def call(t):
                return await client.complete(
                    ep,
                    t.prompt,
                    max_tokens=t.max_tokens,
                    temperature=t.temperature,
                    probe_id=t.probe_id,
                    probe_kind="behavioral" if t.probe_id in BEHAVIOR_IDS else "hard",
                )

            panel = await collect_panel(data()["profiles"][index], call)
    assert sent == [t.probe_id for t in TASKS] * 3
    assert "wire-response" not in json.dumps(panel)


@pytest.mark.parametrize("kind", ["behavior", "hard"])
@pytest.mark.parametrize(
    "case", ["clean", "different", "truncated", "clash", "single", "unstable", "format", "unknown"]
)
def test_direction_needs_repeated_checks_and_no_conflict(kind, case):
    rows = data()["profiles"]
    mode = "outcomes" if case != "format" else False
    a, b = (train(rows[i], i, mode) for i in (0, 1))
    ids = sorted(GROUPS[kind][0])
    items = {k: observe(k, reply(k, int(case != "clean"), 12, natural=mode)) for k in ids}
    if case == "truncated":
        items = {ids[0]: items[ids[0]]}
    if case == "clash":
        items[ids[-1]] = observe(ids[-1], reply(ids[-1], 0, 12))
    if case == "single":
        for k in ids[1:]:
            b["tasks"][k]["scores"] = a["tasks"][k]["scores"]
    if case == "unstable":
        for k in ids:
            b["tasks"][k]["scores"] = [0, 1, 1]
    if case == "unknown":
        for k in ids:
            items[k]["score"] = None
    result = compare_panel(kind, items, a, b)
    assert result["clue"] == (case == "different")
    assert result["shared"] == sum(
        result[k] for k in ("matching", "opposite", "conflict", "abstain")
    )


def test_template_controls_and_ambiguous_mocks():
    stats = run(seed=1253, n=12)
    for k, n in (("behavior", 6), ("hard", 4)):
        for tag in ("template", "extra_text", "random_format", "clipped"):
            assert not stats[f"{tag}_{k}"]["clues"]
        assert stats[f"outcomes_{k}"][f"clues{n}"] == 2
        assert stats[f"fixed_mocks_{k}"][f"clues{n}"] == 0


@pytest.mark.parametrize("drift", ["stable", "short", "counts"])
async def test_signed_panel_capture_budget_and_history(monkeypatch, tmp_path, drift):
    refs, q, ep = fixtures(0)
    a, b = refs[:2]
    for i, p in enumerate((a, b)):
        p._task_panel = train(data()["profiles"][i], i, "outcomes")
        for pid, result in q.hard_probes.results.items():
            p._task_panel["tasks"][pid]["tokens"] = result.prompt_tokens
        for row in p.single_token.values():
            row._release_version = 3
    for p in refs[2:]:
        for row in p.single_token.values():
            row._release_version = 3
    engine = VerityProbeEngine()
    calls = Counter()

    async def complete(ep, prompt, *, probe_id, probe_kind, **kw):
        calls[probe_kind] += 1
        if probe_kind in ("hard", "behavioral"):
            res = reply(probe_id, 1, 12, natural="outcomes")
            if probe_kind == "hard":
                res.prompt_tokens = q.hard_probes.results[probe_id].prompt_tokens
                if drift == "counts" and probe_id == "long_context_multi_needle":
                    res.prompt_tokens += 1000
            return res
        if probe_kind == "tokenizer":
            count = q.tokenizer.baseline_prompt_tokens + q.tokenizer.deltas.get(probe_id, 0)
            return LLMResponse(text="7", prompt_tokens=count)
        if probe_id == "preflight":
            return LLMResponse(text="7", prompt_tokens=10)
        dist = q.single_token[probe_id]
        calls[probe_id] += 1
        index = calls[probe_id] - 1
        # Cluster the minority answers at the end only in the drift control.
        if drift != "short":
            index = (index * 3) % 10
        return LLMResponse(text=list(Counter(dist.counts).elements())[index], prompt_tokens=50)

    monkeypatch.setattr(engine.client, "complete", complete)
    report = await engine.identify(ep, candidate_profiles=refs, signed_pair=True)
    assert report.probe_stats["total_calls"] == 203 and calls["single_token"] == 181
    assert calls["hard"] == 4 and calls["behavioral"] == 6
    assert report.verdict == "INCONCLUSIVE"
    task = report.reference_info["task_routing"]
    if drift == "short":
        assert task["reason"] == "incomparable" and "panel" not in task["behavior"]
        return
    if drift == "counts":
        assert task["hard"]["panel"]["count_shift"] and not task["hard"]["panel"]["clue"]
        assert "panel" not in task["hard"]["signals"]
        assert "已暂停逐题判断" in task["summary_zh"]
        return
    assert task["behavior"]["panel"]["clue"] and task["hard"]["panel"]["clue"]
    assert "panel" in task["hard"]["signals"]
    assert task["status"] == "clue"
    history = HistoryStore(tmp_path / "history.json")
    history.add_report(report)
    saved = history.get_report(report.report_id)
    assert "重复采样基准" in report_to_markdown(saved)
    assert not any(
        k in report_to_json(saved) for k in ("panel_items", "_task_panel", '"center"', ep.api_key)
    )


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("```json\n", "\n```"),
        ("~~~\n", "\n~~~"),
        ("<pre>", "</pre>"),
        ("", "\nGenerated by relay"),
        ("> ", ""),
        ("Result:\n", ""),
        ("<code>", "</code>"),
    ],
)
def test_wrapper_alone_cannot_supply_hard_votes(prefix, suffix):
    from verityprobe.probes.hard_probes import evaluate_hard_probe

    def wrapped(pid, i):
        r = reply(pid, 1, i, natural="outcomes")
        r.text = prefix + r.text + suffix
        return r

    row_a, row_b = data()["profiles"][:2]
    near = train(row_a, 1, "outcomes")
    rounds = RoundSet()
    for i in range(3):
        for t in TASKS:
            rounds.add(t.probe_id, wrapped(t.probe_id, i))
    far = rounds.panel(row_b)
    items = {k: observe(k, wrapped(k, 5)) for k in GROUPS["hard"][0]}
    result = compare_panel("hard", items, near, far)
    assert not result["clue"] and result["scored"] == 0
    pid = "multi_constraint_strict"
    assert items[pid]["score"] is None
    assert not evaluate_hard_probe(pid, wrapped(pid, 5).text).passed


@pytest.mark.parametrize(
    "text",
    [
        "FINAL_ANSWER: 53",
        "Here\nFINAL_ANSWER: 53\ntrailer",
        "a\nFINAL_ANSWER: 53\nFINAL_ANSWER: 54",
        "a\nFINAL_ANSWER: 53.0",
    ],
)
def test_ambiguous_logic_is_not_wrong_content(text):
    result = observe("adversarial_logic_trap", LLMResponse(text=text, prompt_tokens=50))
    assert result["score"] is None
