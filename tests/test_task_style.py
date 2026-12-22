"""Small offline fixtures for the independent task-style benchmark."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from benchmarks import task_style as task


def row(index, language="en", code=False, math=False):
    def chat(tag):
        return [
            {"role": role, "content": [{"type": "text", "text": text}]}
            for role, text in (
                ("user", f"PROMPT {index}"),
                ("assistant", f"PRIVATE {index} {tag} " + tag * 240),
            )
        ]

    return {
        "model_a": "left",
        "model_b": "right",
        "language": language,
        "category_tag": {"math_v0.1": {"math": math}},
        "is_code": code,
        "evaluation_session_id": f"id{index}",
        "conversation_a": chat("a"),
        "conversation_b": chat("b"),
    }


def pairs(prefix, count=100):
    names = ("X", "Y", "Z", "W")
    styles = ("# First\n\n- the and  ", "。这是一项说明！", "### 4. Example\n\n```\n", "a\nb\nc\n")
    for i in range(count):
        key = f"{prefix}{i}"
        a, b = i % 4, (i + 1) % 4
        yield task.arena.digest(key), names[a], styles[a] * 14 + key, names[b], styles[b] * 14 + key


def test_tasks_are_disjoint_and_existing_tags_remain_unchanged():
    mixed = row(1, "zh-Hant", code=True, math=True)
    assert task.arena.tags_for(mixed) == ["zh", "code", "math"]
    assert task.classify(mixed) == ["code"]
    assert task.classify(row(1, "zh", math=True)) == ["math"]
    assert task.classify(row(1, "zh-Hant")) == ["zh"]
    assert task.classify(row(1, "en")) == ["en"]
    assert task.classify(row(1, "ru")) == []


def test_shared_filter_rejects_session_prompt_or_answer_from_another_shard():
    prior = row(1)
    opts = dict(classify=task.classify, sessions=set(), seen=set())
    task.arena.collect([prior], **opts)
    session_duplicate = row(2, "zh")
    session_duplicate["evaluation_session_id"] = prior["evaluation_session_id"]
    prompt_duplicate = row(3, math=True)
    for side in ("conversation_a", "conversation_b"):
        prompt_duplicate[side][0]["content"][0]["text"] = "  PROMPT    1 "
    repeated = row(4, code=True)
    repeated["conversation_b"][1] = prior["conversation_a"][1]
    stats, group = task.arena.collect(
        [session_duplicate, prompt_duplicate, repeated, row(5)], **opts
    )
    assert stats == dict(rows=4, tagged=4, session=1, duplicate=2, retained=1)
    assert set(group) == {"en"} and len(opts["seen"]) == 6


def test_partition_keeps_prompt_pair_and_is_order_invariant():
    data = list(pairs("demo"))
    fit, cal = task.partition(data)
    assert fit and cal and len(fit) + len(cal) == len(data)
    assert not {p[0] for p in fit} & {p[0] for p in cal}
    again = task.partition(reversed(data))
    assert again == (fit[::-1], cal[::-1])
    w = task.fit_weights(fit)
    assert np.isfinite(w).all() and w.max() > 0 and w.min() >= 0
    np.testing.assert_allclose(w, task.fit_weights(again[0]))
    with pytest.raises(ValueError, match="training replies"):
        task.fit_weights(fit[:2])


def test_methods_share_the_same_splits_and_feature_order(monkeypatch):
    monkeypatch.setattr(task, "SEEDS", [1])
    data = list(pairs("m"))
    w = task.fit_weights(data)
    scores = task.matrices(data, w, 2 * w)
    panel = task.arena.split(data, 1)
    names = sorted(panel)
    current = task.writing.current_distances(panel, names, range(6), "3", None)
    np.testing.assert_array_equal(scores["current"][0], current)
    for m, fn in [
        ("english", task.writing.marker_vector),
        ("multilingual", task.arena.multilingual),
        ("layout", task.layout),
        ("specific", lambda s: task.features(s) * w),
    ]:
        ref, query = [
            np.stack([np.mean([fn(panel[n][i, slot]) for i in range(6)], axis=0) for n in names])
            for slot in ("1", "3")
        ]
        np.testing.assert_allclose(scores[m][0], task.writing.distances(query, ref), atol=1e-12)
    np.testing.assert_allclose(scores["pooled"][0], scores["specific"][0] * 2)
    assert np.isfinite(task.features("")).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01])
def test_bad_scores_are_rejected(bad):
    d = np.ones((4, 4))
    d[2, 1] = bad
    with pytest.raises(ValueError, match="Invalid"):
        task.nearest(d)
    with pytest.raises(ValueError, match="square"):
        task.nearest(d[:2])


def test_ties_zero_distances_and_model_removal():
    d = np.array([[0, 0, 1], [0.12, 0.1, 0.8], [0.1, 0.6, 0.4]])
    original = d.copy()
    stats = task.score([d], task.Gate(limit=0.3, ratio=0.75))
    # 1. Tie. 2. Closest is correct but no clear lead. 3. Wrong and confident.
    assert stats == dict(queries=3, top1=1, correct=0, wrong=1, abstain=2, missing_id=3)
    np.testing.assert_array_equal(original, d)
    for values in (np.zeros((3, 3)), np.ones((3, 3))):
        all_ties = task.score([values], task.calibrate([values]))
        assert all_ties["top1"] == all_ties["missing_id"] == 0 and all_ties["abstain"] == 3


def test_calibration_budgets_errors_only_on_development_data():
    rng = np.random.default_rng(124)
    matrices = [rng.random((40, 40)) for _ in range(5)]
    gate = task.calibrate(matrices)
    baseline = task.score(matrices, gate)
    assert baseline["missing_id"] <= 10
    assert not gate.accepts(0, gate.ratio)
    assert not gate.accepts(gate.limit + 0.01, 0)
    high_failure = np.full((40, 40), 10.0)
    high_failure[np.arange(40), np.roll(np.arange(40), 1)] = 0
    assert task.score([high_failure], gate)["missing_id"] == 40


def test_frozen_choice_and_no_text_in_output(monkeypatch):
    monkeypatch.setattr(task, "SEEDS", [0])
    dev = {t: list(pairs("train" + t, 140)) for t in task.TASKS}
    test = {t: list(pairs("held" + t, 80)) for t in task.TASKS}
    learned = task.develop(dev)
    info = deepcopy(learned[-1])
    assert info["fixed"] in task.FIXED
    trained = task.evaluate(test, *learned)
    for tag, methods in trained["results"].items():
        assert methods["fixed"] == methods[info["fixed"]]
        assert methods["selected"] == methods[info["selected"][tag]]
        assert {v["queries"] for v in methods.values()} == {4}
    assert "held" not in json.dumps(trained) and "trainzh" not in json.dumps(info)
    assert learned[-1] == info
    assert not any(learned[2][t][m].ratio > 1 for t in task.TASKS for m in task.METHODS)


def test_method_choice_penalizes_wrong_and_missing_ids():
    counts = {t: {m: Counter(queries=30, correct=3) for m in task.METHODS} for t in task.TASKS}
    counts["math"]["specific"].update(correct=8, wrong=5, missing_id=4)
    counts["zh"]["multilingual"].update(correct=4)
    counts["code"]["specific"].update(correct=6)
    fixed, chosen = task.select(counts)
    assert fixed == "multilingual" and chosen["math"] == "current"
    assert chosen["code"] == "specific" and chosen["zh"] == "multilingual"


def test_paired_replacement_matches_brute_force(monkeypatch):
    monkeypatch.setattr(task, "SEEDS", [0])
    data = list(pairs("paired", 90))
    w = task.fit_weights(data)
    gates = {m: task.Gate(0.1, 0.3) for m in ("current", "specific")}
    actual = task.replacements(data, w, gates)
    panel = task.arena.split(data, 0)
    truth = {m: Counter() for m in gates}
    for group in panel.values():
        ref = np.mean([task.features(group[pos, "1"]) for pos in range(6)], axis=0)
        for pos in range(6):
            text = group[pos, "3"]
            (other,) = [b if a == text else a for _, _, a, _, b in data if text in (a, b)]
            changed = dict(group)
            changed[pos, "3"] = other
            batch = {0: changed}
            d = task.writing.current_distances(batch, [0], range(6), "3", None)[0, 0]
            truth["current"]["flags"] += int(d > 0.1)
            query = np.mean([task.features(changed[i, "3"]) for i in range(6)], axis=0)
            truth["specific"]["flags"] += int(np.linalg.norm((ref - query) * w) > 0.1)
    for name, result in actual.items():
        assert result["flags"] == truth[name]["flags"]
        assert result["flags"] == 6 * result["clean_flags"] + result["gained"] - result["lost"]
        assert result["trials"] == 6 * result["clean"] == 24
    with pytest.raises(ValueError, match="unique"):
        task.replacements(data + data[:1], w, gates)


def test_development_and_test_sets_cannot_share_prompts_or_sessions(monkeypatch):
    calls = []

    def records(path, *, expected_hash):
        i = int(path)
        assert expected_hash == task.HASHES[i]
        if i:
            assert calls.count("develop") == 1
        calls.append(i)
        # Same retained session and same retained text should be excluded independently.
        repeated = row(42)
        duplicate = row(43)
        duplicate["conversation_a"][1] = repeated["conversation_b"][1]
        yield repeated
        yield duplicate
        yield row(i + 100)

    def develop(groups):
        calls.append("develop")
        assert len(groups["en"]) == 2
        return {}, None, {}, {}

    def evaluate(groups, *trained):
        assert len(groups["en"]) == 1
        return {}

    monkeypatch.setattr(task.arena, "records", records)
    monkeypatch.setattr(task, "develop", develop)
    monkeypatch.setattr(task, "evaluate", evaluate)
    monkeypatch.setattr(task, "TASKS", ())
    output = task.run(["0", "1", "2", "3"])
    assert calls == [0, "develop", 1, 2, 3]
    assert all(group["coverage"]["duplicate"] == 1 for group in output["held_out"])
    assert "PRIVATE" not in json.dumps(output)


def test_task_report_changes_every_filter_and_keeps_counts_aligned():
    import shutil
    import subprocess
    from pathlib import Path

    if not shutil.which("node"):
        pytest.skip("Node.js needed for offline report interaction")
    script = r"""
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[1],"utf8");
const data = html.match(/id="numbers">([\s\S]*?)<\/script>/)[1];
const js = html.match(/<script>([\s\S]*?)<\/script>/)[1];
function element() {
  return {
    children:[], style:{}, handlers:{}, setAttribute(){},
    replaceChildren(){this.children=[]},append(...values){this.children.push(...values)},
    insertRow(){const row=element(); this.append(row);return row},
    insertCell(){return this.insertRow()},
    addEventListener(name, fn){this.handlers[name]=fn},
    get selectedOptions(){return [{textContent:this.value}]}
  };
}
const ids=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],element()]));
ids.numbers.textContent=data;
const inputs=["task","batch","metric"];
for(const id of inputs){
  const options=html.split('<select id="'+id+'">')[1].split("</select>")[0];
  ids[id].values=[...options.matchAll(/value="([^"]+)"/g)].map(m=>m[1]);
  ids[id].value=ids[id].values[0];
}
const context={document:{getElementById:id=>ids[id],createElement:element}};
vm.runInNewContext(js,context);
const rows=JSON.parse(data);
let combos=0;
for(const t of ids.task.values) for(const b of ids.batch.values) for(const k of ids.metric.values) {
  ids.task.value=t;ids.batch.value=b;ids.metric.value=k;
  ids[inputs[combos%3]].handlers.change();
  assert.equal(ids.counts.children.length,4);
  assert.equal(ids.bars.children.length,8);
  ["current","fixed","specific","selected"].forEach((m,i)=>{
    const total={};
    rows.forEach((group,index)=>{
      if(b!=="all" && index!==Number(b))return;
      for(const [name,methods] of Object.entries(group)){
        if(t!=="all" && t!==name)continue;
        for(const [key,v] of Object.entries(methods[m])) total[key]=(total[key]||0)+v;
      }
    });
    assert.equal(total.correct+total.wrong+total.abstain,total.queries);
    const text=ids.bars.children[2*i].children[1].textContent.replaceAll(",", "");
    assert.ok(text.startsWith(total[k]+" / "+total.queries+"　"));
    const width=parseFloat(ids.bars.children[2*i+1].children[0].style.width);
    assert.ok(width>=0 && width<=100.00001);
    const cells=ids.counts.children[i].children.slice(1);
    ["correct","wrong","abstain","missing_id"].forEach((s,j)=>{
      assert.equal(Number(cells[j].textContent.replaceAll(",","")),total[s]);
    });
  });
  combos++;
}
assert.equal(combos,80);
"""
    subprocess.run(
        ["node", "-e", script, str(Path(task.__file__).with_suffix(".html"))], check=True
    )
