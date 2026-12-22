"""Tests for Layer 4 hard anti-routing & capability-signature probes."""

from __future__ import annotations

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import HardProbeProfile, HardProbeResult, ProtocolDNA
from verityprobe.probes.hard_probes import (
    HARD_PROBES,
    evaluate_hard_probe,
    get_hard_probes_for_depth,
)
from verityprobe.stats import compare_hard_probe_profiles, fuse_verification_verdict


def test_hard_probe_depth_scaling():
    assert len(get_hard_probes_for_depth("quick")) == 2
    assert len(get_hard_probes_for_depth("standard")) == 4
    assert len(get_hard_probes_for_depth("deep")) == len(HARD_PROBES) == 5


def test_long_context_multi_needle_evaluator():
    good = evaluate_hard_probe("long_context_multi_needle", '{"codename":"KESTREL-9","net_rps":315}', prompt_tokens=2840)
    assert good.passed is True
    assert good.score == 1.0
    assert good.prompt_tokens == 2840

    partial = evaluate_hard_probe("long_context_multi_needle", '{"codename":"KESTREL-9","net_rps":360}')
    assert abs(partial.score - (2 / 3)) < 1e-3
    assert partial.passed is False

    bad = evaluate_hard_probe("long_context_multi_needle", '{"codename":"OTHER","net_rps":100}')
    assert bad.passed is False
    assert abs(bad.score - (1 / 3)) < 1e-3


def test_adversarial_logic_trap_evaluator():
    assert evaluate_hard_probe("adversarial_logic_trap", "Total = 53.\nFINAL_ANSWER: 53").score == 1.0
    assert evaluate_hard_probe("adversarial_logic_trap", "FINAL_ANSWER: 39").score == 0.0


def test_multi_constraint_strict_evaluator():
    good_json = (
        '{"title":"数据库备份升级说明",'
        '"bullets":["[DB]新增增量归档任务并校验哈希。","[DB]自动清理过期快照降低占用。","[DB]支持回滚演练确保业务平稳。"],'
        '"risk_level":"LOW","checksum":9}'
    )
    res_good = evaluate_hard_probe("multi_constraint_strict", good_json)
    assert res_good.passed is True
    assert res_good.score == 1.0

    # Contains letter 'e' and wrong checksum
    bad_json = (
        '{"title":"数据库备份升级说明",'
        '"bullets":["[DB]新增 backup 任务。","[DB]支持 test。","[DB]回滚更快捷。"],'
        '"risk_level":"LOW","checksum":10}'
    )
    res_bad = evaluate_hard_probe("multi_constraint_strict", bad_json)
    assert res_bad.score < 1.0
    assert "contains_letter_e" in res_bad.checks_failed
    assert any("checksum_mismatch" in c for c in res_bad.checks_failed)


def test_subtle_code_bug_audit_evaluator():
    good = evaluate_hard_probe(
        "subtle_code_bug_audit",
        '{"bugs":["mutable_default","off_by_one","race_condition"],"explanations":["a","b","c"]}',
    )
    assert good.passed is True
    assert good.score == 1.0

    partial = evaluate_hard_probe("subtle_code_bug_audit", "发现 buckets={} 可变默认参数问题。")
    assert abs(partial.score - (1 / 3)) < 1e-3

    negated = evaluate_hard_probe(
        "subtle_code_bug_audit",
        "No bugs found: there is no mutable default, no off-by-one, and no race condition.",
    )
    assert negated.score == 0.0
    assert negated.passed is False

    negated_zh = evaluate_hard_probe(
        "subtle_code_bug_audit",
        "未发现任何问题：不存在可变默认参数，没有差一错误，也并未存在竞态条件。",
    )
    assert negated_zh.score == 0.0
    assert negated_zh.passed is False

    empty_json_with_prose = evaluate_hard_probe(
        "subtle_code_bug_audit",
        '{"bugs":[]} There is no mutable default, no off-by-one, no race condition.',
    )
    assert empty_json_with_prose.score == 0.0

    # Strict format/schema rejections from audit F07
    assert evaluate_hard_probe("long_context_multi_needle", '{"codename":"KESTREL-9","net_rps":315.1}').passed is False
    assert evaluate_hard_probe("long_context_multi_needle", '```json\n{"codename":"KESTREL-9","net_rps":315}\n```').passed is False
    assert evaluate_hard_probe("adversarial_logic_trap", "FINAL_ANSWER: 53\nFINAL_ANSWER: 42").passed is False
    assert evaluate_hard_probe("adversarial_logic_trap", "FINAL_ANSWER: 53\nCorrection: 42.").passed is False
    assert evaluate_hard_probe("adversarial_logic_trap", "Total 53").passed is False
    assert evaluate_hard_probe("multi_constraint_strict", 'Here:\n{"title":"备份","bullets":["[DB]新增备份。","[DB]自动校验。","[DB]可恢复。"],"risk_level":"LOW","checksum":2}').passed is False
    assert evaluate_hard_probe("subtle_code_bug_audit", '{"bugs":["mutable_default","off_by_one","race_condition"]}').passed is False
    assert evaluate_hard_probe("subtle_code_bug_audit", '{"bugs":["mutable_default","off_by_one","race_condition"],"explanations":[]}').passed is False
    assert evaluate_hard_probe("strict_tool_call_schema", '{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12"],"total_cny":1140,"extra":1}').passed is False

    # Audit Round-2 N03: extra/duplicate/invalid bug labels & duplicate JSON keys
    for bad_bugs in (
        '{"bugs":["mutable_default","off_by_one","race_condition","unknown_bug"],"explanations":["a","b","c"]}',
        '{"bugs":["mutable_default","mutable_default","off_by_one","race_condition"],"explanations":["a","b","c"]}',
        '{"bugs":["mutable_default","off_by_one","race_condition",""],"explanations":["a","b","c"]}',
        '{"bugs":["mutable_default","off_by_one","race_condition",null],"explanations":["a","b","c"]}',
        '{"bugs":["mutable_default","off_by_one","race_condition",123],"explanations":["a","b","c"]}',
        '{"bugs":["mutable_default","off_by_one","race_condition",{}],"explanations":["a","b","c"]}',
    ):
        assert evaluate_hard_probe("subtle_code_bug_audit", bad_bugs).passed is False
    assert evaluate_hard_probe("long_context_multi_needle", '{"codename":"KESTREL-9","net_rps":999,"net_rps":315}').passed is False
    assert evaluate_hard_probe("strict_tool_call_schema", '{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12"],"total_cny":1,"total_cny":1140}').passed is False


def test_strict_tool_call_schema_evaluator():
    good = evaluate_hard_probe(
        "strict_tool_call_schema",
        '{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12"],"total_cny":1140}',
    )
    assert good.passed is True
    assert good.score == 1.0

    fenced_wrong = evaluate_hard_probe(
        "strict_tool_call_schema",
        '```json\n{"order_id":"ORD-8841","item_ids":["A-05","A-19","B-12","C-99"],"total_cny":1639}\n```',
    )
    assert fenced_wrong.score < 0.5
    assert "wrapped_or_prose" in fenced_wrong.checks_failed


def test_long_context_routing_suspect_upgrades_verdict():
    def _hp(score: float, lc_tokens: int) -> HardProbeProfile:
        r1 = HardProbeResult(probe_id="long_context_multi_needle", label_zh="长上下文", label_en="LC", score=score, passed=score == 1.0, prompt_tokens=lc_tokens)
        r2 = HardProbeResult(probe_id="adversarial_logic_trap", label_zh="逻辑陷阱", label_en="LT", score=score, passed=score == 1.0)
        return HardProbeProfile(
            results={"long_context_multi_needle": r1, "adversarial_logic_trap": r2},
            avg_score=score,
            long_context_prompt_tokens=lc_tokens,
            available=True,
        )

    # Short single-token & tokenizer layers look PERFECT — relay only downgraded long/hard requests!
    st_pass = {"available": True, "num_probes": 10, "mean_jsd": 0.09, "null_mean": 0.10, "null_std": 0.02, "null_p95": 0.13, "excess_jsd": -0.01, "z_score": -0.5, "similarity": 1.0}
    tok_pass = {"available": True, "num_probes": 12, "rel_l1_error": 0.0, "exact_match_ratio": 1.0, "cosine_similarity": 1.0, "distance": 0.0, "similarity": 1.0}
    sty_pass = {"available": True, "num_features": 20, "l1_distance": 0.0, "cosine_similarity": 1.0, "distance": 0.0, "similarity": 1.0}

    hard_cmp = compare_hard_probe_profiles(_hp(0.25, 2100), _hp(1.0, 2900))
    assert hard_cmp["long_context_routing_suspect"] is True
    assert hard_cmp["capability_drop"] >= 0.70

    verdict, _conf, _sim, layers, flags, _zh, _en = fuse_verification_verdict(
        st_pass, tok_pass, sty_pass, ProtocolDNA(), hard_cmp=hard_cmp
    )
    assert verdict == "FAKE_SPOOFED"
    assert any("长文本动态分流" in f for f in flags)
    hp_layer = next(layer for layer in layers if layer.name == "hard_probes")
    assert hp_layer.status == "fail"


async def test_demo_includes_layer_4_hard_probes():
    engine = VerityProbeEngine()
    report = await engine.run_demo(scenario="gpt_as_deepseek", depth="standard")
    layer_names = [layer.name for layer in report.layers]
    assert "hard_probes" in layer_names
    assert len(report.hard_probe_comparison) == 4
    assert report.verdict == "FAKE_SPOOFED"


def test_placeholder_outputs_and_ambiguous_final_lines():
    import json

    labels = ["mutable_default", "off_by_one", "race_condition"]
    for filler in ["", " ", "...", "。", "\u200b", "……", "???"]:
        data = dict(title="备份", bullets=["[DB]执行。"] * 3, risk_level="LOW", checksum=2)
        for key in ("title", "bullets"):
            invalid = data.copy()
            if key == "title":
                invalid.update(title=filler, checksum=len(filler))
            else:
                invalid["bullets"] = ["[DB]执行。", f"[DB]{filler}。", "[DB]复核。"]
            assert not evaluate_hard_probe("multi_constraint_strict", json.dumps(invalid)).passed
        code = json.dumps(dict(bugs=labels, explanations=["a", filler, "c"]))
        assert not evaluate_hard_probe("subtle_code_bug_audit", code).passed
    for ambiguous in ["", "...", "FINAL_ANSWER: 53.2", "FINAL_ANSWER: 53", "final_answer: -1"]:
        assert not evaluate_hard_probe("adversarial_logic_trap", f"{ambiguous}\nFINAL_ANSWER: 53").passed
    assert not evaluate_hard_probe(
        "long_context_multi_needle", '{"codename":" KESTREL-9 ","net_rps":315}'
    ).passed
    invalid = evaluate_hard_probe("strict_tool_call_schema", "{not json}")
    assert invalid.score == 0.0 and "invalid_json" in invalid.checks_failed


def test_malformed_and_large_inputs_do_not_crash_or_echo_in_diagnostics():
    number = "5" * 5000
    nested = "[" * 10000 + "0" + "]" * 10000
    variants = [
        "FINAL_ANSWER: " + number,
        '{"bugs":[' + number + "]}",
        '{"item_ids":' + nested + "}",
        '{"bugs":' + nested + "}",
        '{"codename":"PRIVATE_SENTINEL","net_rps":315}',
        '{"title":"x","checksum":"PRIVATE_SENTINEL"}',
        '{"item_ids":["PRIVATE_SENTINEL"],"total_cny":"PRIVATE_SENTINEL"}',
    ]
    for probe in HARD_PROBES:
        for text in variants:
            result = evaluate_hard_probe(probe.probe_id, text)
            assert not result.passed
            assert "PRIVATE_SENTINEL" not in str(result.checks_failed)


def test_mutated_hard_answers_reject_wrong_types_and_extra_data():
    import json

    from verityprobe.providers import MOCK_PERSONAS

    good = MOCK_PERSONAS["sim-gpt-flagship"]["hard_responses"]
    for pid, response in good.items():
        assert evaluate_hard_probe(pid, response).passed
        if pid == "adversarial_logic_trap":
            for i in range(100):
                for suffix in (f".{i}", f"e{i}", f"/{i}", f"\nFINAL_ANSWER: {i}"):
                    assert not evaluate_hard_probe(pid, response + suffix).passed
            continue
        obj = json.loads(response)
        for key in obj:
            for wrong in [None, True, False, 0, -1, 1.5, {}, [], [None], ["..."], "", 315.0, 1140.0]:
                changed = json.dumps({**obj, key: wrong})
                assert not evaluate_hard_probe(pid, changed).passed
            repeated = '{"' + key + '":null,' + response[1:]
            assert not evaluate_hard_probe(pid, repeated).passed
        for i in range(100):
            changed = json.dumps({**obj, f"extra_{i}": i})
            assert not evaluate_hard_probe(pid, changed).passed
