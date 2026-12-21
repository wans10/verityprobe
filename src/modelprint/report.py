"""Markdown and JSON report exporters."""

from __future__ import annotations

import json

from modelprint.config import redact_secret_values
from modelprint.models import VerificationReport

VERDICT_LABELS = {
    "VERIFIED_GENUINE": "✅ 未检出明显差异 / No substantial difference detected",
    "SUSPICIOUS_MODIFIED": "⚠️ 存在差异，建议复测 / Check differences",
    "FAKE_SPOOFED": "🚨 明显偏离基准，疑似换模 / Suspected substitution (FAKE SPOOFED)",
    "INCONCLUSIVE": "❓ 证据不足 / INCONCLUSIVE",
}


def report_to_markdown(report: VerificationReport) -> str:
    """Render a clean, shareable forensic Markdown report."""
    verdict = VERDICT_LABELS[report.verdict]
    if report.mode == "identify":
        verdict = "家族与版本候选分析 / Attribution only"
    similarity_line = (
        f"- **综合相似度 (Similarity)** 不适用（核心短答证据不足；其余可用层参考均值 {report.composite_similarity:.1%}）"
        if report.verdict == "INCONCLUSIVE" and report.mode != "identify"
        else f"- **综合相似度 (Similarity)** {report.composite_similarity:.1%}（仅用于比较，未校准为身份概率）"
    )
    lines: list[str] = [
        f"# ModelPrint 鉴定报告 (`{report.report_id}`)",
        "",
        f"- **结论 (Verdict)** {verdict}",
        similarity_line,
        f"- **宣称模型 (Claimed Model)**: `{report.claimed_model}`",
        f"- **检测目标 (Target URL)**: `{report.target_base_url}`",
        f"- **检测模式 (Mode)**: `{report.mode}`",
        f"- **生成时间 (Time)**: `{report.created_at}`",
        "",
        "## 总结",
        "",
        f"> {report.summary_zh}",
        "",
        f"> {report.summary_en}",
        "",
    ]

    if ref_id := report.reference_info.get("model_id"):
        lines.extend([f"对照模型 `{ref_id}`", ""])
    if report.identification and report.mode != "identify":
        lines.extend([f"> {report.identification.summary_zh}", f"> {report.identification.summary_en}", ""])

    for layer in report.layers:
        if layer.name == "single_token" and layer.details.get("permutation_p") is not None:
            data = layer.details
            extra_cov = ""
            if data.get("target_valid_rate") is not None and data.get("ref_valid_rate") is not None:
                extra_cov = (
                    f"（目标有效率 {data['target_valid_rate']:.1%}，"
                    f"基准有效率 {data['ref_valid_rate']:.1%}，"
                    f"配对覆盖率 {data.get('paired_coverage', data['coverage']):.1%}）"
                )
            lines.extend([
                "## 短答分布检验",
                "",
                f"共同题数 {data['num_probes']}，有效回答对数 {data['paired_answers']}，"
                f"有效覆盖率 {data['coverage']:.1%}{extra_cov}，平均 JSD {data['mean_jsd']:.4f}，"
                f"置换均值 {data['null_mean']:.4f}，p = {data['permutation_p']:.4g} "
                f"（{data['n_permutations']} 次置换，种子 {data['seed']}）。",
                "",
                "p 值描述两端同分布时出现至少同等差异的可能性。身份和其他请求的路由仍需独立核验。",
                "",
            ])

    if report.red_flags:
        lines.append("## 异常告警 (Red Flags)")
        lines.append("")
        for flag in report.red_flags:
            lines.append(f"- {flag}")
        lines.append("")

    if report.layers:
        lines.append("## 五层取证结果")
        lines.append("")
        lines.append("| 检测层 | 状态 | 相似度 | 权重 | 说明 |")
        lines.append("|---|---|---|---|---|")
        layer_names = {
            "single_token": "短答分布 (JSD)",
            "tokenizer": "差分 Tokenizer 指纹",
            "hard_probes": "高难度防分流探针",
            "api_tail": "低频回答检查",
            "stylometry": "行为风格与排版特征",
        }
        for layer in report.layers:
            status_map = {"pass": "通过", "warn": "警告", "fail": "不匹配", "skipped": "跳过"}
            lines.append(
                f"| {layer_names.get(layer.name, layer.name)} | "
                f"{status_map.get(layer.status, layer.status)} | "
                f"{layer.score * 100:.1f}% | {layer.weight * 100:.0f}% | {layer.summary_zh} |"
            )
        lines.append("")

    if report.hard_probe_comparison:
        lines.append("## 高难度防分流探针逐题对比")
        lines.append("")
        lines.append("| 题目 | 中转站得分 | 基准得分 | 差值 | 未通过项 |")
        lines.append("|---|---|---|---|---|")
        for row in report.hard_probe_comparison:
            fails = ", ".join(row.get("target_checks_failed") or []) or "—"
            diff = row.get("diff", 0.0)
            lines.append(
                f"| {row['label_zh']} | {row['target_score'] * 100:.0f}% | "
                f"{row['ref_score'] * 100:.0f}% | {diff * 100:+.0f}% | {fails} |"
            )
        lines.append("")

    if report.api_tail and report.api_tail.get("available"):
        at = report.api_tail
        lines.append("## 低频回答检查（探索性）")
        lines.append("")
        lines.append(
            f"- 对齐温度 `T̂`: **{at.get('aligned_temperature', 1.0)}** | "
            f"异常尾部计数 `K / N`: **{at.get('tail_count', 0)} / {at.get('total_responses', 0)}** "
            f"(99% 阈值 `τ = {at.get('tail_threshold_99', 0)}`) | "
            "该统计量与短答检验共用样本，不能推算实际换模比例。"
        )
        lines.append("")

    if report.closest_families:
        lines.append("## 库内家族相似度排名")
        lines.append("")
        lines.append("| 排名 | 家族 | 最高相似度 |")
        lines.append("|---|---|---|")
        for idx, fam in enumerate(report.closest_families, start=1):
            lines.append(
                f"| #{idx} | {fam['label_zh']} | {fam['best_similarity'] * 100:.1f}% |"
            )
        lines.append("")

    if report.closest_models:
        lines.append("## 库内模型相似度排名（仅供比较）")
        lines.append("")
        lines.append("| 排名 | 模型 ID | 家族 | 共同题数 | 综合相似度 | JSD |")
        lines.append("|---|---|---|---|---|---|")
        for idx, m in enumerate(report.closest_models, start=1):
            lines.append(
                f"| #{idx} | `{m.model_id}` | {m.family} | {m.shared_probes} | "
                f"{m.composite_similarity * 100:.1f}% | {m.jsd_distance:.3f} |"
            )
        lines.append("")

    if report.probe_stats:
        lines.append("## 探针统计")
        lines.append("")
        lines.append(
            f"- 探针调用数（不含额外重试） {report.probe_stats.get('total_calls', '-')} | "
            f"错误数: {report.probe_stats.get('error_count', 0)} | "
            f"空回复数: {report.probe_stats.get('empty_count', 0)} | "
            f"耗时: {report.probe_stats.get('duration_s', '-')}s | "
            f"Token: {report.probe_stats.get('prompt_tokens', 0)} in / {report.probe_stats.get('completion_tokens', 0)} out"
        )
        diag = report.probe_stats.get("diagnostics")
        if isinstance(diag, dict):
            lines.append("")
            lines.append("### 接口连通性与协议诊断")
            lines.append("")
            for side_key, side_label in (("target", "中转站"), ("official", "官方对照")):
                info = diag.get(side_key)
                if not isinstance(info, dict):
                    continue
                status = "正常" if info.get("ok") else "失败"
                mode = info.get("api_mode") or "-"
                effort = info.get("reasoning_effort") or "default/none"
                tok_p = info.get("token_param") or "-"
                err = info.get("error") or ""
                extra = f" | 错误: `{err}`" if err else ""
                lines.append(
                    f"- **{side_label}**: {status} | 接口: `{mode}` | 令牌参数: `{tok_p}` | 思考强度: `{effort}`{extra}"
                )
        lines.append("")

    lines.append("---")
    lines.append("_Generated by [ModelPrint](https://github.com/wans10/modelprint). Review the URL and diagnostics before sharing._")
    return redact_secret_values("\n".join(lines))


def report_to_json(report: VerificationReport) -> str:
    return redact_secret_values(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
