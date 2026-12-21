"""Shareable Markdown / JSON report exporters (guaranteed secret-free)."""

from __future__ import annotations

import json

from modelprint.models import VerificationReport

VERDICT_LABELS = {
    "VERIFIED_GENUINE": "✅ 通过鉴定（与官方一致） / VERIFIED GENUINE",
    "SUSPICIOUS_MODIFIED": "⚠️ 疑似套壳修改 / SUSPICIOUS MODIFIED",
    "FAKE_SPOOFED": "🚨 高度疑似假模型 / FAKE SPOOFED",
    "INCONCLUSIVE": "❓ 证据不足 / INCONCLUSIVE",
}


def report_to_markdown(report: VerificationReport) -> str:
    """Render a clean, shareable forensic Markdown report."""
    lines: list[str] = [
        f"# ModelPrint 鉴定报告 (`{report.report_id}`)",
        "",
        f"- **结论 (Verdict)**: {VERDICT_LABELS.get(report.verdict, report.verdict)}",
        f"- **置信度 (Confidence)**: {report.confidence:.1f}%",
        f"- **综合相似度 (Similarity)**: {report.composite_similarity * 100:.1f}%",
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
            "single_token": "单 Token 概率分布 (JSD)",
            "tokenizer": "差分 Tokenizer 指纹",
            "hard_probes": "高难度防分流探针",
            "api_tail": "API-TAIL 掺假尾部审计",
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
        lines.append("| 题目 | 中转站得分 | 官方得分 | 差值 | 未通过项 |")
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
        lines.append("## API-TAIL 温度对齐似然尾部审计 (arXiv:2610.36801)")
        lines.append("")
        lines.append(
            f"- 对齐温度 `T̂`: **{at.get('aligned_temperature', 1.0)}** | "
            f"异常尾部计数 `K / N`: **{at.get('tail_count', 0)} / {at.get('total_responses', 0)}** "
            f"(99% 阈值 `τ = {at.get('tail_threshold_99', 0)}`) | "
            f"估算掺假比例 `ρ̂`: **{at.get('estimated_substitution_rate', 0.0) * 100:.1f}%**"
        )
        lines.append("")

    if report.closest_families:
        lines.append("## 疑似真实模型家族排名")
        lines.append("")
        lines.append("| 排名 | 家族 | 概率 | 最高相似度 |")
        lines.append("|---|---|---|---|")
        for idx, fam in enumerate(report.closest_families, start=1):
            lines.append(
                f"| #{idx} | {fam['label_zh']} | {fam['probability'] * 100:.1f}% | {fam['best_similarity'] * 100:.1f}% |"
            )
        lines.append("")

    if report.closest_models:
        lines.append("## 最接近的具体模型 ID")
        lines.append("")
        lines.append("| 排名 | 模型 ID | 家族 | 置信概率 | 综合相似度 | JSD |")
        lines.append("|---|---|---|---|---|---|")
        for idx, m in enumerate(report.closest_models, start=1):
            lines.append(
                f"| #{idx} | `{m.model_id}` | {m.family} | {m.posterior_prob * 100:.1f}% | "
                f"{m.composite_similarity * 100:.1f}% | {m.jsd_distance:.3f} |"
            )
        lines.append("")

    if report.probe_stats:
        lines.append("## 探针统计")
        lines.append("")
        lines.append(
            f"- 总请求数: {report.probe_stats.get('total_calls', '-')} | "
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
    lines.append("_Generated by [ModelPrint](https://github.com/wans10/modelprint) — Zero API keys are included in this report._")
    return "\n".join(lines)


def report_to_json(report: VerificationReport) -> str:
    return json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
