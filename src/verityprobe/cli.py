"""Typer + Rich command-line interface for VerityProbe."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
import webbrowser
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from verityprobe import __version__
from verityprobe.config import PROVIDER_PRESETS, get_provider_type, resolve_provider_key
from verityprobe.engine import VerityProbeEngine
from verityprobe.enrollment_batch import BatchError, EnrollmentBatch
from verityprobe.enrollment_plan import parse_plan, plan_enrollment
from verityprobe.library_audit import audit_library
from verityprobe.models import (
    EndpointConfig,
    ModelFamily,
    OpenAIAPIMode,
    ScanDepth,
    VerificationReport,
)
from verityprobe.profile_health import profile_health
from verityprobe.providers import ReferenceSettingsError
from verityprobe.public_registry import SubmissionError, audit_public, prepare_public, public_bytes
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry
from verityprobe.report import (
    behavior_table,
    control_note,
    directional_evidence,
    model_ranking_note,
    prompt_shift_evidence,
    repeat_note,
    report_to_json,
    report_to_markdown,
    settings_note,
    short_answer_evidence,
    short_rejection_notes,
    sibling_evidence,
    similarity_text,
    substitution_evidence,
    task_evidence,
)
from verityprobe.routing import ContrastError
from verityprobe.schedule import MAX_SPLIT_DELAY
from verityprobe.stats import probe_quality_report

app = typer.Typer(
    name="verityprobe",
    help="VerityProbe — 黑盒 LLM API 一致性核验与指纹溯源工具",
    no_args_is_help=True,
)
console = Console()

_VERDICT_COLORS = {
    "VERIFIED_GENUINE": "bold green",
    "SUSPICIOUS_MODIFIED": "bold yellow",
    "FAKE_SPOOFED": "bold red",
    "INCONCLUSIVE": "bold cyan",
}

_VERDICT_ZH = {
    "VERIFIED_GENUINE": "未检出明显差异",
    "SUSPICIOUS_MODIFIED": "存在差异，建议复测",
    "FAKE_SPOOFED": "明显偏离基准，疑似换模",
    "INCONCLUSIVE": "证据不足",
}


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"VerityProbe {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_show_version, is_eager=True, help="显示程序版本并退出"
    ),
) -> None:
    """VerityProbe — 黑盒 LLM API 一致性核验与指纹溯源工具。"""


def _render_report(report: VerificationReport) -> None:
    color = _VERDICT_COLORS.get(report.verdict, "white")
    title = "库内候选分析" if report.mode == "identify" else _VERDICT_ZH[report.verdict]
    body = (
        f"[bold]宣称模型:[/] {report.claimed_model}\n"
        f"[bold]目标地址:[/] {report.target_base_url}\n"
        f"[bold]综合相似度:[/] {similarity_text(report)}\n\n"
        f"{report.summary_zh}"
    )
    console.print(Panel(body, title=title, border_style=color.replace("bold ", "")))
    if pair := report.reference_info.get("signed_pair"):
        console.print("限定两款的短答候选 · " + (pair.get("candidate") or "证据不足"), markup=False)
    if ref_id := report.reference_info.get("model_id"):
        console.print(f"对照模型 {ref_id}", markup=False)
    if version := report.reference_info.get("library_version"):
        console.print(f"签名参考库 v{version}", markup=False)
    if report.reference_info.get("matched_settings") and not report.reference_info.get("direct_check"):
        console.print("已按签名基准设置请求参数", markup=False)
    if coverage := report.reference_info.get("pair_coverage"):
        console.print("短答分流盲区 · " + coverage["summary_zh"], markup=False)
    if joint := report.reference_info.get("pair_consistency"):
        console.print("联合复核 · " + joint["summary_zh"], markup=False)
    if usage := report.reference_info.get("reasoning_check"):
        label = "输出用量复核" if usage.get("metric") == "total_output" else "推理用量复核"
        console.print(label + " · " + usage["summary_zh"], markup=False)
    for rejection in short_rejection_notes(report):
        console.print("未计入的短答 · " + rejection, markup=False)
    if note := repeat_note(report):
        console.print("双轮复核 · " + note, markup=False)
    if note := settings_note(report):
        console.print("推理设置复核 · " + note, markup=False)
    if note := control_note(report):
        console.print("本地交叉检查 · " + note, markup=False)
    if task := task_evidence(report):
        console.print("长题分流复核 · " + task, markup=False)
    if direct := substitution_evidence(report):
        console.print("直接替换复核 · " + direct, markup=False)
    if direction := directional_evidence(report):
        console.print("同厂商偏移方向 · " + direction, markup=False)
    if shift := prompt_shift_evidence(report):
        console.print("分组短答复核 · " + shift, markup=False)
    if sibling := sibling_evidence(report):
        console.print("同族型号复核 · " + sibling, markup=False)
    if report.identification and report.mode != "identify":
        console.print(report.identification.summary_zh, markup=False)
    for flag in report.red_flags:
        console.print(f"• {flag}", style="yellow", markup=False)

    if report.layers:
        table = Table(title="五层取证证据", show_lines=False)
        table.add_column("检测层", style="cyan")
        table.add_column("状态")
        table.add_column("相似度", justify="right")
        table.add_column("权重", justify="right")
        table.add_column("说明")
        names = {
            "single_token": "短答分布(JSD)",
            "tokenizer": "差分Tokenizer",
            "hard_probes": "高难度防分流探针",
            "api_tail": "低频回答检查",
            "stylometry": "行为风格",
        }
        s_map = {"pass": "[green]通过[/]", "warn": "[yellow]警告[/]", "fail": "[red]失败[/]", "skipped": "[dim]跳过[/]"}
        for layer in report.layers:
            table.add_row(
                names.get(layer.name, layer.name),
                s_map.get(layer.status, layer.status),
                f"{layer.score:.1%}" if layer.available else "—",
                f"{layer.weight * 100:.0f}%",
                layer.summary_zh,
            )
        console.print(table)
        if evidence := short_answer_evidence(report):
            console.print(evidence, markup=False)

    if checks := behavior_table(report):
        tasks = Table("检查项", "目标", "基准", title="行为题逐项对照（仅供参考，不参与评分或识别）")
        for row in checks:
            tasks.add_row(*row)
        console.print(tasks)

    if report.closest_families:
        console.print("下列分数仅表示库内相似度，不能解释为身份概率。", style="dim")
        ft = Table(title="库内家族排名 (Stage 2)")
        ft.add_column("排名", width=6)
        ft.add_column("家族", style="magenta")
        ft.add_column("最高相似度", justify="right")
        for idx, fam in enumerate(report.closest_families, start=1):
            ft.add_row(
                f"#{idx}",
                fam["label_zh"],
                f"{fam['best_similarity'] * 100:.1f}%",
            )
        console.print(ft)

    if report.closest_models:
        note = model_ranking_note(report)
        if note:
            console.print(note, markup=False)
        mt = Table(title="库内模型排名 (Stage 3)")
        mt.add_column("排名", width=6)
        mt.add_column("模型 ID", style="cyan" if note else "green")
        mt.add_column("家族")
        mt.add_column("共同题数", justify="right")
        mt.add_column("综合相似度", justify="right")
        for idx, m in enumerate(report.closest_models, start=1):
            mt.add_row(
                f"#{idx}",
                m.model_id,
                m.family,
                str(m.shared_probes),
                f"{m.composite_similarity * 100:.1f}%",
            )
        console.print(mt)


def _save_report_if_requested(report: VerificationReport, json_out: Path | None, md_out: Path | None) -> None:
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report_to_json(report), encoding="utf-8")
        console.print(f"[dim]JSON 报告已保存到: {json_out}[/]")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(report_to_markdown(report), encoding="utf-8")
        console.print(f"[dim]Markdown 报告已保存到: {md_out}[/]")


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", help="监听地址（建议保持 127.0.0.1 仅本机访问）"),
    port: int = typer.Option(8765, help="监听端口"),
    no_browser: bool = typer.Option(False, "--no-browser", help="启动时不自动打开浏览器"),
    server: bool = typer.Option(False, "--server", help="启用单用户登录及服务端网络限制"),
) -> None:
    """启动本地或单用户服务器版网页。"""
    from verityprobe.config import server_enabled
    from verityprobe.web.security import AccessGuard

    if server:
        os.environ["VERITYPROBE_SERVER"] = "1"
    protected = server_enabled()
    loopback = host in ("localhost", "127.0.0.1", "::1")
    if not loopback and not protected:
        raise typer.BadParameter("非本机监听必须使用 --server 并限制外部访问。")
    from verityprobe.web.app import SERVER
    from verityprobe.web.app import app as web_app

    if protected != SERVER:
        raise RuntimeError("Restart VerityProbe to switch deployment modes")
    application = web_app if protected else AccessGuard(web_app, password=None)
    url = f"http://{'[::1]' if host == '::1' else host}:{port}"
    console.print(f"[bold green]VerityProbe Web 界面已启动:[/] {url}")
    if not no_browser and loopback:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()
    previous = getattr(web_app.state, "check_updates", False)
    web_app.state.check_updates = True
    try:
        uvicorn.run(application, host=host, port=port, log_level="warning", proxy_headers=False, access_log=False)
    finally:
        web_app.state.check_updates = previous


@app.command("probe-lab")
def probe_lab(
    choice: bool = typer.Option(False, "--choice", help="离线演练英文选择题初筛和独立验证"),
    paired_format: bool = typer.Option(False, "--paired-format", help="对照提示语言与答案格式，离线分析截断"),
    lexical: bool = typer.Option(False, "--lexical", help="查看短答偏好实验，使用独立回答复核"),
    demo: bool = typer.Option(False, "--demo", help="使用模拟回答演练初筛和盲测"),
    stops: bool = typer.Option(False, "--stops", help="离线模拟无效题型提前停发"),
    examples: bool = typer.Option(False, "--examples", help="展示公开练习题及答案，不使用盲测题"),
) -> None:
    """离线查看候选题与实验计划，不联网、不调用模型、不修改指纹库。"""
    if choice:
        from verityprobe.probes.choice import plan as choice_plan

        if lexical or paired_format or stops:
            raise typer.BadParameter("--choice 不能与其他题型或 --stops 同用。")
        typer.echo(json.dumps(choice_plan(examples=examples, demo=demo), ensure_ascii=False, indent=2))
        return
    if paired_format:
        from verityprobe.probes.paired_format import plan as format_plan

        if lexical or stops:
            raise typer.BadParameter("--paired-format 不能与 --lexical 或 --stops 同用。")
        typer.echo(json.dumps(format_plan(examples=examples, demo=demo), ensure_ascii=False, indent=2))
        return
    if lexical:
        from verityprobe.lexical_lab import plan as lexical_plan

        if stops:
            raise typer.BadParameter("--stops 只适用于规则题实验。")
        typer.echo(json.dumps(lexical_plan(examples=examples, demo=demo), ensure_ascii=False, indent=2))
        return
    from verityprobe.blind_trial import plan, rehearsal, stop_demo
    from verityprobe.probes.rule_pairs import KINDS, generate

    output = plan()
    if stops:
        output["synthetic_stops"] = stop_demo()
    if demo:
        output["synthetic_only"] = rehearsal()
    if examples:
        output["practice_only"] = [
            {"kind": item.kind, "language": item.language, "prompts": item.prompts, "answers": item.answers}
            for kind in KINDS
            for item in (generate(kind, "practice", 0), generate(kind, "practice", 1))
        ]
    typer.echo(json.dumps(output, ensure_ascii=False, indent=2))


@app.command("library")
def manage_library(
    action: str = typer.Argument("status", help="status / update / rollback / unpin / enable / disable"),
) -> None:
    """管理发行版指纹。只有 update 会联网读取固定地址。"""
    from verityprobe.library import LibraryError
    from verityprobe.updates import LibraryStore

    store = LibraryStore()
    try:
        if action == "update":
            info = asyncio.run(store.check())
        elif action == "status":
            info = store.status()
        else:
            info = store.action(action)
    except (LibraryError, OSError, sqlite3.Error) as exc:
        code = str(exc) if isinstance(exc, LibraryError) else "storage_error"
        raise typer.BadParameter(f"指纹库操作未完成 / Library action failed ({code})") from None
    typer.echo(json.dumps(info, ensure_ascii=False, sort_keys=True))


@app.command()
def demo(
    scenario: str = typer.Option(
        "gpt_as_deepseek",
        help="模拟场景: gpt_as_deepseek | claude_as_kimi | genuine_gpt | partial_spoof_25pct",
    ),
    depth: ScanDepth = typer.Option("standard", help="扫描深度: quick | standard | deep"),
    json_out: Path | None = typer.Option(None, "--json-out", help="导出 JSON 报告路径"),
) -> None:
    """运行完全离线的模拟鉴定演示（无需任何 API Key）。"""
    engine = VerityProbeEngine()
    report = asyncio.run(engine.run_demo(scenario=scenario, depth=depth))
    _render_report(report)
    _save_report_if_requested(report, json_out, None)


@app.command()
def verify(
    api_mode: OpenAIAPIMode = typer.Option("auto", "--api-mode", help="OpenAI 接口模式"),
    base_url: str = typer.Option(..., "--base-url", help="待检测中转站的 Base URL"),
    api_key: str = typer.Option(..., "--api-key", envvar="VERITYPROBE_RELAY_KEY", help="中转站 API Key"),
    model: str = typer.Option(..., "--model", help="中转站宣称的模型 ID"),
    provider: str = typer.Option("openai_compat", help="中转站协议: openai_compat | anthropic | gemini"),
    repeat_check: bool = typer.Option(
        False, "--repeat-check",
        help="实验性双轮复核。仅普通标准档 GPT 或 Gemini 指纹库核验。两轮都需完整且不重复的回执 ID。首轮异常时最多追加 193 次请求，可能产生费用。",
    ),
    review_one_missing: bool = typer.Option(
        False, "--review-one-missing",
        help="配合 --repeat-check。仅限一次名单内的多词英文动物、水果或颜色名。最多追加 193 次收费请求。缺答时只建议复测。",
    ),
    direct_check: bool = typer.Option(
        False, "--direct-check",
        help="标准档直接替换核验。采用 V3 短答设置，长题每题最多 1,024 个输出 Token，可能增加费用。",
    ),
    match_settings: bool = typer.Option(
        False, "--match-settings", help="标准档直接采用签名基准参数，短答与分词上限 256，V3 新增六款长题上限 1024，可能增加用量"
    ),
    official_provider: str | None = typer.Option(None, "--official-provider", help="官方提供商（启用实时 A/B 对照）"),
    official_api_mode: OpenAIAPIMode = typer.Option("auto", "--official-api-mode", help="官方 OpenAI 接口模式"),
    official_key: str | None = typer.Option(None, "--official-key", help="官方 API Key（可留空自动读取环境变量/本地保存）"),
    official_model: str | None = typer.Option(None, "--official-model", help="官方模型 ID（默认与 --model 相同）"),
    depth: ScanDepth = typer.Option("standard", help="扫描深度: quick | standard | deep"),
    json_out: Path | None = typer.Option(None, "--json-out", help="导出 JSON 报告路径"),
    md_out: Path | None = typer.Option(None, "--md-out", help="导出 Markdown 报告路径"),
    adaptive: bool = typer.Option(
        False, "--adaptive", help="仅实时对照，边界结果每端最多追加 100 次短答探针，可能产生费用"
    ),
    focused: bool = typer.Option(
        False, "--focused", help="实验性集中采样，仅标准实时对照。每端 12 题各 15 次，题型减少，探针总数不变"
    ),
    contrast_profile: str | None = typer.Option(
        None, "--contrast-profile", help="实验性筛查，事先指定一份其他家族的本地指纹 ID。仅标准或深度实时对照，选错可能漏报。",
    ),
    split_delay: int = typer.Option(
        0, "--split-delay", min=0, max=MAX_SPLIT_DELAY,
        help="分时采样的间隔秒数，0 表示关闭。标准或深度实时对照首轮短答分两批，不增加探针。",
    ),
    check_bursts: bool = typer.Option(
        False, "--check-bursts", help="实验性短时集中检查，仅标准或深度实时对照，不增加请求，缓存可能导致误报"
    ),
    pool_history: bool = typer.Option(
        False, "--pool-history", help="实验性合并同型号历史回答，包含历史加权。仅使用独立且版本一致的可信指纹，可能增加误报"
    ),
    use_enrollment: bool = typer.Option(
        False, "--use-enrollment", help="实验性历史指纹加权，仅标准或深度实时对照，不增加探针，可能增加误报"
    ),
) -> None:
    """鉴定某个中转站接口的模型真伪。"""
    if review_one_missing and not repeat_check:
        raise typer.BadParameter("--review-one-missing 必须配合 --repeat-check 使用")
    if repeat_check and (official_provider or depth != "standard" or direct_check or match_settings):
        raise typer.BadParameter("--repeat-check 仅用于普通标准档指纹库核验，请关闭参数对齐选项")
    if direct_check and (official_provider or depth != "standard"):
        raise typer.BadParameter("--direct-check 仅适用于标准档指纹库核验")
    if match_settings and (official_provider or depth != "standard"):
        raise typer.BadParameter("--match-settings 仅适用于标准档指纹库核验")
    if focused and (not official_provider or depth != "standard"):
        raise typer.BadParameter("--focused 仅适用于标准档实时对照")
    if contrast_profile is not None and (not official_provider or depth == "quick" or not contrast_profile.strip()):
        raise typer.BadParameter("--contrast-profile 需要指纹 ID 和标准或深度实时对照")
    if split_delay and (not official_provider or depth == "quick"):
        raise typer.BadParameter("--split-delay 需要标准或深度实时对照")
    if check_bursts and (not official_provider or depth == "quick"):
        raise typer.BadParameter("--check-bursts 需要标准或深度实时对照")
    if pool_history and (not official_provider or depth == "quick"):
        raise typer.BadParameter("--pool-history 需要标准或深度实时对照")
    if use_enrollment and (not official_provider or depth == "quick"):
        raise typer.BadParameter("--use-enrollment 需要标准或深度实时对照")
    if adaptive and not official_provider:
        raise typer.BadParameter("--adaptive 需要 --official-provider 实时对照")
    if official_api_mode != "auto" and official_provider != "openai":
        raise typer.BadParameter("--official-api-mode 需要 --official-provider openai")
    if api_mode != "auto" and provider not in ("openai", "openai_compat"):
        raise typer.BadParameter("--api-mode 仅适用于 OpenAI 协议")
    target_ep = EndpointConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        provider=provider,  # type: ignore[arg-type]
    )
    engine = VerityProbeEngine()

    async def _run() -> VerificationReport:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("准备探针...", total=100)

            def cb(evt: dict) -> None:
                progress.update(task, total=max(evt.get("total", 100), 1), completed=evt.get("done", 0), description=evt.get("message", ""))

            if official_provider:
                preset = PROVIDER_PRESETS.get(official_provider)
                if not preset:
                    raise typer.BadParameter(f"未知的官方提供商: {official_provider}")
                resolved_key = official_key or resolve_provider_key(official_provider)
                if not resolved_key:
                    raise typer.BadParameter(f"请提供 --official-key 或先配置 {preset['env_var']}")
                off_ep = EndpointConfig(
                    base_url=preset["base_url"],
                    api_key=resolved_key,
                    model=official_model or model,
                    provider=preset["provider"],
                    api_mode=official_api_mode,
                )
                return await engine.verify_live_ab(
                    target_ep, off_ep, depth=depth, progress_cb=cb, adaptive=adaptive,
                    use_enrollment=use_enrollment, pool_history=pool_history, check_bursts=check_bursts,
                    focused=focused, split_delay=split_delay, contrast_profile=contrast_profile,
                )
            options = {"match_settings": True} if match_settings else {}
            if repeat_check:
                options["repeat_check"] = True
                if review_one_missing:
                    options["review_one_missing"] = True
            if direct_check:
                options["direct_check"] = True
            return await engine.verify_against_registry(
                target_ep, claimed_model=official_model or model, depth=depth, progress_cb=cb, **options
            )

    try:
        report = asyncio.run(_run())
    except ReferenceSettingsError as exc:
        flag = "--repeat-check" if repeat_check else "--direct-check" if direct_check else "--match-settings"
        raise typer.BadParameter(str(exc), param_hint=flag) from exc
    except ContrastError as exc:
        raise typer.BadParameter(str(exc), param_hint="--contrast-profile") from exc
    _render_report(report)
    _save_report_if_requested(report, json_out, md_out)


@app.command("plan-enrollment")
def preview_enrollment(
    path: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False, readable=True),
    as_json: bool = typer.Option(False, "--json", help="输出机器可读的试算结果"),
) -> None:
    """离线核对批量采集计划和预算，不使用密钥或发送请求。"""
    try:
        data = plan_enrollment(parse_plan(path.read_bytes()), FingerprintRegistry())
    except ValueError as exc:
        raise typer.BadParameter(f"无法试算，请检查计划文件中的模型、单价及文件冲突。{exc}") from exc
    if as_json:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2))
        return
    table = Table("厂商", "模型", "深度", "指纹", "探针", "请求", "情景费用 " + data["currency"])
    for row in data["rows"]:
        table.add_row(
            row["provider"] if row["api_mode"] == "auto" else f"{row['provider']} ({row['api_mode']})",
            row["model"], row["depth"], "更新" if row["refresh"] else "新建",
            str(row["probes"]), str(row["requests"]), row["scenario_cost"] or "未知",
        )
    console.print(table)
    price = data["scenario_cost"]
    price_text = f"{price} {data['currency']}" if price is not None else "未知（缺少单价）"
    console.print(
        f"共 {len(data['rows'])} 项，{data['families']} 个家族，{data['probes']} 次探针，"
        f"含预检和模型列表共 {data['requests']} 次请求。情景费用 {price_text}。"
    )
    if data["budget_status"] != "not_set":
        label = {"over": "超出预算", "unknown": "费用未知", "within": "符合所填预算"}[data["budget_status"]]
        console.print(f"{label}，按清单顺序可覆盖前 {data['covered_prefix']} 项。")
    console.print(
        "仅离线试算，未发起采集。输入按每个 UTF-8 字节一个 Token、输出按初始额度用满计算。"
        "不含封装、协商、额外推理和重试，实际费用可能更高，预算不限制真实扣费。"
    )


@app.command("enroll-batch")
def enroll_batch(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    execute: bool = typer.Option(False, "--execute", help="确认向官方接口发送请求并承担费用，已有同型号指纹会更新"),
    pause: bool = typer.Option(False, "--pause", help="让正在执行的计划在当前型号完成后暂停"),
    as_json: bool = typer.Option(False, "--json", help="输出机器可读的进度"),
) -> None:
    """查看批量采集进度。默认只读，明确指定 --execute 后才开始或恢复。"""
    if execute and pause:
        raise typer.BadParameter("--execute 和 --pause 不能同时使用")
    try:
        batch = EnrollmentBatch(parse_plan(path.read_bytes()), FingerprintRegistry())
        if pause:
            data = batch.pause()
        elif execute:
            def progress(row: dict) -> None:
                if not as_json:
                    typer.echo(f"已保存 {row['completed']}/{row['total']} 项，已计 {row['requests']} 次请求。")
            data = asyncio.run(batch.run(confirm=True, progress=progress))
        else:
            data = batch.status()
    except (BatchError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    except OSError:
        raise typer.BadParameter("无法读取计划或更新本地进度。请检查目录和磁盘空间。") from None
    if as_json:
        typer.echo(json.dumps(data, ensure_ascii=False))
    else:
        label = {
            "ready": "尚未开始", "running": "采集中", "paused": "已暂停",
            "interrupted": "上次中断，当前型号需要重采", "complete": "已完成",
            "missing_key": "请先配置下一厂商的官方密钥", "request_limit": "请求余额不足",
            "cost_limit": "试算金额余额不足", "unpriced": "缺少单价或输出额度",
            "changed": "已采集的文件发生变化，请核对后再试", "failed": "采集失败，请核对权限、服务、样本质量及本地存储",
        }[data["status"]]
        if data["pause_requested"]:
            label = "当前型号完成后将暂停"
        typer.echo(f"{label}。已保存 {data['completed']}/{data['total']} 项，已计请求 {data['requests']}/{data['limit']}。")
        if data["completed"] < data["total"]:
            row = batch.plan.models[data["completed"]]
            typer.echo(f"当前或下一项为 {row.provider} / {row.model} ({row.depth})。")
        if data["cost"] is not None:
            typer.echo(f"累计情景费用 {data['cost']} {data['currency']}。真实账单可能更高。")
        if not execute and not pause:
            typer.echo("本次只查看进度。--execute 会调用付费接口并更新同型号指纹。")
    if execute and data["status"] not in ("complete", "paused"):
        raise typer.Exit(1)


@app.command()
def enroll(
    provider: str = typer.Option(..., "--provider", help="官方提供商: openai | anthropic | gemini | xai | deepseek | qwen | kimi | glm | doubao"),
    model: str = typer.Option(..., "--model", help="官方模型 ID"),
    api_mode: OpenAIAPIMode = typer.Option("auto", "--api-mode", help="官方 OpenAI 接口模式"),
    api_key: str | None = typer.Option(None, "--api-key", help="官方 API Key（可留空读取环境变量/本地保存）"),
    display_name: str | None = typer.Option(None, "--name", help="展示名称"),
    depth: ScanDepth = typer.Option("standard", help="采集深度: quick | standard | deep"),
    save_dir: Path | None = typer.Option(None, "--save-dir", help="自定义保存目录"),
) -> None:
    """使用官方 API Key 采集并保存一份纯净的官方基准指纹。"""
    preset = PROVIDER_PRESETS.get(provider)
    if not preset:
        raise typer.BadParameter(f"未知的提供商: {provider}")
    if api_mode != "auto" and provider != "openai":
        raise typer.BadParameter("--api-mode 仅适用于 --provider openai")
    key = api_key or resolve_provider_key(provider)
    if not key:
        raise typer.BadParameter(f"未找到 API Key，请传入 --api-key 或设置 {preset['env_var']}")

    ep = EndpointConfig(
        base_url=preset["base_url"],
        api_key=key,
        model=model,
        provider=get_provider_type(provider),
        api_mode=api_mode,
    )
    family: ModelFamily = preset["family"]
    engine = VerityProbeEngine()

    async def _run() -> Path:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), console=console) as progress:
            task = progress.add_task("采集官方指纹...", total=100)

            def cb(evt: dict) -> None:
                progress.update(task, total=max(evt.get("total", 100), 1), completed=evt.get("done", 0), description=evt.get("message", ""))

            profile, path = await engine.enroll_official(
                ep,
                family=family,
                display_name=display_name or model,
                depth=depth,
                save_dir=save_dir,
                progress_cb=cb,
            )
            console.print(f"[green]采集完成![/] 指纹 ID: `{profile.profile_id}` | Self-JSD 基线: {profile.self_jsd_baseline}")
            return path

    try:
        out_path = asyncio.run(_run())
    except EnrollmentConflict as exc:
        raise typer.BadParameter(str(exc), param_hint="--model") from exc
    console.print(f"已保存至: {out_path}")


@app.command()
def identify(
    api_mode: OpenAIAPIMode = typer.Option("auto", "--api-mode", help="OpenAI 接口模式"),
    base_url: str = typer.Option(..., "--base-url", help="待溯源接口的 Base URL"),
    api_key: str = typer.Option(..., "--api-key", envvar="VERITYPROBE_RELAY_KEY", help="中转站 API Key"),
    model: str = typer.Option(..., "--model", help="接口使用的模型参数名"),
    provider: str = typer.Option("openai_compat", help="协议类型: openai_compat | anthropic | gemini"),
    depth: ScanDepth = typer.Option("standard", help="扫描深度: quick | standard | deep"),
    json_out: Path | None = typer.Option(None, "--json-out", help="导出 JSON 报告路径"),
    signed_pair: bool = typer.Option(
        False, "--signed-pair",
        help="标准档实验功能，仅在该协议两份签名基准中给出短答候选，不判定长题来源。短答和分词上限 256，Claude 长题初始上限 1024，可能增加费用。",
    ),
    usage_check: bool = typer.Option(
        False, "--usage-check",
        help="已配置私有范围的签名双型号复核。可能额外收费。OpenAI 最多 12 次，累计 20,000 Token 停发。Claude、Gemini 最多 4 次，累计 10,000 Token 停发。每次上限 2,048 输出 Token，末次可略超，不重试。",
    ),
    reasoning_check: bool = typer.Option(
        False, "--reasoning-check",
        help="仅限已配置私有范围的 Luna / Astra 签名双型号溯源。可能额外收费，最多追加 12 次请求，每次上限 2,048 输出 Token。累计 20,000 Token 停发，末次可略超。",
    ),
    recheck_siblings: bool = typer.Option(
        False, "--recheck-siblings",
        help="实验性逐题复核，仅标准或深度溯源。不增加请求，真实版本缺失时可能增加误认",
    ),
) -> None:
    """与本地参考库比较，返回候选家族及可区分的版本。"""
    if api_mode != "auto" and provider not in ("openai", "openai_compat"):
        raise typer.BadParameter("--api-mode 仅适用于 OpenAI 协议")
    if recheck_siblings and depth == "quick":
        raise typer.BadParameter("--recheck-siblings 仅适用于标准或深度溯源识别")
    ep = EndpointConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        api_mode=api_mode,
        provider=provider,  # type: ignore[arg-type]
    )
    engine = VerityProbeEngine()
    try:
        options = {"signed_pair": True} if signed_pair else {}
        if usage_check:
            options["usage_check"] = True
        if reasoning_check:
            options["reasoning_check"] = True
        report = asyncio.run(engine.identify(ep, depth=depth, recheck_siblings=recheck_siblings, **options))
    except ReferenceSettingsError as exc:
        hint = "--usage-check" if usage_check else "--reasoning-check" if reasoning_check else "--signed-pair"
        raise typer.BadParameter(str(exc), param_hint=hint) from exc
    _render_report(report)
    _save_report_if_requested(report, json_out, None)


@app.command("audit-library")
def check_library(
    as_json: bool = typer.Option(False, "--json", help="输出含各型号自检结果的 JSON"),
) -> None:
    """用现有指纹模拟缺少正确型号或家族，检查可能的误认。无需 API Key。"""
    report = audit_library(FingerprintRegistry().reference_profiles())
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
        return
    console.print(f"指纹库自检 · {report['models']} 个型号，{report['families']} 个家族")
    if report["excluded_conflicts"]:
        console.print(f"已排除 {report['excluded_conflicts']} 个跨家族同名 ID。请先核对标签。")
    if report["unknown_settings"]:
        console.print(f"{report['unknown_settings']} 个型号缺少完整采样设置，结果需复核。")
    if not report["models"]:
        console.print("暂无可用的真实指纹。请先录入不同家族的参考。")
        return
    for field, label in (("without_id", "隐藏型号"), ("without_family", "隐藏家族")):
        s = report[field]
        family = str(s["wrong_families"]) if s["tested"] else "—"
        model = str(s["wrong_ids"]) if s["id_compared"] else "—"
        console.print(
            f"{label} · 可测 {s['tested']}，证据不足 {s['insufficient']}，"
            f"误认家族 {family}，可比型号 {s['id_compared']}，误认型号 {model}"
        )
    table = Table("原型号", "隐藏型号后", "隐藏家族后")
    for row in report["rows"]:
        table.add_row(
            Text(row["model_id"]),
            Text(_audit_result(row["without_id"])),
            Text(_audit_result(row["without_family"])),
        )
    console.print(table)
    console.print(
        "隐藏后需保留两个可比家族。区分型号还需同族对照和至少 100 对短答。"
        "— 表示无法评估。自检仅复现库内混淆，不能推算线上准确率。"
    )


def _audit_result(result: dict) -> str:
    if result["status"] in ("wrong_family", "wrong_id"):
        return "误认 " + (result["called_id"] or result["called_family"])
    return {
        "family_only": "仅原家族",
        "abstained": "未归因",
        "insufficient": "证据不足",
    }[result["status"]]


@app.command("probe-quality")
def probe_quality(
    as_json: bool = typer.Option(False, "--json", help="输出不含原始回答的 JSON 统计"),
) -> None:
    """从本地指纹估算题目区分力，不发起模型请求。"""
    report = probe_quality_report(FingerprintRegistry().list_profiles())
    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if not report["probes"]:
        console.print(
            "没有可比题目。需要至少两个家族在相同设置下回答同一题，"
            "每个型号至少 8 条有效回答且有效率不低于 80%。"
        )
        return
    console.print(
        f"题目区分力 · {report['families']} 个家族，{report['models']} 个型号。"
        f"以同一型号的 {report['context_size']} 条回答为样本，比较下一条回答未出现过的概率。"
    )
    table = Table()
    table.add_column("题目")
    for column in ("家族数", "型号数", "同型号", "其他家族", "差值（百分点）"):
        table.add_column(column, justify="right")
    for row in report["probes"]:
        table.add_row(
            row["label_zh"], str(row["families"]), str(row["models"]),
            f"{row['same_unseen']:.1%}", f"{row['other_unseen']:.1%}", f"{100 * row['gap']:+.1f}",
        )
    console.print(table)
    console.print("差值越大，这道题越有助于区分库内家族。仅供分析，不能当作检出率，不改变扫描题组。")


def _health_text(health: dict) -> str:
    label = health["zh"]
    if health["planned"] is not None:
        label += f" {health['valid']}/{health['planned']}"
    if tasks := health.get("tasks"):
        label += f" · 行为题 {tasks['behavior_completed']}/{tasks['behavior_total']} · 难题 {tasks['hard_completed']}/{tasks['hard_total']}"
        if tasks["limited"]:
            label += " · 仅可筛查差异"
    if health["review_due"]:
        label += " · 建议复核" if health["age_days"] is not None else " · 日期待核对"
    return label


@app.command("audit-public")
def check_public(
    root: Path = typer.Argument(Path("fingerprints/official"),help="公开提交目录"),
    as_json: bool = typer.Option(False,"--json",help="输出审核统计与错误代码"),
) -> None:
    """离线审核公开指纹，不会上传文件或验证采集来源。"""
    try:
        result, _ = audit_public(root)
    except (OSError, SubmissionError):
        raise typer.BadParameter("无法读取公开指纹目录。") from None
    if as_json:
        typer.echo(json.dumps(result,ensure_ascii=False,indent=2))
    else:
        typer.echo(f"检查 {result['files']} 份，通过 {result['accepted']} 份，拒绝 {result['rejected']} 份。")
        for error in result["errors"]:
            typer.echo(f"文件 #{error['file']}  {' / '.join(error['codes'])}")
        for warning in result["warnings"]:
            typer.echo(f"文件 #{warning['file']}  {warning['code']}")
        typer.echo("文件按目录、文件名排序编号。仍需人工核对采集来源、型号和隐私。")
    if result["rejected"]:
        raise typer.Exit(1)


@app.command("export-public")
def export_public(
    profile_id: str,
    output_dir: Path = typer.Option(...,"--output-dir",help="公开版输出目录，已有文件不会被覆盖"),
) -> None:
    """从本机指纹生成供复核的公开版，不包含长答片段或备注。"""
    profile=FingerprintRegistry().get_profile(profile_id)
    if not profile or profile.source!="user":
        raise typer.BadParameter("请选择本机采集的真实指纹。")
    try:
        safe=prepare_public(profile)
        folder=output_dir/safe.family
        if output_dir.is_symlink() or folder.is_symlink():
            raise SubmissionError("unsafe_directory")
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(safe.profile_id+".json")
        content=public_bytes(safe)
        with path.open("xb") as f:
            f.write(content)
    except SubmissionError as exc:
        raise typer.BadParameter(f"公开版检查未通过（{exc}）。") from None
    except FileExistsError:
        raise typer.BadParameter("文件已存在，请使用其他空目录。") from None
    except (ValueError,OSError):
        raise typer.BadParameter("无法导出，请检查指纹和保存目录。") from None
    typer.echo(f"已生成 {path}。请核对短答词频与型号，尚未上传。")


@app.command("fingerprint-versions")
def fingerprint_versions(
    profile_id: str,
    as_json: bool = typer.Option(False, "--json", help="仅输出版本和统计，不含回答"),
) -> None:
    """查看本机指纹的历史、短答质量和最近一次更新前后的变化。"""
    try:
        data = FingerprintRegistry().versions(profile_id)
    except (EnrollmentConflict, OSError):
        raise typer.BadParameter("无法读取本地指纹版本，请核对指纹 ID 和文件状态。") from None
    if as_json:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2))
        return
    typer.echo(f"当前版本 {data['current']}  {data['created_at']}  {_health_text(data['health'])}")
    drift = data["drift"]
    if drift["available"]:
        verdict = "短答明显偏移，请复测" if drift["suspect"] else "未检出明显偏移"
        typer.echo(f"与上次保存的旧版比较，{verdict}（{drift['paired_answers']} 对，p={drift['permutation_p']}）。")
    elif data["versions"]:
        typer.echo("与上一次版本缺少可比证据，请核对样本、采样设置和文件状态。")
    else:
        typer.echo("暂无历史版本。")
    for v in data["versions"]:
        detail = f"{v['created_at']}  {_health_text(v['health'])}" if v["valid"] else "文件异常"
        typer.echo(f"{v['version']}  {detail}" + ("" if v["restorable"] else " · 不可恢复"))


@app.command("restore-fingerprint")
def restore_fingerprint(
    profile_id: str,
    version: str = typer.Option(..., "--version", help="要恢复的完整历史版本编号"),
    current: str = typer.Option(..., "--current", help="查看时的完整当前版本编号"),
) -> None:
    """恢复指定本地版本，先备份当前文件。不会发送模型请求。"""
    try:
        FingerprintRegistry().restore(profile_id, version, expected_current=current)
    except EnrollmentConflict as exc:
        raise typer.BadParameter(str(exc)) from None
    except OSError:
        raise typer.BadParameter("无法恢复版本，请检查本地存储。") from None
    typer.echo("已恢复指定版本，原版本保留在本地历史中。")


@app.command("list")
def list_profiles(
    as_json: bool = typer.Option(False, "--json", help="以 JSON 格式输出"),
) -> None:
    """列出本地指纹库中的所有官方/用户基准指纹。"""
    registry = FingerprintRegistry()
    profiles = registry.list_profiles()
    if as_json:
        console.print(json.dumps([p.model_dump() for p in profiles], indent=2, ensure_ascii=False))
        return
    if not profiles:
        console.print("[yellow]当前本地指纹库为空。[/] 请运行 `verityprobe web` 或 `verityprobe enroll` 采集官方模型指纹，或运行 `verityprobe demo` 体验离线模拟。")
        return
    table = Table(title="已录入的模型指纹库")
    table.add_column("指纹 ID", style="cyan")
    table.add_column("家族", style="magenta")
    table.add_column("模型 ID", style="green")
    table.add_column("深度")
    table.add_column("来源")
    table.add_column("探针数", justify="right")
    table.add_column("短答质量")
    for p in profiles:
        table.add_row(p.profile_id, p.family, p.model_id, p.depth, p.source, str(len(p.single_token)), _health_text(profile_health(p)))
    console.print(table)
