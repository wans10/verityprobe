"""FastAPI local web server for VerityProbe with SSE progress streaming."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from verityprobe import __version__
from verityprobe.config import (
    PROVIDER_PRESETS,
    get_preset_status,
    get_provider_type,
    redact_secret_values,
    resolve_provider_key,
    save_keys,
)
from verityprobe.engine import VerityProbeEngine
from verityprobe.enrollment_batch import BatchError, EnrollmentBatch
from verityprobe.enrollment_plan import parse_plan, plan_enrollment
from verityprobe.history import DEFAULT_HISTORY_FILE, HistoryStore
from verityprobe.models import (
    EndpointConfig,
    ModelFamily,
    OpenAIAPIMode,
    ScanDepth,
    VerificationReport,
)
from verityprobe.probes.single_token import DEPTH_CONFIG
from verityprobe.profile_health import profile_health
from verityprobe.providers import UnifiedLLMClient
from verityprobe.public_registry import SubmissionError, prepare_public, public_bytes
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry
from verityprobe.report import report_to_json, report_to_markdown
from verityprobe.schedule import MAX_SPLIT_DELAY
from verityprobe.stats import probe_quality_report

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="VerityProbe API", version=__version__)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory job store (single local user)
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_JOBS = 200
HISTORY_FILE: Path = DEFAULT_HISTORY_FILE


def _prune_jobs() -> None:
    if len(_JOBS) <= _MAX_JOBS:
        return
    removable = [jid for jid, job in _JOBS.items() if job.get("status") in ("completed", "failed")]
    for jid in removable:
        if len(_JOBS) <= _MAX_JOBS:
            break
        _JOBS.pop(jid, None)


def _get_registry() -> FingerprintRegistry:
    return FingerprintRegistry()


def _get_history() -> HistoryStore:
    return HistoryStore(history_file=HISTORY_FILE)


def _create_job(kind: str) -> tuple[str, asyncio.Queue[dict[str, Any]]]:
    _prune_jobs()
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    _JOBS[job_id] = {
        "job_id": job_id,
        "kind": kind,
        "status": "running",
        "progress": {"done": 0, "total": 100, "message": "正在初始化..."},
        "result": None,
        "error": None,
        "queue": queue,
    }
    _prune_jobs()
    return job_id, queue


def _push_progress(job_id: str, event: dict[str, Any]) -> None:
    job = _JOBS.get(job_id)
    if not job:
        return
    job["progress"] = event
    with contextlib.suppress(asyncio.QueueFull):
        job["queue"].put_nowait({"type": "progress", **event})


def _finish_job(job_id: str, result: Any) -> None:
    job = _JOBS.get(job_id)
    if not job:
        return
    job["status"] = "completed"
    job["result"] = result
    with contextlib.suppress(asyncio.QueueFull):
        job["queue"].put_nowait({"type": "completed", "job_id": job_id})


def _fail_job(job_id: str, error_msg: str) -> None:
    job = _JOBS.get(job_id)
    if not job:
        return
    job["status"] = "failed"
    job["error"] = error_msg
    with contextlib.suppress(asyncio.QueueFull):
        job["queue"].put_nowait({"type": "failed", "error": error_msg})


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class SaveKeysRequest(BaseModel):
    keys: dict[str, str] = Field(default_factory=dict)


class ListProviderModelsRequest(BaseModel):
    preset_id: str
    api_key: str = ""


class VerifyJobRequest(BaseModel):
    target_base_url: str
    target_api_key: str
    target_model: str
    target_api_mode: OpenAIAPIMode = "auto"
    target_provider: Literal["openai_compat", "anthropic", "gemini", "mock"] = "openai_compat"
    mode: Literal["live_ab", "registry"] = "live_ab"  # "live_ab" | "registry"
    official_preset: str = "openai"
    official_api_mode: OpenAIAPIMode = "auto"
    official_api_key: str = ""
    official_model: str = ""
    depth: ScanDepth = "standard"
    adaptive: bool = Field(default=False, strict=True)
    use_enrollment: bool = Field(default=False, strict=True)
    pool_history: bool = Field(default=False, strict=True)
    check_bursts: bool = Field(default=False, strict=True)
    split_delay: int = Field(default=0, strict=True, ge=0, le=MAX_SPLIT_DELAY)
    focused: bool = Field(default=False, strict=True)
    contrast_profile: str | None = Field(default=None, strict=True, min_length=1)


class EnrollJobRequest(BaseModel):
    api_mode: OpenAIAPIMode = "auto"
    preset_id: str
    api_key: str = ""
    model: str
    display_name: str = ""
    depth: ScanDepth = "standard"
    notes: str = ""


class IdentifyJobRequest(BaseModel):
    target_base_url: str
    target_api_key: str
    target_model: str
    target_api_mode: OpenAIAPIMode = "auto"
    target_provider: Literal["openai_compat", "anthropic", "gemini", "mock"] = "openai_compat"
    depth: ScanDepth = "standard"
    recheck_siblings: bool = Field(default=False, strict=True)


class DemoRequest(BaseModel):
    scenario: Literal["gpt_as_deepseek", "claude_as_kimi", "genuine_gpt", "partial_spoof_25pct"] = "gpt_as_deepseek"
    depth: ScanDepth = "standard"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.is_file():
        return HTMLResponse("<h1>VerityProbe UI assets not found.</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__}


@app.get("/api/presets")
async def presets() -> dict[str, Any]:
    return {
        "providers": get_preset_status(),
        "depths": [
            {"id": "quick", "label_zh": "快速初筛", "label_en": "Quick", "single_token_calls": DEPTH_CONFIG["quick"][0] * DEPTH_CONFIG["quick"][1]},
            {"id": "standard", "label_zh": "标准鉴定", "label_en": "Standard", "single_token_calls": DEPTH_CONFIG["standard"][0] * DEPTH_CONFIG["standard"][1]},
            {"id": "deep", "label_zh": "深度取证", "label_en": "Deep", "single_token_calls": DEPTH_CONFIG["deep"][0] * DEPTH_CONFIG["deep"][1]},
        ],
        "profile_count": len(_get_registry().list_profiles()),
    }


@app.post("/api/keys")
async def update_keys(req: SaveKeysRequest) -> dict[str, Any]:
    unknown = [k for k in req.keys if k not in PROVIDER_PRESETS]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"未知的提供商 / Unknown provider preset(s): {', '.join(unknown)}",
        )
    save_keys(req.keys)
    return {"status": "saved", "providers": get_preset_status()}


@app.post("/api/provider-models")
async def fetch_provider_models(req: ListProviderModelsRequest) -> dict[str, Any]:
    preset = PROVIDER_PRESETS.get(req.preset_id)
    if not preset:
        raise HTTPException(status_code=400, detail="未知的提供商 / Unknown provider preset")
    key = req.api_key.strip() or resolve_provider_key(req.preset_id)
    if not key:
        raise HTTPException(status_code=400, detail="请先填写或保存该提供商的官方 API Key")
    ep = EndpointConfig(
        base_url=preset["base_url"],
        api_key=key,
        model="list-check",
        provider=preset["provider"],
    )
    async with UnifiedLLMClient() as client:
        models = await client.list_models(ep)
    if models is None:
        return {"models": [], "warning": "未能自动拉取模型列表，请检查 Key 是否有效或手动输入模型 ID。"}
    return {"models": sorted(models), "count": len(models)}


@app.get("/api/profiles")
async def list_profiles() -> dict[str, Any]:
    profiles = _get_registry().list_profiles()
    return {
        "probe_quality": probe_quality_report(profiles),
        "profiles": [
            {
                "profile_id": p.profile_id,
                "family": p.family,
                "provider": p.provider,
                "model_id": p.model_id,
                "display_name": p.display_name,
                "depth": p.depth,
                "source": p.source,
                "created_at": p.created_at,
                "probe_count": len(p.single_token),
                "has_tokenizer": p.tokenizer.available,
                "self_jsd_baseline": p.self_jsd_baseline,
                "content_sha256": p.content_sha256[:12],
                "health": profile_health(p),
            }
            for p in profiles
        ]
    }


class RestoreRequest(BaseModel):
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_current: str = Field(pattern=r"^[a-f0-9]{64}$")


@app.get("/api/profiles/{profile_id}/versions")
def profile_versions(profile_id: str) -> dict:
    try:
        return _get_registry().versions(profile_id)
    except EnrollmentConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except OSError:
        raise HTTPException(status_code=409, detail="无法读取指纹版本，请刷新后重试。") from None


@app.post("/api/profiles/{profile_id}/restore")
def restore_profile(profile_id: str, req: RestoreRequest) -> dict:
    try:
        _get_registry().restore(profile_id, req.version, expected_current=req.expected_current)
    except EnrollmentConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except OSError:
        raise HTTPException(status_code=409, detail="无法保存指纹版本，请检查本机存储。") from None
    return {"restored": req.version}


@app.get("/api/profiles/{profile_id}/public")
def public_profile(profile_id: str) -> PlainTextResponse:
    profile = _get_registry().get_profile(profile_id)
    if profile is None or profile.source != "user":
        raise HTTPException(status_code=404, detail="请选择本机采集的真实指纹。")
    try:
        safe=prepare_public(profile)
        content=public_bytes(safe)
    except SubmissionError as exc:
        raise HTTPException(status_code=422, detail=f"无法生成公开版（{exc}）。") from None
    except ValueError:
        raise HTTPException(status_code=422, detail="无法生成公开版。") from None
    return PlainTextResponse(
        content=content,media_type="application/json",
        headers={"Content-Disposition":f'attachment; filename="{safe.profile_id}.json"'},
    )


@app.get("/api/profiles/{profile_id}/download")
async def download_profile(profile_id: str) -> PlainTextResponse:
    profile = _get_registry().get_profile(profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")
    return PlainTextResponse(
        content=json.dumps(profile.model_dump(), indent=2, ensure_ascii=False),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{profile.profile_id}.json"'},
    )


@app.delete("/api/profiles/{profile_id}")
async def delete_profile(profile_id: str) -> dict[str, Any]:
    try:
        ok = _get_registry().delete_profile(profile_id)
    except (ValueError, OSError):
        raise HTTPException(status_code=409, detail="删除未完成，请检查本地指纹及历史文件。") from None
    if not ok:
        raise HTTPException(status_code=404, detail="仅支持删除本机采集的指纹 / Profile not found in user store")
    return {"deleted": True, "profile_id": profile_id}


@app.post("/api/demo")
async def run_demo(req: DemoRequest) -> dict[str, Any]:
    engine = VerityProbeEngine(registry=_get_registry())
    report = await engine.run_demo(scenario=req.scenario, depth=req.depth)
    with contextlib.suppress(Exception):
        _get_history().add_report(report)
    job_id = f"demo_{report.report_id}"
    _JOBS[job_id] = {
        "job_id": job_id,
        "kind": "demo",
        "status": "completed",
        "progress": {"done": 1, "total": 1, "message": "模拟完成"},
        "result": report.model_dump(),
        "error": None,
        "queue": asyncio.Queue(),
    }
    _prune_jobs()
    return {"job_id": job_id, "report": report.model_dump()}


@app.post("/api/jobs/verify")
async def start_verify_job(req: VerifyJobRequest) -> dict[str, Any]:
    if req.target_api_mode != "auto" and req.target_provider != "openai_compat":
        raise HTTPException(status_code=400, detail="目标接口模式仅适用于 OpenAI 兼容协议")
    if not req.target_base_url.strip() or not req.target_model.strip():
        raise HTTPException(status_code=400, detail="请填写中转站地址和模型名称")

    if req.official_api_mode != "auto" and (req.mode != "live_ab" or req.official_preset != "openai"):
        raise HTTPException(status_code=400, detail="官方接口模式仅适用于 OpenAI 实时对照")
    if req.focused and (req.mode != "live_ab" or req.depth != "standard"):
        raise HTTPException(status_code=400, detail="集中采样仅适用于标准档实时对照")
    if req.contrast_profile is not None and (
        req.mode != "live_ab" or req.depth == "quick" or not req.contrast_profile.strip()
    ):
        raise HTTPException(status_code=400, detail="请在标准或深度实时对照中选择一份替代指纹")
    if req.split_delay and (req.mode != "live_ab" or req.depth == "quick"):
        raise HTTPException(status_code=400, detail="分时采样需要标准或深度实时对照")
    if req.check_bursts and (req.mode != "live_ab" or req.depth == "quick"):
        raise HTTPException(status_code=400, detail="短时集中检查需要标准或深度实时对照")
    if req.pool_history and (req.mode != "live_ab" or req.depth == "quick"):
        raise HTTPException(status_code=400, detail="历史合并检查需要标准或深度实时对照")
    if req.use_enrollment and (req.mode != "live_ab" or req.depth == "quick"):
        raise HTTPException(status_code=400, detail="历史指纹加权需要标准或深度实时对照")
    if req.adaptive and req.mode != "live_ab":
        raise HTTPException(status_code=400, detail="追加复测需要实时对照")
    job_id, _ = _create_job("verify")

    async def _worker() -> None:
        try:
            target_ep = EndpointConfig(
                base_url=req.target_base_url.strip(),
                api_key=req.target_api_key.strip(),
                model=req.target_model.strip(),
                provider=req.target_provider,  # type: ignore[arg-type]
                api_mode=req.target_api_mode,
            )
            async with UnifiedLLMClient() as client:
                engine = VerityProbeEngine(registry=_get_registry(), client=client)
                if req.mode == "live_ab":
                    preset = PROVIDER_PRESETS.get(req.official_preset)
                    if not preset:
                        raise ValueError(f"未知的官方提供商: {req.official_preset}")
                    off_key = req.official_api_key.strip() or resolve_provider_key(req.official_preset)
                    if not off_key:
                        raise ValueError(f"请填写 {preset['label_zh']} 的官方 API Key，或先在“官Key指纹采集”页保存。")
                    off_ep = EndpointConfig(
                        base_url=preset["base_url"],
                        api_key=off_key,
                        model=req.official_model.strip() or req.target_model.strip(),
                        provider=preset["provider"],
                        api_mode=req.official_api_mode,
                    )
                    report = await engine.verify_live_ab(
                        target_ep,
                        off_ep,
                        depth=req.depth,
                        adaptive=req.adaptive,
                        use_enrollment=req.use_enrollment,
                        pool_history=req.pool_history,
                        check_bursts=req.check_bursts,
                        focused=req.focused,
                        split_delay=req.split_delay,
                        contrast_profile=req.contrast_profile,
                        progress_cb=lambda evt: _push_progress(job_id, evt),
                    )
                else:
                    report = await engine.verify_against_registry(
                        target_ep,
                        claimed_model=req.official_model.strip() or req.target_model.strip(),
                        depth=req.depth,
                        progress_cb=lambda evt: _push_progress(job_id, evt),
                    )
            with contextlib.suppress(Exception):
                _get_history().add_report(report)
            _finish_job(job_id, report.model_dump())
        except Exception as exc:  # noqa: BLE001
            _fail_job(
                job_id,
                redact_secret_values(
                    str(exc),
                    extra_secrets=(
                        req.target_api_key.strip(),
                        req.official_api_key.strip(),
                        resolve_provider_key(req.official_preset) if req.mode == "live_ab" else "",
                    ),
                ),
            )

    asyncio.create_task(_worker())
    return {"job_id": job_id}


@app.post("/api/enrollment-plan")
async def preview_enrollment(request: Request) -> dict[str, Any]:
    """Preview only. Never resolve keys or enqueue a job, even for malformed input."""
    try:
        plan = parse_plan(await request.body())
        return plan_enrollment(plan, _get_registry())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


_BATCH_TASKS: set[asyncio.Task] = set()


def _batch_done(task: asyncio.Task) -> None:
    _BATCH_TASKS.discard(task)
    if not task.cancelled():
        # The durable checkpoint exposes interrupted work without raw exception text.
        task.exception()


@app.post("/api/enrollment-batch/{action}")
async def enrollment_batch(action: Literal["review", "start", "pause"], request: Request) -> dict:
    """Keep paid execution separate from the preview and require a fresh review."""
    try:
        plan = parse_plan(await request.body())
        batch = EnrollmentBatch(plan, _get_registry())
        if action == "review":
            return batch.review()
        if action == "pause":
            if request.headers.get("X-VerityProbe-Pause") != batch.id:
                raise HTTPException(status_code=409, detail="请先核对当前采集计划。")
            return batch.pause()
        ticket = request.headers.get("X-VerityProbe-Confirm")
        if not ticket or request.headers.get("X-VerityProbe-Execute") != "paid":
            raise HTTPException(status_code=400, detail="未确认真实采集，未发起请求。")
        task = asyncio.create_task(batch.run(confirm=True, ticket=ticket))
        _BATCH_TASKS.add(task)
        task.add_done_callback(_batch_done)
        await asyncio.sleep(0)
        if task.done():
            _BATCH_TASKS.discard(task)
            return task.result()
        return batch.status()
    except ValueError:
        raise HTTPException(status_code=422, detail="计划无效或指纹文件冲突。") from None
    except BatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except OSError:
        raise HTTPException(status_code=409, detail="无法读写采集进度，请检查本地存储。") from None


@app.post("/api/jobs/enroll")
async def start_enroll_job(req: EnrollJobRequest) -> dict[str, Any]:
    if req.api_mode != "auto" and req.preset_id != "openai":
        raise HTTPException(status_code=400, detail="指定接口模式仅适用于 OpenAI 采集")
    preset = PROVIDER_PRESETS.get(req.preset_id)
    if not preset:
        raise HTTPException(status_code=400, detail="未知的提供商")
    key = req.api_key.strip() or resolve_provider_key(req.preset_id)
    if not key:
        raise HTTPException(status_code=400, detail="请先填写或保存官方 API Key")
    if not req.model.strip():
        raise HTTPException(status_code=400, detail="请填写要采集的官方模型 ID")

    job_id, _ = _create_job("enroll")

    async def _worker() -> None:
        try:
            ep = EndpointConfig(
                base_url=preset["base_url"],
                api_key=key,
                model=req.model.strip(),
                provider=get_provider_type(req.preset_id),
                api_mode=req.api_mode,
            )
            family: ModelFamily = preset["family"]
            async with UnifiedLLMClient() as client:
                engine = VerityProbeEngine(registry=_get_registry(), client=client)
                profile, path = await engine.enroll_official(
                    ep,
                    family=family,
                    display_name=req.display_name.strip() or req.model.strip(),
                    depth=req.depth,
                    notes=req.notes.strip(),
                    progress_cb=lambda evt: _push_progress(job_id, evt),
                )
            _finish_job(
                job_id,
                {
                    "profile_id": profile.profile_id,
                    "family": profile.family,
                    "model_id": profile.model_id,
                    "depth": profile.depth,
                    "probe_count": len(profile.single_token),
                    "has_tokenizer": profile.tokenizer.available,
                    "self_jsd_baseline": profile.self_jsd_baseline,
                    "saved_path": str(path),
                },
            )
        except Exception as exc:  # noqa: BLE001
            _fail_job(
                job_id,
                redact_secret_values(
                    str(exc),
                    extra_secrets=(req.api_key.strip(), key),
                ),
            )

    asyncio.create_task(_worker())
    return {"job_id": job_id}


@app.post("/api/jobs/identify")
async def start_identify_job(req: IdentifyJobRequest) -> dict[str, Any]:
    if req.target_api_mode != "auto" and req.target_provider != "openai_compat":
        raise HTTPException(status_code=400, detail="目标接口模式仅适用于 OpenAI 兼容协议")
    if not req.target_base_url.strip() or not req.target_model.strip():
        raise HTTPException(status_code=400, detail="请填写接口地址与模型参数名")

    if req.recheck_siblings and req.depth == "quick":
        raise HTTPException(status_code=400, detail="逐题复核仅适用于标准或深度溯源识别")
    job_id, _ = _create_job("identify")

    async def _worker() -> None:
        try:
            ep = EndpointConfig(
                base_url=req.target_base_url.strip(),
                api_key=req.target_api_key.strip(),
                model=req.target_model.strip(),
                provider=req.target_provider,  # type: ignore[arg-type]
                api_mode=req.target_api_mode,
            )
            async with UnifiedLLMClient() as client:
                engine = VerityProbeEngine(registry=_get_registry(), client=client)
                report = await engine.identify(
                    ep,
                    depth=req.depth,
                    recheck_siblings=req.recheck_siblings,
                    progress_cb=lambda evt: _push_progress(job_id, evt),
                )
            with contextlib.suppress(Exception):
                _get_history().add_report(report)
            _finish_job(job_id, report.model_dump())
        except Exception as exc:  # noqa: BLE001
            _fail_job(
                job_id,
                redact_secret_values(
                    str(exc),
                    extra_secrets=(req.target_api_key.strip(),),
                ),
            )

    asyncio.create_task(_worker())
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job["job_id"],
        "kind": job["kind"],
        "status": job["status"],
        "progress": job["progress"],
        "result": job["result"],
        "error": job["error"],
    }


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str) -> StreamingResponse:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def _stream() -> AsyncGenerator[str, None]:
        if job["status"] in ("completed", "failed"):
            payload = {"type": job["status"], "job_id": job_id, "error": job["error"]}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            return

        queue: asyncio.Queue[dict[str, Any]] = job["queue"]
        while True:
            try:
                evt = await asyncio.wait_for(queue.get(), timeout=15.0)
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                if evt.get("type") in ("completed", "failed"):
                    break
            except TimeoutError:
                yield ": keepalive\n\n"
                if job["status"] in ("completed", "failed"):
                    break

    return StreamingResponse(_stream(), media_type="text/event-stream")


@app.get("/api/jobs/{job_id}/export")
async def export_job(job_id: str, format: str = Query("markdown", pattern="^(markdown|json)$")) -> PlainTextResponse:
    job = _JOBS.get(job_id)
    if not job or not job.get("result"):
        raise HTTPException(status_code=404, detail="Report not available")
    if job.get("kind") == "enroll":
        raise HTTPException(
            status_code=400,
            detail="指纹采集任务不支持导出鉴定报告 / Enrollment jobs cannot be exported as verification reports",
        )
    try:
        report = VerificationReport.model_validate(job["result"])
    except ValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail="任务结果不是有效的鉴定报告 / Job result is not an exportable verification report",
        ) from exc
    if format == "json":
        return PlainTextResponse(
            content=report_to_json(report),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{report.report_id}.json"'},
        )
    return PlainTextResponse(
        content=report_to_markdown(report),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{report.report_id}.md"'},
    )


@app.get("/api/history")
async def list_history() -> dict[str, Any]:
    return {"items": _get_history().list_summaries()}


@app.get("/api/history/{report_id}")
async def get_history_report(report_id: str) -> dict[str, Any]:
    report = _get_history().get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="History record not found")
    return {"report": report.model_dump()}


@app.get("/api/history/{report_id}/export")
async def export_history_report(
    report_id: str,
    format: str = Query("markdown", pattern="^(markdown|json)$"),
) -> PlainTextResponse:
    report = _get_history().get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="History record not found")
    if format == "json":
        return PlainTextResponse(
            content=report_to_json(report),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{report.report_id}.json"'},
        )
    return PlainTextResponse(
        content=report_to_markdown(report),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{report.report_id}.md"'},
    )


@app.delete("/api/history/{report_id}")
async def delete_history_report(report_id: str) -> dict[str, Any]:
    ok = _get_history().delete_report(report_id)
    if not ok:
        raise HTTPException(status_code=404, detail="History record not found")
    return {"deleted": True, "report_id": report_id}


@app.delete("/api/history")
async def clear_history() -> dict[str, Any]:
    count = _get_history().clear_all()
    return {"cleared": count}


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> FileResponse:
    svg_path = STATIC_DIR / "favicon.svg"
    return FileResponse(svg_path)
