"""Sequential enrollment with durable per-model progress and pre-send accounting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from verityprobe.config import DEFAULT_HOME, PROVIDER_PRESETS, resolve_provider_key
from verityprobe.engine import VerityProbeEngine
from verityprobe.enrollment_plan import (
    EnrollmentPlan,
    PlanItem,
    enrollment_target,
    plan_enrollment,
    scenario_price,
)
from verityprobe.models import PROBE_PACK_VERSION, EndpointConfig, FingerprintProfile
from verityprobe.providers import RequestStopped, UnifiedLLMClient
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry


class BatchError(RuntimeError):
    """Only fixed local diagnostics may leave the runner."""


class Busy(BatchError):
    pass


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    batch_id: str
    pack: str = PROBE_PACK_VERSION
    status: Literal[
        "ready",
        "running",
        "paused",
        "interrupted",
        "complete",
        "missing_key",
        "request_limit",
        "cost_limit",
        "unpriced",
        "failed",
        "changed",
    ] = "ready"
    requests: int = Field(default=0, ge=0)
    cost: Decimal = Field(default=Decimal(0), ge=0)
    cost_unknown: bool = False
    active_limit: int = Field(default=0, ge=0)
    active_budget: Decimal | None = Field(default=None, ge=0)
    completed: list[str] = Field(default_factory=list)
    pending: str = ""
    previous: str = ""
    run_id: str = ""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _save(path: Path, state: Checkpoint) -> None:
    # Persist a reservation before handing the request to the HTTP transport.
    # Losing a process may overcount a request. It must never give the budget back.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            body = state.model_dump_json().encode()
            tmp.write(
                json.dumps({"checkpoint": json.loads(body), "checksum": _digest(body)}).encode()
            )
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    # An OS-backed SQLite writer lock also works across CLI/web processes.
    # A crash releases the lock without relying on PID files or elapsed time.
    try:
        connection = sqlite3.connect(path, timeout=0)
    except sqlite3.Error:
        raise BatchError("无法打开本地采集锁，请检查存储目录。") from None
    with closing(connection) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                raise Busy("已有批量采集在运行。") from None
            raise BatchError("无法锁定本地采集进度。") from None
        yield


def _request_cost(request: httpx.Request, item: PlanItem) -> Decimal | None:
    """Same byte/full-output scenario as the preview, including protocol retries."""
    if request.method == "GET":
        return Decimal(0)
    try:
        payload = json.loads(request.content)
        if "contents" in payload:
            prompt = payload["contents"][0]["parts"][0]["text"]
            limit = payload["generationConfig"]["maxOutputTokens"]
        elif "input" in payload:
            prompt = payload["input"]
            limit = payload["max_output_tokens"]
        else:
            prompt = payload["messages"][0]["content"]
            limit = payload.get("max_tokens", payload.get("max_completion_tokens"))
        if not isinstance(prompt, str) or type(limit) is not int or limit <= 0:
            return None
        return scenario_price(item, len(prompt.encode()), limit)
    except (KeyError, TypeError, IndexError, ValueError):
        return None


class EnrollmentBatch:
    """A plan is its own resume handle. Only the two limits can change in place."""

    def __init__(
        self,
        plan: EnrollmentPlan,
        registry: FingerprintRegistry,
        *,
        directory: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.plan = plan
        self.registry = registry
        self.transport = transport
        identity = plan.model_dump(mode="json", exclude={"budget", "request_budget"})
        # Equivalent decimal spellings should resume the same paid work.
        for row in identity["models"]:
            # Preserve the exact checkpoint ID of batches created before mode selection.
            if row["api_mode"] == "auto":
                del row["api_mode"]
            for field in ("input_per_million", "output_per_million"):
                if row[field] is not None:
                    row[field] = format(Decimal(row[field]).normalize(), "f")
        self.id = _digest(json.dumps(identity, sort_keys=True).encode())
        self.directory = directory or DEFAULT_HOME / "batches"
        self.path = self.directory / (self.id + ".json")
        self.lock = self.directory / "active.lock"
        self.preview = plan_enrollment(plan, registry)
        self.limit = (
            plan.request_budget if plan.request_budget is not None else self.preview["requests"]
        )

    def _load(self) -> Checkpoint:
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return Checkpoint(batch_id=self.id)
        try:
            record = json.loads(data)
            body = json.dumps(record["checkpoint"], separators=(",", ":")).encode()
            if record["checksum"] != _digest(body):
                raise ValueError
            state = Checkpoint.model_validate_json(body)
        except (ValueError, TypeError, KeyError, RecursionError):
            raise BatchError("本地进度文件损坏，已停止，避免重复采集。") from None
        if (
            state.batch_id != self.id
            or state.pack != PROBE_PACK_VERSION
            or len(state.completed) + bool(state.pending) > len(self.plan.models)
            or (state.status == "complete" and len(state.completed) != len(self.plan.models))
        ):
            raise BatchError("计划或题包与进度不符，已停止。")
        return state

    def _pause_file(self, state: Checkpoint) -> Path:
        return self.directory / (_digest(state.run_id.encode()) + ".pause")

    def _snapshot(self, state: Checkpoint) -> dict:
        done = len(state.completed)
        budget = state.active_budget if state.status == "running" else self.plan.budget
        return {
            "batch_id": self.id,
            "status": state.status,
            "completed": done,
            "total": len(self.plan.models),
            "requests": state.requests,
            "limit": state.active_limit if state.status == "running" else self.limit,
            "budget": None if budget is None else format(budget, "f"),
            "currency": self.plan.currency,
            "cost": None
            if self.preview["unpriced"] or state.cost_unknown
            else format(state.cost, "f"),
            "pause_requested": state.status == "running" and self._pause_file(state).exists(),
        }

    def status(self) -> dict:
        return self._status(self._load())

    def _status(self, state: Checkpoint) -> dict:
        if state.status == "running":
            try:
                with _exclusive(self.lock):
                    state = self._load()
                    if state.status == "running":
                        state.status = "interrupted"
            except Busy:
                pass
        if state.status != "running":
            try:
                self._recover(state)
                if len(state.completed) == len(self.plan.models):
                    state.status = "complete"
            except EnrollmentConflict:
                state.status = "changed"
        return self._snapshot(state)

    def review(self) -> dict:
        """Bind the Web confirmation to the reviewed inputs and the current checkpoint."""
        state = self._load()
        ticket = self._ticket(state)
        data = self._status(state)
        return {
            **data,
            "confirmation": ticket,
            "rows": self.preview["rows"],
            "plan": self.plan.model_dump(mode="json"),
        }

    def _ticket(self, state: Checkpoint) -> str:
        return _digest(
            (
                self.plan.model_dump_json()
                + state.model_dump_json()
                + json.dumps(self.preview["rows"], sort_keys=True)
            ).encode()
        )

    def pause(self) -> dict:
        state = self._load()
        if state.status == "running":
            self._pause_file(state).touch(mode=0o600)
        return self.status()

    def _stored(self, index: int) -> tuple[str, str]:
        target = enrollment_target(self.plan.models[index])
        if not self.registry.check_destination(target):
            return "", ""
        raw = self.registry.destination(target).read_bytes()
        current = FingerprintProfile.model_validate_json(raw)
        return _digest(raw), current.notes if current.content_sha256 else ""

    def _recover(self, state: Checkpoint) -> None:
        for index, digest in enumerate(state.completed):
            if self._stored(index)[0] != digest:
                raise EnrollmentConflict("已保存的指纹发生变化。")
        if state.pending:
            # A crash can occur after the registry publishes the file, but
            # before the completion record lands. Recognize only our own save.
            actual, notes = self._stored(len(state.completed))
            if actual and notes == state.pending:
                state.completed.append(actual)
                state.pending = state.previous = ""
            elif actual != state.previous:
                raise EnrollmentConflict("正在采集的指纹已被其他任务更新。")

    async def run(
        self,
        *,
        confirm: bool = False,
        progress: Callable[[dict], None] | None = None,
        ticket: str | None = None,
    ) -> dict:
        if confirm is not True:
            raise BatchError("需要明确确认真实采集及可能产生的费用。")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _exclusive(self.lock):
            state = self._load()
            if ticket is not None and ticket != self._ticket(state):
                raise BatchError("计划或进度已变更，请重新核对。")
            if state.status == "complete":
                return self._status(state)
            state.active_limit = self.limit
            state.active_budget = self.plan.budget
            state.run_id = uuid.uuid4().hex
            try:
                self._recover(state)
                state.status = "running"
                _save(self.path, state)
                while len(state.completed) < len(self.plan.models):
                    index = len(state.completed)
                    if self._pause_file(state).exists():
                        state.status = "paused"
                        break
                    await self._collect(state, index)
                    actual, notes = self._stored(index)
                    if not actual or notes != state.pending:
                        raise EnrollmentConflict("指纹写入后校验失败。")
                    state.completed.append(actual)
                    state.pending = state.previous = ""
                    _save(self.path, state)
                    if progress is not None:
                        progress(self._snapshot(state))
                    await asyncio.sleep(0)
                else:
                    state.status = "complete"
            except asyncio.CancelledError:
                state.status = "interrupted"
                raise
            except RequestStopped as exc:
                state.status = exc.reason
            except EnrollmentConflict:
                state.status = "changed"
            except Exception:
                # Provider errors can contain sensitive material. Never persist
                # exception text, headers, raw replies or account credentials.
                state.status = "failed"
            finally:
                _save(self.path, state)
                self._pause_file(state).unlink(missing_ok=True)
            return self._snapshot(state)

    async def _collect(self, state: Checkpoint, index: int) -> None:
        item = self.plan.models[index]
        row = self.preview["rows"][index]
        budget = self.plan.budget
        if state.requests + row["requests"] > self.limit:
            raise RequestStopped("request_limit")
        if budget is not None:
            if row["scenario_cost"] is None or state.cost_unknown:
                raise RequestStopped("unpriced")
            if state.cost + Decimal(row["scenario_cost"]) > budget:
                raise RequestStopped("cost_limit")
        key = resolve_provider_key(item.provider)
        if not key:
            raise RequestStopped("missing_key")
        preset = PROVIDER_PRESETS[item.provider]
        ep = EndpointConfig(
            base_url=preset["base_url"], provider=preset["provider"], model=item.model,
            api_key=key, api_mode=item.api_mode,
        )
        state.previous = self._stored(index)[0]
        state.pending = "batch-" + uuid.uuid4().hex
        _save(self.path, state)

        async def reserve(request: httpx.Request) -> None:
            # No await between checking, reserving and persisting. All tasks
            # run on this event loop under the same cross-process batch lock.
            if state.requests >= self.limit:
                raise RequestStopped("request_limit")
            cost = _request_cost(request, item)
            if budget is not None:
                if cost is None:
                    raise RequestStopped("unpriced")
                if state.cost + cost > budget:
                    raise RequestStopped("cost_limit")
            state.requests += 1
            state.cost_unknown |= cost is None
            state.cost += cost or Decimal(0)
            try:
                _save(self.path, state)
            except OSError:
                raise RequestStopped("failed") from None

        async with UnifiedLLMClient(transport=self.transport, before_request=reserve) as client:
            await VerityProbeEngine(self.registry, client).enroll_official(
                ep, depth=item.depth, family=preset["family"], notes=state.pending
            )
