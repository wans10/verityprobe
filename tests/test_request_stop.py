"""A hard stop must prevent dispatch, even with a synchronous transport."""

import asyncio

import pytest

from verityprobe.engine import VerityProbeEngine, _gather
from verityprobe.models import EndpointConfig, LLMResponse
from verityprobe.providers import RequestStopped


@pytest.mark.parametrize("kind", ["tokenizer", "behavioral", "hard", "single_token"])
@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("pause", [False, True])
async def test_stop_before_queue_can_dispatch(kind, workers, pause):
    started = []
    unwound = []
    error = RequestStopped("duplicate")
    ready = asyncio.Event()

    class Client:
        async def complete(self, ep, prompt, **kwargs):
            if kwargs["probe_kind"] != kind:
                return LLMResponse(text="7", prompt_tokens=42)
            n = len(started)
            started.append(n)
            try:
                if pause:
                    if len(started) == workers:
                        ready.set()
                    if n:
                        await asyncio.Event().wait()
                    await ready.wait()
                raise error
            finally:
                unwound.append(n)

    engine = VerityProbeEngine(client=Client(), concurrency=workers)
    ep = EndpointConfig(
        model="placeholder", provider="openai_compat", base_url="https://offline.invalid"
    )
    initial = asyncio.all_tasks()
    with pytest.raises(RequestStopped) as caught:
        async with asyncio.timeout(3):
            await engine.collect_fingerprint(ep, depth="standard")
    assert caught.value is error
    assert len(started) == (workers if pause else 1)
    assert sorted(unwound) == started
    assert not (asyncio.all_tasks() - initial)


async def test_gather_does_not_start_the_next_preflight_on_immediate_failure():
    called = []

    async def run(n):
        called.append(n)
        if n == 1:
            raise RequestStopped("budget")
        return n

    with pytest.raises(RequestStopped, match="budget"):
        await _gather(run(1), run(2))
    assert called == [1]
    assert await _gather(run(3), run(4)) == [3, 4]


async def test_midflight_error_cancels_waiter_before_sibling_callback():
    begun = []
    signal = asyncio.Event()

    async def first():
        await signal.wait()
        begun.append("late")

    async def second():
        signal.set()
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError, match="abort"):
        await _gather(first(), second())
    assert not begun


async def test_simultaneous_cancellation_allows_async_cleanup():
    ready = asyncio.Event()
    finished = []

    async def wait(i):
        try:
            if i == 1:
                ready.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finished.append(i)

    task = asyncio.create_task(_gather(wait(0), wait(1)))
    await asyncio.wait_for(ready.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sorted(finished) == [0, 1]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("wait", [False, True])
async def test_nested_queues_share_abort_only_inside_one_scan(reverse, wait):
    stopped = False
    ready = asyncio.Event()
    late = []
    outstanding = asyncio.all_tasks()
    root = RequestStopped("scan limit")

    async def endpoint(failing):
        sem = asyncio.Semaphore(1)

        async def item(i):
            nonlocal stopped
            async with sem:
                if stopped:
                    late.append(i)
                if failing:
                    if wait:
                        await ready.wait()
                    stopped = True
                    raise root
                if wait:
                    ready.set()
                    await asyncio.sleep(0)
                return i

        return await _gather(*(item(i) for i in range(13)))

    async def other_scan():
        return await _gather(*(asyncio.sleep(0, result=i) for i in range(8)))

    unrelated = asyncio.create_task(other_scan())
    with pytest.raises(RequestStopped) as caught:
        await _gather(endpoint(not reverse), endpoint(reverse))
    assert caught.value is root
    assert await unrelated == list(range(8))
    assert not late
    assert not (asyncio.all_tasks() - outstanding)


async def test_live_peer_queued_requests_never_start_after_fatal_error():
    stopped = False
    late = []

    class Client:
        async def list_models(self, ep):
            return None

        def configure_alias(self, *args):
            pass

        async def preflight(self, ep):
            return {"ok": True}

        async def complete(self, ep, prompt, **kwargs):
            nonlocal stopped
            if stopped:
                late.append((ep.model, kwargs["probe_id"]))
            if ep.model == "target":
                stopped = True
                raise RequestStopped("hard stop")
            return LLMResponse(text="7", prompt_tokens=42)

    ep = EndpointConfig(model="target", base_url="https://test.invalid", provider="openai_compat")
    other = ep.model_copy(update={"model": "reference"})
    with pytest.raises(RequestStopped, match="hard stop"):
        await VerityProbeEngine(client=Client(), concurrency=1).verify_live_ab(ep, other)
    assert not late


async def test_detached_scan_does_not_abort_parent_with_inherited_context():
    ready = asyncio.Event()

    async def fail():
        raise RequestStopped("detached")

    async def start():
        # An independently scheduled scan inherits context variables.
        with pytest.raises(RequestStopped, match="detached"):
            await asyncio.create_task(_gather(fail()))
        ready.set()
        return 1

    async def other():
        await ready.wait()
        return 2

    async with asyncio.timeout(2):
        assert await _gather(start(), other()) == [1, 2]
