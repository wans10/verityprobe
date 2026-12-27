"""Exercise the workbench through ASGI with no external model requests."""

import asyncio
import json

import httpx
import pytest

import verityprobe.web.app as web
from verityprobe.models import VerificationReport

PATH = "/api/jobs/verify-batch"


def target(index=0, **opts):
    return {
        "target_base_url": "https://relay.example/v1",
        "target_api_key": "opaque-relay-key",
        "target_model": f"model-{index}",
        "depth": "quick",
        "mode": "registry",
        **opts,
    }


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "HISTORY_FILE", tmp_path / "reports.json")
    monkeypatch.setattr(web, "_JOBS", {})
    monkeypatch.setattr(web, "resolve_provider_key", lambda _: "")


def client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app), base_url="http://test")


def fake_report(ep, mode):
    return VerificationReport(
        report_id=f"rep_{ep.model}",
        mode=mode,
        claimed_model=ep.model,
        target_base_url=ep.safe_url(),
        verdict="INCONCLUSIVE",
        confidence=0,
        summary_zh="模拟",
        summary_en="Synthetic",
    )


async def test_models_concurrent_ordered_and_isolated(monkeypatch):
    release = asyncio.Event()
    active = 0
    high = 0
    seen = []

    async def mock_registry(self, ep, *, claimed_model, depth, progress_cb):
        nonlocal active, high
        active += 1
        high = max(high, active)
        seen.append((ep.model, ep.api_key, claimed_model, depth))
        progress_cb({"done": 2, "total": 30})
        await release.wait()
        active -= 1
        if ep.model == "model-1":
            raise RuntimeError("failure " + ep.api_key)
        return fake_report(ep, "registry")

    monkeypatch.setattr(web.VerityProbeEngine, "verify_against_registry", mock_registry)
    async with client() as ac:
        payload = {"layout": "models", "items": [target(i) for i in range(4)]}
        res = await ac.post(PATH, json=payload)
        ids = res.json()["job_ids"]
        assert len(set(ids)) == 4 and "opaque" not in res.text
        await asyncio.sleep(0)
        assert [web._JOBS[j]["status"] for j in ids] == ["running", "running", "queued", "queued"]
        assert web._JOBS[ids[0]]["progress"]["done"] == 2
        release.set()
        await asyncio.gather(*web._VERIFY_TASKS)
        assert high == 2
        assert seen == [(f"model-{i}", "opaque-relay-key", f"model-{i}", "quick") for i in range(4)]
        jobs = [(await ac.get("/api/jobs/" + j)).json() for j in ids]
        assert [j["status"] for j in jobs] == ["completed", "failed", "completed", "completed"]
        assert "opaque-relay-key" not in json.dumps(jobs)
        assert jobs[2]["result"]["claimed_model"] == "model-2"
        assert len(web._get_history().list_summaries()) == 3
        assert web._JOBS[ids[1]]["error"]
        assert (await ac.get(f"/api/jobs/{ids[3]}/export?format=json")).status_code == 200


async def test_endpoints_use_distinct_protocols_and_credentials(monkeypatch):
    seen = []

    async def live(self, ep, ref, **kw):
        seen.append(
            (ep.base_url, ep.model, ep.provider, ep.api_mode, ep.api_key, ref.api_key, ref.model)
        )
        return fake_report(ep, "live_ab")

    monkeypatch.setattr(web.VerityProbeEngine, "verify_live_ab", live)
    monkeypatch.setattr(web, "resolve_provider_key", lambda _: "saved-direct-key")
    a = target(mode="live_ab", target_api_mode="responses", official_model="canonical")
    b = {
        **a,
        "target_base_url": "https://b.example",
        "target_api_key": "private-b",
        "target_provider": "anthropic",
        "target_api_mode": "auto",
    }
    async with client() as ac:
        res = await ac.post(PATH, json={"layout": "endpoints", "items": [a, b]})
        assert res.status_code == 200
        await asyncio.gather(*web._VERIFY_TASKS)
        assert seen == [
            (
                "https://relay.example/v1",
                "model-0",
                "openai_compat",
                "responses",
                "opaque-relay-key",
                "saved-direct-key",
                "canonical",
            ),
            (
                "https://b.example",
                "model-0",
                "anthropic",
                "auto",
                "private-b",
                "saved-direct-key",
                "canonical",
            ),
        ]


async def test_different_official_presets_never_share_keys(monkeypatch):
    requests = []

    async def live(self, ep, ref, **kw):
        requests.append((ep.model, ref.provider, ref.api_key, ref.model))
        return fake_report(ep, "live_ab")

    monkeypatch.setattr(web.VerityProbeEngine, "verify_live_ab", live)
    a = target(mode="live_ab", official_api_key="provider-1")
    b = target(
        1,
        mode="live_ab",
        official_preset="gemini",
        official_api_key="provider-2",
        official_model="other",
    )
    async with client() as ac:
        res = await ac.post(PATH, json={"layout": "models", "items": [a, b]})
        assert res.status_code == 200
        await asyncio.gather(*web._VERIFY_TASKS)
        assert requests == [
            ("model-0", "openai", "provider-1", "model-0"),
            ("model-1", "gemini", "provider-2", "other"),
        ]


@pytest.mark.parametrize(
    ("layout", "items"),
    [
        ("models", [target()]),
        ("models", [target(), target()]),
        ("models", [target(), target(1, target_api_key="other")]),
        ("models", [target(), target(1, target_base_url="https://other.example")]),
        ("models", [target(), target(1, depth="deep")]),
        ("models", [target(), target(1, target_model="  ")]),
        ("models", [target(), target(1, adaptive=True)]),
        ("models", [target(), target(1, mode="invalid")]),
        ("models", [target(mode="live_ab", official_api_key="key"), target(1, mode="live_ab")]),
        ("endpoints", [target(), target(target_base_url="https://relay.example")]),
        ("endpoints", [target(), target(target_base_url="https://relay.example/v1/messages")]),
        ("endpoints", [target(), target(target_base_url="https://relay.example/v1beta")]),
        ("endpoints", [target(), target(target_base_url="https://relay.example/v1/responses")]),
        ("endpoints", [target(), target(target_base_url="https://RELAY.example:443/v1/")]),
        ("endpoints", [target(), target(1, target_base_url="https://b.example")]),
        ("endpoints", [target(), target(target_base_url="https://b.example?key=opaque-relay-key")]),
        (
            "endpoints",
            [target(), target(target_base_url="https://b.example", official_model="different")],
        ),
        ("endpoints", [target(), target(target_base_url="file:///tmp")]),
        (
            "endpoints",
            [
                target(),
                target(
                    target_base_url="https://b.example",
                    target_provider="gemini",
                    target_api_mode="responses",
                ),
            ],
        ),
    ],
)
async def test_reject_plan_before_starting_work(layout, items):
    async with client() as ac:
        res = await ac.post(PATH, json={"layout": layout, "items": items})
        assert res.status_code in (400, 422)
        assert not web._JOBS and "opaque-relay-key" not in res.text


@pytest.mark.parametrize("value", [True, 0, 5, "2"])
async def test_concurrency_validation_does_not_echo_input(value):
    async with client() as ac:
        res = await ac.post(
            PATH, json={"layout": "models", "items": [target(), target(1)], "concurrency": value}
        )
        assert res.status_code == 422 and not web._JOBS and "opaque-relay-key" not in res.text
