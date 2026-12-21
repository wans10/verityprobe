"""Tests for the FastAPI local web server and SSE/export endpoints."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from modelprint.web.app import app

client = TestClient(app)


def test_index_and_health():
    r = client.get("/")
    assert r.status_code == 200
    assert "ModelPrint" in r.text

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"


def test_presets_never_expose_raw_keys():
    r = client.get("/api/presets")
    assert r.status_code == 200
    data = r.json()
    assert len(data["providers"]) >= 4
    for p in data["providers"]:
        assert "api_key" not in p
        assert "masked_key" in p


def test_demo_and_export_markdown_and_json():
    r = client.post("/api/demo", json={"scenario": "gpt_as_deepseek", "depth": "quick"})
    assert r.status_code == 200
    payload = r.json()
    job_id = payload["job_id"]
    report = payload["report"]
    assert report["verdict"] == "FAKE_SPOOFED"
    assert report["closest_families"][0]["family"] == "deepseek"

    md = client.get(f"/api/jobs/{job_id}/export?format=markdown")
    assert md.status_code == 200
    assert "ModelPrint 鉴定报告" in md.text
    assert "FAKE SPOOFED" in md.text

    js = client.get(f"/api/jobs/{job_id}/export?format=json")
    assert js.status_code == 200
    assert js.json()["verdict"] == "FAKE_SPOOFED"


async def test_verify_job_with_mock_route_and_sse():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        r = await ac.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "mock://spoof-gpt-as-deepseek",
                "target_api_key": "sk-test-relay",
                "target_model": "sim-gpt-flagship",
                "target_provider": "mock",
                "mode": "registry",
                "depth": "quick",
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]

        # Fetch profiles route sanity check
        profs = await ac.get("/api/profiles")
        assert profs.status_code == 200
        assert "profiles" in profs.json()

        # Stream SSE events until completion
        async with ac.stream("GET", f"/api/jobs/{job_id}/events") as stream:
            assert stream.status_code == 200
            chunks = [chunk async for chunk in stream.aiter_text()]
            body = "".join(chunks)
            assert "completed" in body or "failed" in body

        job = await ac.get(f"/api/jobs/{job_id}")
        assert job.status_code == 200
        assert job.json()["status"] == "completed"
        assert job.json()["result"]["claimed_model"] == "sim-gpt-flagship"


def test_history_api_persistence_export_and_delete(tmp_path, monkeypatch):
    import modelprint.web.app as web_app

    hist_file = tmp_path / "history.json"
    monkeypatch.setattr(web_app, "HISTORY_FILE", hist_file)

    with TestClient(app) as tc:
        demo_res = tc.post("/api/demo", json={"scenario": "gpt_as_deepseek", "depth": "quick"})
        assert demo_res.status_code == 200
        report_id = demo_res.json()["report"]["report_id"]

        hist = tc.get("/api/history")
        assert hist.status_code == 200
        items = hist.json()["items"]
        assert len(items) == 1
        assert items[0]["report_id"] == report_id
        assert items[0]["verdict"] == "FAKE_SPOOFED"

        detail = tc.get(f"/api/history/{report_id}")
        assert detail.status_code == 200
        assert detail.json()["report"]["report_id"] == report_id

        md = tc.get(f"/api/history/{report_id}/export?format=markdown")
        assert md.status_code == 200
        assert "ModelPrint 鉴定报告" in md.text

        dele = tc.delete(f"/api/history/{report_id}")
        assert dele.status_code == 200
        assert dele.json()["deleted"] is True

        assert tc.get("/api/history").json()["items"] == []
