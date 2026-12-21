"""Tests for the FastAPI local web server and SSE/export endpoints."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

import verityprobe.config as mp_config
import verityprobe.web.app as web_app
from verityprobe.web.app import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_user_state(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(mp_config, "KEYS_FILE", tmp_path / "keys.json")
    web_app._JOBS.clear()
    yield
    web_app._JOBS.clear()


def test_index_and_health():
    r = client.get("/")
    assert r.status_code == 200
    assert "VerityProbe" in r.text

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
    assert "VerityProbe 鉴定报告" in md.text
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
    import verityprobe.web.app as web_app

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
        assert "VerityProbe 鉴定报告" in md.text

        dele = tc.delete(f"/api/history/{report_id}")
        assert dele.status_code == 200
        assert dele.json()["deleted"] is True

        assert tc.get("/api/history").json()["items"] == []


def test_export_enroll_job_returns_400():
    web_app._JOBS["job_enroll_test"] = {
        "job_id": "job_enroll_test",
        "kind": "enroll",
        "status": "completed",
        "progress": {"done": 1, "total": 1, "message": "ok"},
        "result": {"profile_id": "p1", "family": "openai", "model_id": "gpt-6"},
        "error": None,
        "queue": None,
    }
    r = client.get("/api/jobs/job_enroll_test/export?format=markdown")
    assert r.status_code == 400


def test_strict_api_input_validation():
    assert client.post("/api/demo", json={"scenario": "nonexistent_scenario"}).status_code == 422
    assert (
        client.post(
            "/api/jobs/verify",
            json={
                "target_base_url": "https://relay.test/v1",
                "target_api_key": "sk-test",
                "target_model": "gpt-6",
                "target_provider": "bogus_provider",
            },
        ).status_code
        == 422
    )
    assert client.post("/api/keys", json={"keys": {"unknown_prov": "sk-test"}}).status_code == 400


def test_jobs_store_evicts_oldest_completed():
    for i in range(web_app._MAX_JOBS + 15):
        web_app._JOBS[f"done_{i}"] = {
            "job_id": f"done_{i}",
            "kind": "demo",
            "status": "completed",
            "progress": {},
            "result": {},
            "error": None,
            "queue": None,
        }
    web_app._create_job("verify")
    assert len(web_app._JOBS) <= web_app._MAX_JOBS
    assert "done_0" not in web_app._JOBS


async def test_url_path_secret_redacted_in_job_and_history():
    opaque = "opaque-secret-token-xyz987654"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        r = await ac.post(
            "/api/jobs/verify",
            json={
                "target_base_url": f"https://relay.invalid/token/{opaque}/v1",
                "target_api_key": opaque,
                "target_model": "gpt-6",
                "target_provider": "openai_compat",
                "mode": "registry",
                "depth": "quick",
            },
        )
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        async with ac.stream("GET", f"/api/jobs/{job_id}/events") as stream:
            await stream.aread()
        job = (await ac.get(f"/api/jobs/{job_id}")).json()
        assert opaque not in str(job)
        hist = (await ac.get("/api/history")).json()
        assert opaque not in str(hist)


async def test_equivalent_url_encodings_redacted_everywhere():
    from urllib.parse import quote, quote_plus

    secrets = [
        ("tok/abc:def", quote("tok/abc:def", safe="").lower()),
        ("tok space key", quote("tok space key", safe="").lower()),
        ("tok space key", quote_plus("tok space key", safe="")),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        for raw_secret, encoded_variant in secrets:
            r = await ac.post(
                "/api/jobs/verify",
                json={
                    "target_base_url": f"https://relay.invalid/path/{encoded_variant}/v1",
                    "target_api_key": raw_secret,
                    "target_model": "gpt-6",
                    "target_provider": "openai_compat",
                    "mode": "registry",
                    "depth": "quick",
                },
            )
            assert r.status_code == 200
            job_id = r.json()["job_id"]
            async with ac.stream("GET", f"/api/jobs/{job_id}/events") as stream:
                await stream.aread()
            job_txt = str((await ac.get(f"/api/jobs/{job_id}")).json())
            hist_txt = str((await ac.get("/api/history")).json())
            md_txt = (await ac.get(f"/api/jobs/{job_id}/export?format=markdown")).text
            js_txt = (await ac.get(f"/api/jobs/{job_id}/export?format=json")).text
            for surface in (job_txt, hist_txt, md_txt, js_txt):
                assert encoded_variant.lower() not in surface.lower()
                assert raw_secret not in surface


async def test_raw_secret_with_query_and_fragment_delimiters_redacted_completely():
    cases = [
        ("secprefix?secsuffix", "secprefix"),
        ("hashpre#hashfrag", "hashpre"),
        ("mixpre/mid?q=1#end", "mixpre"),
    ]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as ac:
        for raw_secret, prefix in cases:
            r = await ac.post(
                "/api/jobs/verify",
                json={
                    "target_base_url": f"https://relay.invalid/path/{raw_secret}/v1",
                    "target_api_key": raw_secret,
                    "target_model": "gpt-6",
                    "target_provider": "openai_compat",
                    "mode": "registry",
                    "depth": "quick",
                },
            )
            assert r.status_code == 200
            job_id = r.json()["job_id"]
            async with ac.stream("GET", f"/api/jobs/{job_id}/events") as stream:
                await stream.aread()
            job_txt = str((await ac.get(f"/api/jobs/{job_id}")).json())
            hist_txt = str((await ac.get("/api/history")).json())
            md_txt = (await ac.get(f"/api/jobs/{job_id}/export?format=markdown")).text
            js_txt = (await ac.get(f"/api/jobs/{job_id}/export?format=json")).text
            for surface in (job_txt, hist_txt, md_txt, js_txt):
                assert raw_secret not in surface
                assert prefix not in surface
