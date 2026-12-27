import json
from itertools import product

import httpx
import pytest

from benchmarks.substitution_plan import (
    DOWNGRADES,
    PRIORITY_FILE,
    bundled_plan,
    plan,
    priority_plan,
)
from verityprobe.enrollment_plan import parse_plan, plan_enrollment
from verityprobe.library import decode_release
from verityprobe.models import EndpointConfig
from verityprobe.providers import UnifiedLLMClient, initial_capabilities
from verityprobe.updates import CURRENT_BUNDLE


def test_signed_plan_accounts_for_every_ordered_pair():
    result = bundled_plan()
    providers = {
        p.model_id: p.provider for p in decode_release(CURRENT_BUNDLE.read_bytes()).profiles
    }
    cases = result["cases"]
    assert result["library_version"] == 3
    assert result["p0"] == {"cross_provider": 96, "downgrade": 3, "version_swap": 0}
    assert result["controls"] == {"same_model": 12, "reverse_control": 3}
    assert result["unclassified"] == 30
    assert len(cases) == len(providers) ** 2 == 144
    assert {(c["claimed"], c["routed"]) for c in cases} == set(product(providers, repeat=2))
    for c in cases:
        a, b = c["claimed"], c["routed"]
        assert (c["scenario"] == "cross_provider") == (providers[a] != providers[b])
        assert (c["scenario"] == "same_model") == (a == b)
        assert (c["scenario"] == "downgrade") == ((a, b) in DOWNGRADES)
        assert (c["scenario"] == "reverse_control") == ((b, a) in DOWNGRADES)


def test_versions_require_an_explicit_pair():
    providers = {"alpha-v1": "lab", "alpha-v2": "lab", "alpha-latest": "lab"}
    assert plan(providers)["unclassified"] == 6
    data = plan(providers, versions=[("alpha-v2", "alpha-v1")])
    assert data["p0"]["version_swap"] == 2
    assert data["unclassified"] == 4
    assert all(
        "alpha-latest" not in (c["claimed"], c["routed"])
        for c in data["cases"]
        if c["scenario"] == "version_swap"
    )


@pytest.mark.parametrize("pair", [("a", "b"), ("b", "a"), ("a", "a"), ("a", "c")])
def test_reject_ambiguous_or_conflicting_scenarios(pair):
    with pytest.raises(ValueError):
        plan({"a": "lab", "b": "lab", "c": "other"}, downgrades=[("a", "b")], versions=[pair])


def test_priority_inventory_and_matrix(monkeypatch):
    import socket

    def deny(*args, **kwargs):
        pytest.fail("offline plan attempted a network call")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    expected = {
        "anthropic": [
            "claude-fable-5-2",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-haiku-5-5",
        ],
        "openai": ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
        "gemini": ["gemini-4-carbon", "gemini-4-neon", "gemini-helium", "gemini-4-hydrogen"],
    }
    report = priority_plan()
    assert [(item["provider"], item["model"]) for item in report["models"]] == [
        (p, m) for p, models in expected.items() for m in models
    ]
    missing = set()
    assert set(report["missing_models"]) == missing
    assert all(item["in_bundle"] == (item["model"] not in missing) for item in report["models"])
    assert report["p0"] == {"cross_provider": 96, "downgrade": 3, "version_swap": 0}
    assert report["controls"] == {"same_model": 12, "reverse_control": 3}
    assert report["unclassified"] == 30
    cases = report["cases"]
    assert len(cases) == len({(r["claimed"], r["routed"]) for r in cases}) == 144
    for r in cases:
        assert sorted(r["missing_references"]) == sorted({r["claimed"], r["routed"]} & missing)
    assert report["cases_with_both_references"] == 144
    assert [
        {k: v for k, v in r.items() if k != "missing_references"}
        for r in cases
        if not r["missing_references"]
    ] == bundled_plan()["cases"]


def test_priority_preview_is_standard_and_uses_responses(tmp_path):
    from verityprobe.registry import FingerprintRegistry

    targets = parse_plan(PRIORITY_FILE.read_bytes())
    preview = plan_enrollment(
        targets, FingerprintRegistry(tmp_path / "official", tmp_path / "user")
    )
    assert preview["preview_only"] and preview["families"] == 3
    assert preview["requests"] == 12 * 205
    for row in preview["rows"]:
        assert row["depth"] == "standard"
        assert row["api_mode"] == ("responses" if row["provider"] == "openai" else "auto")
    missing = set(priority_plan()["missing_models"])
    assert sum(r["requests"] for r in preview["rows"] if r["model"] in missing) == 0


@pytest.mark.parametrize(
    "entry", parse_plan(PRIORITY_FILE.read_bytes()).models, ids=lambda entry: entry.model
)
async def test_priority_model_request_uses_native_contract(entry):
    requests = []

    def serve(request):
        requests.append(request)
        payload = json.loads(request.content)
        if entry.provider == "gemini":
            assert request.url.path == f"/v1beta/models/{entry.model}:generateContent"
            cfg = payload["generationConfig"]
            assert cfg["thinkingConfig"] == {"thinkingLevel": "low"}
            assert cfg["maxOutputTokens"] == 256 and "temperature" not in cfg
            reply = {
                "candidates": [{"content": {"parts": [{"text": "7"}]}, "finishReason": "STOP"}]
            }
        elif entry.provider == "anthropic":
            assert request.url.path == "/v1/messages"
            assert payload["model"] == entry.model and "temperature" not in payload
            reply = {"content": [{"type": "text", "text": "7"}], "stop_reason": "end_turn"}
        else:
            assert request.url.path == "/v1/responses"
            assert payload["model"] == entry.model and payload["store"] is False
            reply = {"output_text": "7", "status": "completed"}
        return httpx.Response(200, json=reply)

    ep = EndpointConfig(
        provider=entry.provider,
        model=entry.model,
        api_mode=entry.api_mode,
        base_url="https://offline.invalid",
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        result = await client.complete(ep, "Return one digit")
    assert not result.raw_error and result.text == "7" and len(requests) == 1


def test_helium_does_not_match_unrelated_aliases():
    for name in ("gemini-helium", "models/gemini-helium"):
        ep = EndpointConfig(model=name, provider="gemini", base_url="https://offline.invalid")
        assert initial_capabilities(ep).reasoning_effort == "low"
        other = ep.model_copy(update={"model": name + "-custom"})
        assert initial_capabilities(other).reasoning_effort is None


def test_version_inventory_separates_claim_from_pair(monkeypatch):
    import socket

    from benchmarks.substitution_plan import version_plan

    def offline(*args, **kwargs):
        pytest.fail("version inventory went online")

    monkeypatch.setattr(socket.socket, "connect", offline)
    data = version_plan()
    assert data["library_version"] == 3
    assert data["version_directions"] == 4
    assert data["directions_with_claim_reference"] == 2
    assert data["directions_with_both_references"] == 0
    assert len(data["cases"]) == 8
    for family in ("sonnet", "opus"):
        latest, earlier = (f"claude-{family}-5-{n}" for n in (6, 5))
        rows = [row for row in data["cases"] if row["claimed"] in (latest, earlier)]
        assert {(r["claimed"], r["routed"]) for r in rows} == set(
            product((latest, earlier), repeat=2)
        )
        for r in rows:
            assert r["claim_in_bundle"] == (r["claimed"] == latest)
            assert r["missing_references"] == (
                [] if r["claimed"] == r["routed"] == latest else [earlier]
            )
            assert (r["scenario"] == "same_model") == (r["claimed"] == r["routed"])


def test_version_pairs_only_apply_to_expected_provider():
    providers = {
        "claude-opus-5-5": "anthropic",
        "claude-opus-5-6": "anthropic",
        "claude-sonnet-5-6": "anthropic",
    }
    assert plan(providers)["p0"]["version_swap"] == 2
    assert plan(dict.fromkeys(providers, "test"))["p0"]["version_swap"] == 0
    assert plan(providers, versions=())["p0"]["version_swap"] == 0
