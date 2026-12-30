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
    assert result["p0"] == {"cross_provider": 96, "downgrade": 18, "version_swap": 0}
    assert result["controls"] == {"same_model": 12, "reverse_control": 18}
    assert result["unclassified"] == 0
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
    assert report["p0"] == {"cross_provider": 96, "downgrade": 18, "version_swap": 0}
    assert report["controls"] == {"same_model": 12, "reverse_control": 18}
    assert report["unclassified"] == 0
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
@pytest.mark.parametrize(
    "suffix",
    [
        None,
        "",
        "/v1/",
        "/v1beta",
        "/v1/responses",
        "/v1/chat/completions/",
        "/v1/messages",
        "/v1beta/models/other:generateContent",
        "/v1beta/models",
        "/v1/v1beta/",
    ],
)
async def test_priority_model_request_uses_native_contract(entry, suffix):
    requests = []
    prefix = "" if suffix is None else "/tenant"
    base_url = "https://offline.invalid"
    if suffix is not None:
        base_url += f":8443{prefix}{suffix}?variant=blue#local"

    def serve(request):
        requests.append(request)
        assert request.url.host == "offline.invalid" and request.url.port == (
            None if suffix is None else 8443
        )
        assert (
            request.url.query == (b"" if suffix is None else b"variant=blue")
            and not request.url.fragment
        )
        if request.method == "GET":
            version = "v1beta" if entry.provider == "gemini" else "v1"
            assert request.url.path == f"{prefix}/{version}/models"
            return httpx.Response(
                200,
                json={
                    "data": [{"id": entry.model}],
                    "models": [{"name": f"models/{entry.model}"}],
                },
            )
        payload = json.loads(request.content)
        if entry.provider == "gemini":
            assert request.url.path == f"{prefix}/v1beta/models/{entry.model}:generateContent"
            cfg = payload["generationConfig"]
            assert cfg["thinkingConfig"] == {"thinkingLevel": "low"}
            assert cfg["maxOutputTokens"] == 256 and "temperature" not in cfg
            reply = {
                "candidates": [{"content": {"parts": [{"text": "7"}]}, "finishReason": "STOP"}]
            }
        elif entry.provider == "anthropic":
            assert request.url.path == f"{prefix}/v1/messages"
            assert payload["model"] == entry.model and "temperature" not in payload
            reply = {"content": [{"type": "text", "text": "7"}], "stop_reason": "end_turn"}
        else:
            assert request.url.path == f"{prefix}/v1/responses"
            assert payload["model"] == entry.model and payload["store"] is False
            reply = {"output_text": "7", "status": "completed"}
        return httpx.Response(200, json=reply)

    ep = EndpointConfig(
        provider=entry.provider,
        model=entry.model,
        api_mode=entry.api_mode,
        base_url=base_url,
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(serve)) as client:
        assert await client.list_models(ep) == {entry.model}
        result = await client.complete(ep, "Return one digit")
    assert not result.raw_error and result.text == "7" and len(requests) == 2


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


def test_ui_and_client_agree_on_batch_addresses_and_model_order():
    import shutil
    import subprocess
    from pathlib import Path

    from verityprobe.providers import api_prefix

    if not shutil.which("node"):
        pytest.skip("Node.js required for UI checks")
    paths = [
        "",
        "/a/b",
        "/v1",
        "/V1beta/",
        "/v1beta//v1",
        "/edge/v1/messages",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1beta/models/x:generateContent/",
        "/v3",
        "/v4",
        "/compatible-mode/v1",
        "/gateway/v1beta/models",
        "/gateway/v10",
    ]
    names = parse_plan(PRIORITY_FILE.read_bytes()).models
    ordered = [
        entry.model
        for provider in ["openai", "anthropic", "gemini"]
        for entry in names
        if entry.provider == provider
    ]
    script = Path(__file__).parents[1] / "src/verityprobe/web/static/targets.js"
    check = """
const { paths, models } = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const assert = require("node:assert/strict");
for (const [input, expected] of paths) assert.equal(targetFields.prefix(input), expected);
models.forEach((name, i) => assert.equal(targetFields.rank(name), i));
"""
    subprocess.run(
        ["node", "-e", script.read_text() + check],
        input=json.dumps({"paths": [(p, api_prefix(p)) for p in paths], "models": ordered}),
        text=True,
        check=True,
    )


def test_all_tiers_are_directional_without_inventing_versions():
    from benchmarks.substitution_plan import EXPERIMENTAL_TIERS, LEGACY_DOWNGRADES, tier_plan

    matrix = tier_plan()
    assert matrix["experimental"] and matrix["model_calls"] == 0
    assert matrix["directions_with_both_references"] == 18
    assert len(matrix["normal_controls"]) == len(set(matrix["normal_controls"])) == 12
    directions = {(r["claimed"], r["routed"]) for r in matrix["downgrades"]}
    controls = {(r["claimed"], r["routed"]) for r in matrix["reverse_controls"]}
    assert len(directions) == len(controls) == 18 and directions.isdisjoint(controls)
    assert controls == {(b, a) for a, b in directions}
    assert {(r["claimed"], r["routed"]) for r in matrix["downgrades"] if r["legacy"]} == set(
        LEGACY_DOWNGRADES
    )
    assert ("claude-fable-5-2", "claude-opus-5-6") in directions
    assert ("claude-sonnet-5-6", "claude-haiku-5-5") in directions
    for provider, tier in EXPERIMENTAL_TIERS.items():
        assert sum(r["provider"] == provider for r in matrix["downgrades"]) == 6
        assert sum((x, y) in directions for x in tier for y in tier) == 6
        assert plan(dict.fromkeys(tier, "unknown"))["unclassified"] == 12
        assert plan(dict.fromkeys(tier, provider), downgrades=())["unclassified"] == 12
    assert plan({"claude-sonnet-5-6": "anthropic", "claude-sonnet-5-5": "anthropic"})["p0"] == {
        "cross_provider": 0,
        "downgrade": 0,
        "version_swap": 2,
    }


def test_tier_coverage_requires_a_matching_provider_and_complete_inventory(monkeypatch):
    from benchmarks import substitution_plan as sp

    inventory = sp.priority_plan()
    models = inventory["models"]
    models[0]["provider"] = "other"
    models[4]["in_bundle"] = False
    models.pop()
    monkeypatch.setattr(sp, "priority_plan", lambda: inventory)
    result = sp.tier_plan()
    assert result["directions_with_both_references"] == 9
    assert len(result["normal_controls"]) == 12
    for fwd, rev in zip(result["downgrades"], result["reverse_controls"], strict=True):
        assert fwd["missing_references"] == rev["missing_references"][::-1]
        assert set(fwd["missing_references"]) == {fwd["claimed"], fwd["routed"]} & {
            "claude-fable-5-2",
            "gpt-6.3-astra",
            "gemini-4-hydrogen",
        }
