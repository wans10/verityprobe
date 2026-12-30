"""Regression tests for black-box verification and open-set attribution."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from verityprobe.engine import VerityProbeEngine
from verityprobe.models import (
    EndpointConfig,
    FingerprintProfile,
    ModelFamily,
    ProtocolDNA,
    SingleTokenDistribution,
)
from verityprobe.probes.single_token import normalize_single_token_answer
from verityprobe.providers import UnifiedLLMClient
from verityprobe.registry import FingerprintRegistry
from verityprobe.report import report_to_markdown
from verityprobe.stats import (
    assess_identification,
    compare_single_token_profiles,
    fuse_verification_verdict,
    rank_candidate_models,
)


def _fp(family: ModelFamily, model_id: str, tag: str, n: int = 12) -> FingerprintProfile:
    return FingerprintProfile(
        profile_id=f"{family}-{model_id}",
        model_id=model_id,
        display_name=model_id,
        provider="openai_compat",
        family=family,
        single_token={
            f"p{i}": SingleTokenDistribution(
                probe_id=f"p{i}", counts={f"{tag}{i}": n - 1, "rare": 1}, total_trials=n
            )
            for i in range(10)
        },
    )


def _registry(tmp_path: Path) -> FingerprintRegistry:
    return FingerprintRegistry(tmp_path / "official", tmp_path / "user")


def test_monte_carlo_p_counts_ties_and_is_reproducible():
    a = _fp("openai", "a", "a").single_token
    b = _fp("deepseek", "b", "b").single_token
    same = compare_single_token_profiles(a, a)
    diff = compare_single_token_profiles(a, b)
    assert same["permutation_p"] == 1.0
    assert diff["permutation_p"] == 1 / (1 + diff["n_permutations"])
    assert diff == compare_single_token_profiles(a, b)
    assert diff["paired_answers"] == 120
    assert diff["coverage"] == 1.0


@pytest.mark.parametrize("kind", ["sparse", "constant", "unique", "failed"])
def test_low_information_cannot_verify_even_with_matching_token_counts(kind: str):
    a = _fp("openai", "a", "a").single_token
    b = _fp("openai", "b", "b").single_token
    for i, row in enumerate(b.values()):
        if kind == "sparse":
            row.counts = {"a": 1}
        if kind == "constant":
            row.counts = {"OK": 12}
        if kind == "unique":
            a[f"p{i}"].counts = {f"a{j}": 1 for j in range(12)}
            row.counts = {f"b{j}": 1 for j in range(12)}
        if kind == "failed":
            row.counts = {f"a{i}": 4}
            row.error_count = 8
    st = compare_single_token_profiles(a, b)
    tok = dict(available=True, num_probes=12, rel_l1_error=0, exact_match_ratio=1, similarity=1)
    result = fuse_verification_verdict(st, tok, {}, ProtocolDNA())
    assert not st["sufficient_data"]
    assert result[0] == "INCONCLUSIVE"
    assert result[1] == 0


def test_metadata_and_sampling_confounds():
    a = _fp("openai", "a", "a").single_token
    st = compare_single_token_profiles(a, a)
    dna = ProtocolDNA(official_model_exists=False, model_echo_mismatch=True)
    assert fuse_verification_verdict(st, {}, {}, dna)[0] == "VERIFIED_GENUINE"
    assert fuse_verification_verdict(st, {}, {}, dna, sampling_mismatch=True)[0] == "INCONCLUSIVE"
    st_diff = compare_single_token_profiles(a, _fp("kimi", "b", "b").single_token)
    assert fuse_verification_verdict(st_diff, {}, {}, dna)[0] == "SUSPICIOUS_MODIFIED"


def test_open_set_rejection_and_separate_family_and_id():
    target = _fp("unknown", "alias", "k")
    kimi = _fp("kimi", "k1", "k")
    glm = _fp("glm", "g1", "g")
    sibling = _fp("kimi", "k2", "x")
    ambiguous = _fp("kimi", "k3", "k")
    _, single = rank_candidate_models(target, [kimi])
    assert single[0].posterior_prob is None
    assert assess_identification(single).level == "unknown"
    _, tied = rank_candidate_models(target, [kimi, _fp("glm", "g2", "k")])
    assert assess_identification(tied).reason == "ambiguous_family"
    _, foreign = rank_candidate_models(target, [glm, sibling])
    assert assess_identification(foreign).reason == "weak_match"
    _, distinct = rank_candidate_models(target, [kimi, glm])
    assert assess_identification(distinct).level == "family"
    assert assess_identification(distinct).model_id is None
    _, near = rank_candidate_models(target, [kimi, glm, ambiguous])
    assert assess_identification(near).reason == "ambiguous_model"
    _, full = rank_candidate_models(target, [kimi, sibling, glm])
    decision = assess_identification(full)
    assert decision.level == "model_candidate"
    assert decision.family == "kimi" and decision.model_id == "k1"
    assert assess_identification(full, mixed_backend=True).level == "unknown"


def test_duplicates_simulations_and_pack_mismatches_do_not_bias_ranking():
    target = _fp("deepseek", "deliberately-wrong-claim", "k")
    kimi = _fp("kimi", "k1", "k")
    glm = _fp("glm", "g1", "g")
    dup = glm.model_copy(update={"profile_id": "repeat"})
    demo = _fp("qwen", "q1", "k").model_copy(update={"source": "demo"})
    old = _fp("doubao", "d1", "k").model_copy(update={"probe_pack_version": "other"})
    families, matches = rank_candidate_models(target, [glm, kimi, dup, old, demo])
    assert [m.model_id for m in matches] == ["k1", "g1"]
    assert [f["family"] for f in families] == ["kimi", "glm"]
    assert families == rank_candidate_models(target, [glm, kimi])[0]


def test_checksum_and_no_unsafe_prefix(tmp_path: Path):
    registry = _registry(tmp_path)
    path = registry.save_profile(_fp("openai", "gpt-4o-mini", "n"))
    assert registry.find_by_model_id("gpt-4o-mini") is not None
    assert registry.find_by_model_id("gpt-4o") is None
    raw = json.loads(path.read_text())
    raw["family"] = "deepseek"
    path.write_text(json.dumps(raw))
    assert registry.list_profiles() == []


async def test_empty_or_single_family_abstains_without_billing(tmp_path: Path):
    def unexpected(_: httpx.Request):
        pytest.fail("No calls when attribution is impossible")

    ep = EndpointConfig(base_url="https://relay.invalid/v1", model="alias")
    async with UnifiedLLMClient(transport=httpx.MockTransport(unexpected)) as client:
        engine = VerityProbeEngine(client=client, registry=_registry(tmp_path))
        for candidates in ([], [_fp("kimi", "one", "k")]):
            report = await engine.identify(ep, candidate_profiles=candidates)
            assert report.identification.level == "unknown"
            assert report.verdict == "INCONCLUSIVE"
            assert report.probe_stats["total_calls"] == 0


async def test_alias_comparison_and_progress(tmp_path: Path):
    engine = VerityProbeEngine(registry=_registry(tmp_path))
    alias = EndpointConfig(base_url="mock://genuine-relay-gpt", model="alias", provider="mock")
    direct = EndpointConfig(
        base_url="mock://official-gpt", model="sim-gpt-flagship", provider="mock"
    )
    events = []
    report = await engine.verify_live_ab(alias, direct, progress_cb=events.append)
    assert report.verdict == "VERIFIED_GENUINE"
    assert report.reference_info["model_id"] == direct.model
    assert report.reference_info["listed_for_account"] is True
    assert [e["done"] for e in events] == list(range(407))
    md = report_to_markdown(report)
    assert "p =" in md and "有效回答对数 180" in md
    assert "置信概率" not in md and "估算掺假比例" not in md


async def test_identification_does_not_verify_a_claim(tmp_path: Path):
    engine = VerityProbeEngine(registry=_registry(tmp_path))
    profiles = await engine.build_demo_candidates()
    ep = EndpointConfig(base_url="mock://official-glm", model="gpt-pose", provider="mock")
    report = await engine.identify(ep, candidate_profiles=profiles)
    assert report.verdict == "INCONCLUSIVE"
    assert report.identification.family == "glm"
    assert report.identification.model_id is None
    assert "候选" in report_to_markdown(report)


@pytest.mark.parametrize(
    ("probe", "answer"),
    [
        ("num_1_10_en", "999"),
        ("num_1_100_zh", "抱歉，我不能回答。"),
        ("coin_flip_en", "<think>heads"),
        ("rps_en", "maybe"),
        ("letter_az_en", "error"),
    ],
)
def test_invalid_replies_are_not_fingerprints(probe: str, answer: str):
    assert normalize_single_token_answer(probe, answer) == ""


async def test_reasoning_and_error_reflections_are_not_answers():
    secret = "sk-DO-NOT-STORE"
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert "temperature" not in body and body["reasoning_effort"] == "low"
        if len(requests) == 1:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "", "reasoning_content": "42"}}]}
            )
        return httpx.Response(401, json={"error": "Invalid credential " + secret})

    ep = EndpointConfig(base_url="https://relay.invalid/v1", model="gpt-6.2-sol", api_key=secret, api_mode="chat_completions")
    async with UnifiedLLMClient(transport=httpx.MockTransport(handle)) as client:
        assert not (await client.preflight(ep))["ok"]
        pf = await client.preflight(ep)
        assert not pf["ok"] and secret not in json.dumps(pf)
        assert "401" in pf["error"]
    ep.base_url = f"https://user:{secret}@relay.invalid/v1?key={secret}#private"
    assert ep.safe_url() == "https://relay.invalid/v1"


async def test_live_alias_keeps_credentials_separate_and_interleaves_samples(tmp_path: Path):
    import asyncio

    from verityprobe.probes.single_token import get_probes_for_depth
    from verityprobe.providers import MOCK_PERSONAS

    probes, repeats = get_probes_for_depth("quick")
    by_prompt = {probe.prompt: probe.probe_id for probe in probes}
    outstanding = set()
    secrets = {"api.openai.com": "sk-official-test", "relay.invalid": "sk-relay-test"}
    seen = {host: [] for host in secrets}

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        assert request.headers["authorization"] == f"Bearer {secrets[host]}"
        if request.method == "GET":
            assert host == "api.openai.com"
            return httpx.Response(200, json={"data": [{"id": "different-model"}]})
        body = json.loads(request.content)
        assert body["model"] == ("alias" if host == "relay.invalid" else "gpt-6.2-sol")
        assert "temperature" not in body
        if host == "api.openai.com":
            assert request.url.path == "/v1/responses" and body["reasoning"]["effort"] == "low"
            prompt = body["input"]
        else:
            assert request.url.path == "/v1/chat/completions" and body["reasoning_effort"] == "low"
            prompt = body["messages"][0]["content"]
        answer = "7"
        if prompt in by_prompt:
            pid = by_prompt[prompt]
            assert (host, pid) not in outstanding
            outstanding.add((host, pid))
            seen[host].append(pid)
            await asyncio.sleep(0)
            outstanding.remove((host, pid))
            options = list(MOCK_PERSONAS["sim-gpt-flagship"]["single_token"][pid])
            answer = options[seen[host].count(pid) % len(options)]
        if host == "api.openai.com":
            return httpx.Response(200, json={
                "model": "gpt-6.2-sol", "output_text": answer,
                "usage": {"input_tokens": 10 + len(prompt), "output_tokens": 1},
            })
        return httpx.Response(
            200,
            json={
                "model": "gpt-6.2-sol",
                "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": 10 + len(prompt), "completion_tokens": 1},
            },
        )

    alias = EndpointConfig(
        base_url="https://relay.invalid/v1", model="alias", api_key=secrets["relay.invalid"]
    )
    direct = EndpointConfig(
        base_url="https://api.openai.com/v1",
        provider="openai",
        model="gpt-6.2-sol",
        api_key=secrets["api.openai.com"],
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(handler)) as client:
        engine = VerityProbeEngine(registry=_registry(tmp_path), client=client)
        report = await engine.verify_live_ab(alias, direct, depth="quick")
    assert report.verdict == "VERIFIED_GENUINE"
    assert report.reference_info["listed_for_account"] is False
    for calls in seen.values():
        assert calls == list(by_prompt.values()) * repeats
    for key in secrets.values():
        assert key not in report.model_dump_json()


async def test_native_claude_route_omits_unsupported_temperature_and_retries_truncation():
    limits = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        assert "temperature" not in body
        limits.append(body["max_tokens"])
        if len(limits) == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "max_tokens",
                    "content": [{"type": "thinking", "thinking": "ignore"}],
                },
            )
        return httpx.Response(200, json={"content": [{"type": "text", "text": "7"}]})

    ep = EndpointConfig(
        base_url="https://api.anthropic.com/v1", model="claude-opus-5-5", provider="anthropic"
    )
    async with UnifiedLLMClient(transport=httpx.MockTransport(handle)) as client:
        pf = await client.preflight(ep)
        assert (await client.complete(ep, "Reply 7")).text == "7"
    assert pf["ok"] and pf["api_mode"] == "messages" and pf["sample_text"] == "7"
    assert not pf["supports_temperature"]
    assert limits == [256, 512, 512]


@pytest.mark.parametrize("depth", ["quick", "standard", "deep"])
async def test_same_model_demo_is_consistent_across_depths(depth):
    report = await VerityProbeEngine().run_demo("genuine_gpt", depth=depth)
    assert report.verdict == "VERIFIED_GENUINE"
    assert report.identification.family == "openai"


async def test_registry_alias_preserves_the_requested_name(tmp_path: Path):
    engine = VerityProbeEngine(registry=_registry(tmp_path))
    direct = EndpointConfig(
        base_url="mock://official-gpt", model="sim-gpt-flagship", provider="mock"
    )
    relay = EndpointConfig(base_url="mock://genuine-relay-gpt", model="alias", provider="mock")
    await engine.enroll_official(direct, family="openai")
    report = await engine.verify_against_registry(relay, claimed_model=direct.model)
    assert report.claimed_model == "alias"
    assert report.reference_info["model_id"] == direct.model
    assert report.verdict == "VERIFIED_GENUINE"
    assert report.identification.level == "unknown"
    assert "相似度" in report_to_markdown(report)
