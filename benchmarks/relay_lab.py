"""Full, offline, synthetic relay trials. No real model endpoint or keys are accepted."""

from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass

import httpx

from benchmarks.new_api_smoke import FIXTURE, RUNNER, gateway
from verityprobe.cross_provider import V3
from verityprobe.engine import VerityProbeEngine
from verityprobe.library import decode_release
from verityprobe.models import EndpointConfig
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS, build_tokenizer_prompt
from verityprobe.providers import MOCK_PERSONAS, UnifiedLLMClient, initial_capabilities

GPT = "gpt-6.3-astra"
CLAUDE = "claude-opus-5-6"
GEMINI = "gemini-4-carbon"
SONNET = "claude-sonnet-5-6"
LOWER = {GPT: "gpt-6-luna", CLAUDE: "claude-haiku-5-5", GEMINI: "gemini-4-hydrogen"}
DOMESTIC = tuple(
    name for name in MOCK_PERSONAS if name not in ("sim-gpt-flagship", "sim-claude-flagship")
)
SHORT = {p.prompt: p.probe_id for p in get_probes_for_depth("standard")[0]}
METER = {build_tokenizer_prompt(k): k for k in TOKENIZER_PAYLOADS}
LONG = {p.prompt: p.probe_id for p in [*BEHAVIORAL_PROBES, *get_hard_probes_for_depth("standard")]}
CAP = 204


@dataclass(frozen=True)
class Case:
    kind: str
    claim: str
    upstream: str
    chat: bool = False


def plan():
    return [
        *(Case("same", m, m) for m in [*LOWER, SONNET, "gpt-6-luna"]),
        *(Case("tier", m, n) for m, n in LOWER.items()),
        Case("version", SONNET, "claude-sonnet-5-5"),
        *(Case("cross", m, source) for m in LOWER for source in DOMESTIC),
        *(Case("translated", m, source, True) for m in [GPT, GEMINI] for source in DOMESTIC),
    ]


class Script:
    """Fictional fixtures only. A version drift shifts every third short prompt."""

    def __init__(self, source, seed):
        persona = (
            source
            if source in DOMESTIC
            else ("sim-claude-flagship" if source.startswith("claude-") else "sim-gpt-flagship")
        )
        self.pattern = MOCK_PERSONAS[persona]
        self.source = source
        self.seed = seed
        self.visits = Counter()

    def draw(self, prompt):
        meta = self.pattern
        if prompt in SHORT:
            key = SHORT[prompt]
            dist = meta["single_token"][key]
            choices = list(dist)
            offset = int(self.source.startswith("gemini-"))
            if self.source in LOWER.values() or (
                self.source == "claude-sonnet-5-5" and list(SHORT).index(prompt) % 3 == 0
            ):
                offset += 1
            choices = choices[offset:] + choices[:offset]
            self.visits[key] += 1
            rng = random.Random(f"{self.seed}:{key}:{self.visits[key]}")
            return rng.choices(choices, weights=list(dist.values()))[0], 27
        if prompt in LONG:
            key = LONG[prompt]
            return (meta["styles"] | meta["hard_responses"])[key], max(40, len(prompt) // 3)
        n = meta["baseline_tokens"]
        if prompt in METER:
            n += meta["tokenizer_deltas"][METER[prompt]]
        return "OK", n


def parse_request(req):
    if req.url.host != "relay.invalid" or req.method != "POST":
        raise ValueError("Unexpected request")
    data = json.loads(req.content)
    if "contents" in data:
        prompt = data["contents"][0]["parts"][0]["text"]
    elif "messages" in data:
        prompt = data["messages"][0]["content"]
    else:
        prompt = data["input"]
    return req.url.path, data, prompt


def simulated(text, n, i):
    return {
        "id": f"test-{i}",
        "responseId": f"test-{i}",
        "status": "completed",
        "output_text": text,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": text}]}}],
        "usage": {
            "input_tokens": n,
            "prompt_tokens": n,
            "output_tokens": 1,
            "completion_tokens": 1,
        },
        "usageMetadata": {"promptTokenCount": n, "candidatesTokenCount": 1},
    }


@asynccontextmanager
async def bridge(case):
    with gateway(offline=True) as container:
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "-i",
            "--network",
            "container:" + container,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "VP_DISPOSABLE=yes",
            RUNNER,
            "python",
            "-Bu",
            "-c",
            FIXTURE.read_text(encoding="utf-8"),
            case.upstream,
            "--bridge",
            case.claim,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            if await asyncio.wait_for(proc.stdout.readline(), 30) != b"ready\n":
                raise RuntimeError("Isolated gateway did not become ready")

            async def forward(packet):
                proc.stdin.write(json.dumps(packet).encode() + b"\n")
                await proc.stdin.drain()
                raw = await asyncio.wait_for(proc.stdout.readline(), 20)
                data = json.loads(raw)
                if "reply" not in data:
                    raise ValueError(f"Gateway route mismatch or HTTP {data.get('error')}")
                return data["reply"], data["protocol"]

            yield forward
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 20)
            except TimeoutError:
                proc.kill()
                await proc.wait()


def intact(path, reply, text, n):
    """Check both paths of the relay. Missing metering is a failed transport trial."""
    try:
        if path.endswith("/responses"):
            answer = reply["output"][0]["content"][0]["text"]
            count = reply["usage"]["input_tokens"]
        elif path.endswith("/messages"):
            answer = reply["content"][0]["text"]
            count = reply["usage"]["input_tokens"]
        elif path.endswith(":generateContent"):
            answer = reply["candidates"][0]["content"]["parts"][0]["text"]
            count = reply["usageMetadata"]["promptTokenCount"]
        else:
            answer = reply["choices"][0]["message"]["content"]
            count = reply["usage"]["prompt_tokens"]
    except (KeyError, TypeError, IndexError):
        return False
    return answer == text and count == n


async def trial(case, *, forward=None, seed=701, capture=False):
    refs = list(decode_release(V3.read_bytes()).profiles)
    declared = next(p for p in refs if p.model_id == case.claim)
    ep = EndpointConfig(
        provider="openai_compat" if case.chat else declared.provider,
        model=case.claim,
        base_url="https://relay.invalid",
        api_key="fake-local-only",
        api_mode="chat_completions" if case.chat else "auto",
    )
    script = Script(case.upstream, seed)
    protocols = Counter()
    calls = 0
    checks = Counter()

    async def receive(req):
        nonlocal calls
        calls += 1
        if calls > CAP:
            raise RuntimeError("Extra request")
        path, body, prompt = parse_request(req)
        text, n = script.draw(prompt)
        if forward:
            reply, protocol = await forward([path, body, prompt, text, n])
            if not intact(path, reply, text, n):
                raise ValueError("Modified gateway response")
        if prompt in METER or prompt in LONG:
            checks[prompt] += 1
        if not forward:
            reply, protocol = simulated(text, n, calls), "memory"

        protocols[protocol] += 1
        return httpx.Response(200, json=reply)

    # Matched synthetic controls never enter the signed panel. The V3 stress
    # test uses only out-of-panel fixtures and cannot estimate specificity.
    synthetic = case.kind in {"same", "tier", "version"}
    if synthetic and not capture:
        refs = [await trial(Case("same", case.claim, case.claim), seed=501, capture=True)]

    async with UnifiedLLMClient(transport=httpx.MockTransport(receive)) as client:
        engine = VerityProbeEngine(client=client, concurrency=1)
        if case.chat:
            caps = initial_capabilities(ep)
            caps.supports_temperature = False
            caps.reasoning_effort = None
            caps.min_tokens_single = caps.min_tokens_tok = 256
            caps.min_tokens_beh = caps.min_tokens_hard = 1024
            caps.single_attempt = caps.pinned = caps.fixed_long_limits = True
            scope = client.use_capabilities(ep, caps)
        else:
            scope = client.use_reference(ep, declared, direct_check=True)
        with scope as selected:
            if capture:
                profile, _ = await engine.collect_fingerprint(selected)
                return profile
            result = await engine.verify_against_registry(
                selected, candidate_profiles=refs, direct_check=not case.chat and not synthetic
            )
    stats = result.probe_stats
    if (
        calls != CAP
        or sum(protocols.values()) != CAP
        or stats.get("total_calls") != 203
        or stats.get("usable_answers") != 180
        or stats.get("error_count") != 0
        or checks != dict.fromkeys([*LONG, *METER], 1)
        or len(script.visits) != 18
        or set(script.visits.values()) != {10}
    ):
        raise ValueError(
            f"Incomplete trial: {calls}/{sum(protocols.values())}/{stats.get('usable_answers')}"
        )
    return {
        **asdict(case),
        "seed": seed,
        "calls": calls,
        "via": dict(protocols),
        "reference": "synthetic" if synthetic else "V3",
        "verdict": result.verdict,
        "settings_review": result.reference_info.get("settings_review", {}).get("reason"),
        "screen": result.reference_info.get("single_pass", {}).get("action"),
    }


async def main():
    failures = 0
    for case in plan():
        try:
            async with bridge(case) as send:
                row = await trial(case, forward=send)
        except Exception as exc:
            failures += 1
            row = {**asdict(case), "failed": type(exc).__name__}
        print(json.dumps(row), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
