"""Small, secret-free LLM Hub calibration pilot for GitHub Actions."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from verityprobe.models import EndpointConfig
from verityprobe.probes.single_token import get_probes_for_depth, normalize_single_token_answer
from verityprobe.providers import UnifiedLLMClient

TARGETS = (
    ("gpt-6.2-sol", "openai_compat", "responses"),
    ("claude-sonnet-5-6", "anthropic", "auto"),
    ("gemini-4-neon", "gemini", "auto"),
)


async def pilot_one(client: UnifiedLLMClient, model: str, provider: str, api_mode: str) -> dict:
    endpoint = EndpointConfig(
        base_url="https://api.llmhub.com.cn",
        api_key=os.environ["LLMHUB_API_KEY"],
        model=model,
        provider=provider,
        api_mode=api_mode,
        timeout_s=60,
    )
    started = time.perf_counter()
    preflight = await client.preflight(endpoint)
    if not preflight.get("ok"):
        return {
            "model": model,
            "provider": provider,
            "status": "preflight_failed",
            "requests": 1,
            "elapsed_s": round(time.perf_counter() - started, 2),
        }

    probes, _ = get_probes_for_depth("quick")
    valid = 0
    for probe in probes[:3]:
        response = await client.complete(
            endpoint,
            probe.prompt,
            max_tokens=16,
            temperature=1.0,
            probe_id=probe.probe_id,
            probe_kind="single_token",
        )
        if (
            not response.raw_error
            and not response.truncated
            and normalize_single_token_answer(probe.probe_id, response.text)
        ):
            valid += 1
    return {
        "model": model,
        "provider": provider,
        "status": "pilot_pass" if valid == 3 else "quality_failed",
        "requests": 4,
        "valid_short_answers": valid,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }


async def main() -> None:
    requested = os.environ.get("PILOT_MODEL")
    targets = tuple(target for target in TARGETS if not requested or target[0] == requested)
    if not targets:
        raise SystemExit("unknown PILOT_MODEL")
    if not os.environ.get("LLMHUB_API_KEY"):
        rows = [{"status": "missing_secret", "secret_name": "LLMHUB_API_KEY"}]
    else:
        async with UnifiedLLMClient() as client:
            rows = []
            for target in targets:
                try:
                    rows.append(await pilot_one(client, *target))
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        {
                            "model": target[0],
                            "provider": target[1],
                            "status": "runner_error",
                            "error_type": type(exc).__name__,
                        }
                    )
    report = {
        "source": "llmhub",
        "stage": "pilot",
        "network_calls_max": len(targets) * 4,
        "rows": rows,
        "next_stage_allowed": bool(rows) and all(row["status"] == "pilot_pass" for row in rows),
    }
    Path("calibration-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    output = os.environ.get("GITHUB_OUTPUT")
    if output and rows:
        with open(output, "a", encoding="utf-8") as stream:
            print(f"status={rows[0].get('status', 'unknown')}", file=stream)


if __name__ == "__main__":
    asyncio.run(main())

