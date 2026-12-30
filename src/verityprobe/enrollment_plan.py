"""Read-only enrollment planning. No client, credentials or provider lookups."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from verityprobe.config import PROVIDER_PRESETS, find_secret_value
from verityprobe.models import EndpointConfig, FingerprintProfile, OpenAIAPIMode, ScanDepth
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.probes.tokenizer import BASELINE_PROMPT, TOKENIZER_PAYLOADS, build_tokenizer_prompt
from verityprobe.providers import PREFLIGHT_PROMPT, initial_capabilities, output_limit
from verityprobe.registry import EnrollmentConflict, FingerprintRegistry, enrollment_id

Amount = Annotated[Decimal, Field(ge=0, le=1_000_000_000, max_digits=18, decimal_places=8)]
MILLION = Decimal(1_000_000)


class PlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provider: str
    api_mode: OpenAIAPIMode = "auto"
    model: str = Field(min_length=1, max_length=200)
    depth: ScanDepth = "standard"
    input_per_million: Amount | None = None
    output_per_million: Amount | None = None

    @field_validator("provider")
    @classmethod
    def check_provider(cls, value: str) -> str:
        if value not in PROVIDER_PRESETS:
            raise ValueError("Unknown provider")
        return value

    @field_validator("model")
    @classmethod
    def check_id(cls, value: str) -> str:
        if (
            not re.fullmatch(r"[\w./:@+-]+", value)
            or not any(c.isalnum() for c in value)
            or "://" in value
            or find_secret_value(value)
            or value.lower().startswith(("sk-", "xai-", "bearer:"))
        ):
            raise ValueError("Expected a model ID without credentials")
        return value

    @model_validator(mode="after")
    def check_rates(self) -> PlanItem:
        if self.api_mode != "auto" and self.provider != "openai":
            raise ValueError("Explicit API mode requires the OpenAI preset")
        if (self.input_per_million is None) != (self.output_per_million is None):
            raise ValueError("Provide both rates or neither")
        return self


class EnrollmentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[PlanItem] = Field(min_length=1, max_length=100)
    request_budget: int | None = Field(default=None, ge=0, le=1_000_000_000, strict=True)
    currency: Literal["CNY", "USD"] = "CNY"
    budget: Amount | None = None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def parse_plan(data: bytes) -> EnrollmentPlan:
    """Avoid reflecting rejected payloads (including accidental keys) in CLI or HTTP errors."""
    try:
        payload = json.loads(
            data.decode("utf-8-sig"), parse_float=Decimal, object_pairs_hook=_unique
        )
        return EnrollmentPlan.model_validate(payload)
    except (ValueError, RecursionError, ArithmeticError):
        raise ValueError("Invalid enrollment plan") from None


def enrollment_target(item: PlanItem) -> FingerprintProfile:
    preset = PROVIDER_PRESETS[item.provider]
    family = preset["family"]
    return FingerprintProfile(
        profile_id=enrollment_id(family, item.model, item.depth),
        provider=preset["provider"],
        family=family,
        model_id=item.model,
        display_name=item.model,
        depth=item.depth,
    )


def scenario_price(item: PlanItem, input_bytes: int, output_limit: int) -> Decimal | None:
    if item.input_per_million is None or item.output_per_million is None:
        return None
    return (input_bytes * item.input_per_million + output_limit * item.output_per_million) / MILLION


def _usage(entry: PlanItem) -> dict:
    preset = PROVIDER_PRESETS[entry.provider]
    caps = initial_capabilities(
        EndpointConfig(base_url=preset["base_url"], provider=preset["provider"], model=entry.model, api_mode=entry.api_mode)
    )
    short, repeats = get_probes_for_depth(entry.depth)
    hard = get_hard_probes_for_depth(entry.depth)
    tokens = [BASELINE_PROMPT, *(build_tokenizer_prompt(k) for k in TOKENIZER_PAYLOADS)]
    groups = {
        "single_token": [(p.prompt, 16, repeats) for p in short],
        "tokenizer": [(prompt, 16, 1) for prompt in tokens],
        "behavioral": [(p.prompt, p.max_tokens, 1) for p in BEHAVIORAL_PROBES],
        "hard": [(p.prompt, p.max_tokens, 1) for p in hard],
    }
    # One cheap completion and a catalog lookup precede each successful enrollment.
    input_bytes = len(PREFLIGHT_PROMPT.encode())
    output_tokens = output_limit(caps, "single_token", 16)
    breakdown = {}
    for kind, tasks in groups.items():
        breakdown[kind] = sum(n for _, _, n in tasks)
        input_bytes += sum(len(prompt.encode()) * n for prompt, _, n in tasks)
        output_tokens += sum(output_limit(caps, kind, limit) * n for _, limit, n in tasks)
    probes = sum(breakdown.values())
    return dict(
        probes=probes,
        preflight=1,
        catalog=1,
        requests=probes + 2,
        breakdown=breakdown,
        input_bytes=input_bytes,
        output_limit=output_tokens,
    )


def _money(value: Decimal | None) -> str | None:
    return format(value.normalize(), "f") if value is not None else None


def plan_enrollment(plan: EnrollmentPlan, registry: FingerprintRegistry) -> dict:
    """Price the whole list and the affordable prefix, keeping unknown prices unknown."""
    rows = []
    total = Decimal(0)
    unknown = requests = probes = prefix = 0
    seen = {}
    for i, item in enumerate(plan.models):
        profile = enrollment_target(item)
        family = profile.family
        # Case-fold for plans that will be moved to a case-insensitive volume.
        slot = registry.destination(profile).name.casefold()
        if slot in seen:
            raise ValueError(f"Conflicting rows {seen[slot] + 1}, {i + 1}")
        seen[slot] = i
        try:
            refresh = registry.check_destination(profile)
        except EnrollmentConflict:
            raise ValueError(f"Unavailable destination at row {i + 1}") from None
        usage = _usage(item)
        requests += usage["requests"]
        probes += usage["probes"]
        cost = scenario_price(item, usage["input_bytes"], usage["output_limit"])
        if cost is not None:
            total += cost
        else:
            unknown += 1
        if (plan.request_budget is None or requests <= plan.request_budget) and (
            plan.budget is None or (not unknown and total <= plan.budget)
        ):
            prefix += 1
        rows.append(
            {
                "model": item.model,
                "provider": item.provider,
                "family": family,
                "depth": item.depth,
                "api_mode": item.api_mode,
                "refresh": refresh,
                **usage,
                "scenario_cost": _money(cost),
            }
        )
    status = "not_set"
    if plan.budget is not None or plan.request_budget is not None:
        if (plan.request_budget is not None and requests > plan.request_budget) or (
            plan.budget is not None and total > plan.budget
        ):
            status = "over"
        elif plan.budget is not None and unknown:
            status = "unknown"
        else:
            status = "within"
    return {
        "preview_only": True,
        "currency": plan.currency,
        "rows": rows,
        "probes": probes,
        "requests": requests,
        "unpriced": unknown,
        "scenario_cost": _money(total) if not unknown else None,
        "budget_status": status,
        "covered_prefix": prefix,
        "families": len({row["family"] for row in rows}),
        "assumptions": "utf8_bytes_as_input_tokens_and_full_initial_output_limits_no_retries",
    }
