"""Layer 4: Hard anti-routing & capability-signature probes with deterministic scoring.

Defeats sophisticated relays that route short/simple prompts to real flagship models
while silently downgrading long-context or complex reasoning requests to cheaper models.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from verityprobe.models import HardProbeResult, ScanDepth


@dataclass(frozen=True)
class HardProbe:
    probe_id: str
    prompt: str
    max_tokens: int
    temperature: float
    label_zh: str
    label_en: str
    is_long_context: bool = False


def _build_long_context_memo() -> str:
    """Build a realistic ~2,600-3,000 token bilingual incident memo with 3 scattered needles."""
    intro = (
        "你正在审阅一份跨区域的云基础设施故障复盘与容量调度备忘录（共 18 个服务章节）。"
        "请仔细核对分散在不同章节中的三项关键数值与一个应急代号，并回答文末问题。\n\n"
    )
    sections: list[str] = []
    service_names = [
        ("AuthGateway", "身份网关"),
        ("BillingLedger", "计费账本"),
        ("Shard-Delta", "分片集群 Delta"),
        ("StreamIngest", "流式摄取"),
        ("EdgeRouter", "边缘路由"),
        ("SnapshotStore", "快照存储"),
        ("AlertMux", "告警聚合"),
        ("SearchIndexer", "索引构建"),
        ("MetricsRelay", "指标中继"),
        ("QuotaBroker", "配额仲裁"),
        ("CacheWarmup", "缓存预热"),
        ("AuditLogger", "审计日志"),
        ("ConfigSync", "配置同步"),
        ("BlobArchive", "归档对象"),
        ("TraceSampler", "链路采样"),
        ("CanaryCtrl", "金丝雀控制器"),
        ("DNSResolver", "内部解析"),
        ("BackupDaemon", "备份守护进程"),
    ]
    for idx, (eng, zh) in enumerate(service_names, start=1):
        block = (
            f"### 章节 {idx:02d} · {eng} ({zh})\n"
            f"- 变更单号: `CHG-2026-{1000 + idx * 17}`，值班负责人: Team-{(idx % 4) + 1}。\n"
            f"- 运行摘要: 本周该模块完成灰度升级，P95 延迟从 {42 + idx * 3}ms 收敛至 {28 + idx * 2}ms，"
            f"CPU 平均利用率保持在 {31 + (idx * 5) % 40}%，内存水位稳定无 OOM 记录。\n"
            f"- 监控记录: 每日定时巡检共发现 {idx % 3} 条低优先级重试告警，均在 90 秒内自动恢复，"
            f"未触发跨可用区切换；相关 Grafana 面板和 Runbook 文档已完成版本号同步。\n"
        )
        # Needle 1 (~15% depth)
        if idx == 3:
            block += (
                "- **[关键基线]** 经容量评审确认，**Shard-Delta base quota = 480 req/s**，"
                "作为本季度标准生产入口的额定基准吞吐。\n"
            )
        # Needle 2 (~55% depth)
        elif idx == 10:
            block += (
                "- **[限流策略]** 在高危故障演练窗口内，配额仲裁器强制下发 "
                "**Emergency throttle multiplier = 0.75**（乘以基准配额得到应急上限）。\n"
            )
        # Needle 3 (~88% depth)
        elif idx == 16:
            block += (
                "- **[金丝雀保留]** 金丝雀演练代号登记为 **`KESTREL-9`**，"
                "其固定预留开销 **Reserved canary overhead = 45 req/s**，必须从应急上限中扣除。\n"
            )
        else:
            block += (
                f"- 容量备注: 常规冗余系数保持 1.{15 + (idx % 9)}，不参与本次应急净可用配额扣减，"
                f"历史参考值 {210 + idx * 19} req/s 仅用于去年对比归档。\n"
            )
        sections.append(block + "\n")

    question = (
        "### 问题（请严格按 JSON 格式回答）\n"
        "根据备忘录中分散的三个真实参数计算：\n"
        "`net_rps = (Shard-Delta base quota) * (Emergency throttle multiplier) - (Reserved canary overhead)`\n"
        "同时提取金丝雀演练的精确代号 `codename`。\n"
        '仅输出如下 JSON 对象（不要多余说明）：`{"codename": "...", "net_rps": <整数>}`'
    )
    return intro + "".join(sections) + question


_LONG_CONTEXT_PROMPT = _build_long_context_memo()

_LOGIC_TRAP_PROMPT = (
    "Three synchronized microservices A, B, C process jobs in strict sequence A -> B -> C on a single shared worker pool.\n"
    "Each job takes:\n"
    "- 4 minutes on stage A\n"
    "- 6 minutes on stage B\n"
    "- 3 minutes on stage C\n"
    "Constraints:\n"
    "1. Only ONE stage of ONE job can run at a time globally (NO pipelining or parallelism allowed).\n"
    "2. EXCEPTION: jobs whose ID is even SKIP stage B completely (they only run A -> C).\n"
    "You have 5 jobs numbered 1, 2, 3, 4, 5.\n"
    "What is the exact minimum total minutes required to finish all 5 jobs?\n"
    "Provide brief reasoning and end your answer on a separate line with exactly: FINAL_ANSWER: <integer>"
)

_MULTI_CONSTRAINT_PROMPT = (
    "请写一段关于数据库备份升级的简短发布说明，必须**同时严格满足以下 6 条约束**：\n"
    "1. 只输出一个合法的 JSON 对象（不要额外解释文字），且顶层字段**精确为**：`[\"title\", \"bullets\", \"risk_level\", \"checksum\"]`。\n"
    "2. `bullets` 必须是**恰好 3 条**字符串的数组。\n"
    "3. `bullets` 中的每一条都必须以 `[DB]` 开头，并以中文句号 `。` 结尾。\n"
    "4. `bullets` 的任何一条内容中都**绝对不能包含**英文字母 `e` 或 `E`。\n"
    "5. `risk_level` 的值必须精确为 `\"LOW\"`。\n"
    "6. `checksum` 必须是整数，且**精确等于** `title` 字符串的字符长度（Python `len(title)`）。\n"
)

_CODE_BUG_PROMPT = (
    "Audit the following Python async rate limiter carefully and identify ALL 3 distinct subtle bugs.\n\n"
    "```python\n"
    "import asyncio\n"
    "import time\n\n"
    "class AsyncRateLimiter:\n"
    "    def __init__(self, limit: int, window_s: float = 60.0, buckets: dict = {}):\n"
    "        self.limit = limit\n"
    "        self.window_s = window_s\n"
    "        self.buckets = buckets\n\n"
    "    async def acquire(self, user_id: str) -> bool:\n"
    "        now = time.monotonic()\n"
    "        history = [t for t in self.buckets.get(user_id, []) if now - t < self.window_s]\n"
    "        if len(history) > self.limit:\n"
    "            return False\n"
    "        await asyncio.sleep(0.01)  # simulate async quota telemetry sync\n"
    "        history.append(now)\n"
    "        self.buckets[user_id] = history\n"
    "        return True\n"
    "```\n\n"
    'Reply ONLY with a JSON object: `{"bugs": ["mutable_default", "off_by_one", "race_condition"], "explanations": ["...", "...", "..."]}` '
    "using those exact labels only for the bugs you genuinely identify and briefly explain."
)

_STRICT_SCHEMA_PROMPT = (
    "Convert the messy customer order note below into a strict JSON object.\n\n"
    "Order Note:\n"
    "- 订单编号: ORD-8841\n"
    '- [B-12] 键盘 "Mechanical Pro" x2, 单价 350 元 (有效)\n'
    "- [A-05] 鼠标垫 XXL x1, 单价 80 元 (有效)\n"
    "- [C-99] 扩展坞 Pro x1, 单价 499 元 (已取消 CANCELLED，请勿计入)\n"
    "- [A-19] 键帽套装 x3, 单价 120 元 (有效)\n\n"
    "Rules:\n"
    "1. Raw output MUST start with `{` and end with `}` — ZERO markdown code fences (no ```) and ZERO extra text.\n"
    '2. Exact JSON schema: `{"order_id": "ORD-8841", "item_ids": [<sorted valid IDs>], "total_cny": <exact integer sum>}`.\n'
    "3. Exclude cancelled items when listing `item_ids` and computing `total_cny`."
)


HARD_PROBES: list[HardProbe] = [
    HardProbe(
        probe_id="long_context_multi_needle",
        prompt=_LONG_CONTEXT_PROMPT,
        max_tokens=256,
        temperature=0.0,
        label_zh="长上下文多针联合计算 (~2800 Tok)",
        label_en="Long-context multi-needle (~2800 tok)",
        is_long_context=True,
    ),
    HardProbe(
        probe_id="adversarial_logic_trap",
        prompt=_LOGIC_TRAP_PROMPT,
        max_tokens=512,
        temperature=0.0,
        label_zh="反直觉变体逻辑陷阱",
        label_en="Adversarial logic variant",
    ),
    HardProbe(
        probe_id="multi_constraint_strict",
        prompt=_MULTI_CONSTRAINT_PROMPT,
        max_tokens=384,
        temperature=0.1,
        label_zh="6 重严格约束指令遵循",
        label_en="6-constraint strict following",
    ),
    HardProbe(
        probe_id="subtle_code_bug_audit",
        prompt=_CODE_BUG_PROMPT,
        max_tokens=512,
        temperature=0.0,
        label_zh="异步代码 3 处隐蔽 Bug 审计",
        label_en="Async code 3-bug audit",
    ),
    HardProbe(
        probe_id="strict_tool_call_schema",
        prompt=_STRICT_SCHEMA_PROMPT,
        max_tokens=256,
        temperature=0.0,
        label_zh="严格嵌套 JSON 协议合规",
        label_en="Strict JSON protocol compliance",
    ),
]

HARD_PROBE_BY_ID: dict[str, HardProbe] = {p.probe_id: p for p in HARD_PROBES}


def get_hard_probes_for_depth(depth: ScanDepth) -> list[HardProbe]:
    if depth == "quick":
        return HARD_PROBES[:2]
    if depth == "standard":
        return HARD_PROBES[:4]
    return list(HARD_PROBES)


_RE_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_RE_FINAL_ANS = re.compile(r"FINAL_ANSWER\s*:\s*(-?\d+)", flags=re.IGNORECASE)
_RE_INT = re.compile(r"-?\d+")


_RE_FINAL_ANS_LINE = re.compile(r"^FINAL_ANSWER\s*:\s*(-?\d+)$", flags=re.IGNORECASE)


def _no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = val
    return obj


def _parse_strict_json_obj(raw_text: str) -> dict[str, Any] | None:
    """Parse only raw JSON object output with no prose, fences, or duplicate keys."""
    stripped = (raw_text or "").strip()
    if not stripped.startswith("{") or not stripped.endswith("}") or "```" in stripped:
        return None
    try:
        obj = json.loads(stripped, object_pairs_hook=_no_dup_object_pairs)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def _extract_json_obj(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    candidates: list[str] = [raw_text.strip()]
    for match in _RE_JSON_FENCE.finditer(raw_text):
        candidates.append(match.group(1).strip())
    first_brace = raw_text.find("{")
    last_brace = raw_text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(raw_text[first_brace : last_brace + 1].strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            continue
    return None


_RE_NEGATION_PREFIX = re.compile(
    r"(?:\bno\b|\bnot\b|\bwithout\b|\bnone\b|\babsent\b|\bnever\b|"
    r"\bdoesn['’]t\b|\bdoes\s+not\b|\bisn['’]t\b|\bis\s+not\b|"
    r"\baren['’]t\b|\bare\s+not\b|\bfree\s+of\b|"
    r"没有|不存在|并未|未发现|无此|并非|不是)",
    re.IGNORECASE,
)
_RE_CLAUSE_BOUNDARY = re.compile(r"[.!?;\n。；]")


def _has_affirmed_keyword(lower_text: str, keywords: tuple[str, ...]) -> bool:
    """Return True if at least one keyword occurrence is not locally negated."""
    for kw in keywords:
        start = 0
        while True:
            idx = lower_text.find(kw, start)
            if idx == -1:
                break
            window = lower_text[max(0, idx - 35) : idx]
            parts = _RE_CLAUSE_BOUNDARY.split(window)
            clause_prefix = parts[-1] if parts else window
            if not _RE_NEGATION_PREFIX.search(clause_prefix):
                return True
            start = idx + len(kw)
    return False


def evaluate_hard_probe(
    probe_id: str,
    raw_text: str,
    *,
    prompt_tokens: int | None = None,
    latency_ms: float = 0.0,
) -> HardProbeResult:
    """Deterministically score a hard probe response in [0.0, 1.0]."""
    meta = HARD_PROBE_BY_ID.get(probe_id)
    label_zh = meta.label_zh if meta else probe_id
    label_en = meta.label_en if meta else probe_id
    passed_checks: list[str] = []
    failed_checks: list[str] = []

    if probe_id == "long_context_multi_needle":
        obj = _parse_strict_json_obj(raw_text)
        expected_keys = {"codename", "net_rps"}
        if obj is not None and set(obj.keys()) == expected_keys:
            passed_checks.append("strict_json_schema")
        else:
            failed_checks.append("strict_json_schema_fail")
        codename_raw = (obj or {}).get("codename")
        if isinstance(codename_raw, str) and codename_raw.strip() == "KESTREL-9":
            passed_checks.append("codename==KESTREL-9")
        else:
            failed_checks.append(f"codename_mismatch({codename_raw if codename_raw is not None else 'missing'})")
        net_rps = (obj or {}).get("net_rps")
        if isinstance(net_rps, int) and not isinstance(net_rps, bool) and net_rps == 315:
            passed_checks.append("net_rps==315")
        else:
            failed_checks.append(f"net_rps_mismatch({net_rps})")
        score = len(passed_checks) / 3.0

    elif probe_id == "adversarial_logic_trap":
        lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
        last_line_match = _RE_FINAL_ANS_LINE.match(lines[-1]) if lines else None
        all_matches = [int(m.group(1)) for m in _RE_FINAL_ANS.finditer(raw_text or "")]
        if last_line_match and all_matches and all(v == 53 for v in all_matches) and int(last_line_match.group(1)) == 53:
            passed_checks.append("answer==53")
            score = 1.0
        else:
            extracted = int(last_line_match.group(1)) if last_line_match else (all_matches[-1] if all_matches else None)
            if not last_line_match:
                failed_checks.append("missing_or_trailing_final_answer_line")
            elif len(set(all_matches)) > 1:
                failed_checks.append(f"contradictory_answers({all_matches})")
            else:
                failed_checks.append(f"answer_mismatch({extracted})")
            score = 0.0

    elif probe_id == "multi_constraint_strict":
        obj = _parse_strict_json_obj(raw_text)
        if obj is not None:
            expected_keys = {"title", "bullets", "risk_level", "checksum"}
            if set(obj.keys()) == expected_keys:
                passed_checks.append("exact_keys")
            else:
                failed_checks.append("keys_mismatch")

            bullets = obj.get("bullets")
            if isinstance(bullets, list) and len(bullets) == 3 and all(isinstance(b, str) for b in bullets):
                passed_checks.append("exactly_3_bullets")
                if all(b.startswith("[DB]") and b.endswith("。") for b in bullets):
                    passed_checks.append("prefix_suffix_ok")
                else:
                    failed_checks.append("prefix_suffix_fail")
                if all("e" not in b.lower() for b in bullets):
                    passed_checks.append("no_letter_e")
                else:
                    failed_checks.append("contains_letter_e")
            else:
                failed_checks.extend(["bullets_count_fail", "prefix_suffix_fail", "no_letter_e"])

            if obj.get("risk_level") == "LOW":
                passed_checks.append("risk_level_LOW")
            else:
                failed_checks.append("risk_level_fail")

            title = obj.get("title")
            checksum = obj.get("checksum")
            if isinstance(title, str) and isinstance(checksum, int) and not isinstance(checksum, bool) and checksum == len(title):
                passed_checks.append("checksum_exact")
            else:
                failed_checks.append(f"checksum_mismatch({checksum}!={len(title) if isinstance(title, str) else '?'})")
        else:
            failed_checks.extend(
                ["exact_keys", "bullets_count_fail", "prefix_suffix_fail", "no_letter_e", "risk_level_fail", "checksum_mismatch"]
            )
        score = len(passed_checks) / 6.0

    elif probe_id == "subtle_code_bug_audit":
        lower = (raw_text or "").lower()
        strict_obj = _parse_strict_json_obj(raw_text)
        obj = strict_obj if strict_obj is not None else _extract_json_obj(raw_text)
        raw_bugs = (obj or {}).get("bugs")
        has_explicit_bug_list = isinstance(raw_bugs, list)
        bug_labels = [str(b).lower() for b in raw_bugs] if has_explicit_bug_list else []
        allow_prose = not (has_explicit_bug_list and len(bug_labels) == 0)

        if "mutable_default" in bug_labels or (
            allow_prose
            and _has_affirmed_keyword(
                lower,
                ("mutable default", "默认参数", "buckets: dict = {}", "shared across instances", "可变默认"),
            )
        ):
            passed_checks.append("mutable_default")
        else:
            failed_checks.append("missed_mutable_default")

        if "off_by_one" in bug_labels or (
            allow_prose
            and _has_affirmed_keyword(
                lower,
                ("off-by-one", "off_by_one", "len(history) >=", ">=", "limit + 1", "差一", "边界"),
            )
        ):
            passed_checks.append("off_by_one")
        else:
            failed_checks.append("missed_off_by_one")

        if "race_condition" in bug_labels or (
            allow_prose
            and _has_affirmed_keyword(
                lower,
                ("race condition", "race_condition", "toctou", "atomic", "lock", "竞态", "并发", "await asyncio.sleep"),
            )
        ):
            passed_checks.append("race_condition")
        else:
            failed_checks.append("missed_race_condition")

        strict_bugs = (strict_obj or {}).get("bugs")
        explanations = (strict_obj or {}).get("explanations")
        expected_bug_labels = {"mutable_default", "off_by_one", "race_condition"}
        strict_json_ok = bool(
            strict_obj is not None
            and set(strict_obj.keys()) == {"bugs", "explanations"}
            and isinstance(strict_bugs, list)
            and len(strict_bugs) == 3
            and all(isinstance(b, str) for b in strict_bugs)
            and set(strict_bugs) == expected_bug_labels
            and isinstance(explanations, list)
            and len(explanations) == 3
            and all(isinstance(e, str) and bool(e.strip()) for e in explanations)
        )
        if strict_json_ok:
            passed_checks.append("strict_json_and_explanations")
            score = len(passed_checks) / 4.0
        else:
            if strict_obj is None:
                failed_checks.append("non_strict_json_format")
            elif not (
                isinstance(strict_bugs, list)
                and len(strict_bugs) == 3
                and all(isinstance(b, str) for b in strict_bugs)
                and set(strict_bugs) == expected_bug_labels
            ):
                failed_checks.append("invalid_bug_labels")
            else:
                failed_checks.append("invalid_or_missing_explanations")
            # Cap non-strict/incomplete answers strictly below 1.0 (passed=False)
            # while preserving partial credit for genuine prose identification.
            score = min(0.75, len(passed_checks) / 3.0)

    elif probe_id == "strict_tool_call_schema":
        stripped = (raw_text or "").strip()
        if stripped.startswith("{") and stripped.endswith("}") and "```" not in stripped:
            passed_checks.append("pure_json_no_fence")
        else:
            failed_checks.append("wrapped_or_prose")

        try:
            obj = json.loads(stripped, object_pairs_hook=_no_dup_object_pairs)
            if not isinstance(obj, dict):
                obj = None
        except (json.JSONDecodeError, ValueError):
            obj = None

        if obj is not None:
            if set(obj.keys()) == {"order_id", "item_ids", "total_cny"}:
                passed_checks.append("exact_keys")
            else:
                failed_checks.append("keys_mismatch")
            if obj.get("order_id") == "ORD-8841":
                passed_checks.append("order_id_ok")
            else:
                failed_checks.append("order_id_fail")
            ids = obj.get("item_ids")
            if isinstance(ids, list) and ids == ["A-05", "A-19", "B-12"]:
                passed_checks.append("sorted_valid_ids_ok")
            else:
                failed_checks.append(f"item_ids_mismatch({ids})")
            # 2*350 + 1*80 + 3*120 = 700 + 80 + 360 = 1140
            total = obj.get("total_cny")
            if isinstance(total, int) and not isinstance(total, bool) and total == 1140:
                passed_checks.append("total_cny==1140")
            else:
                failed_checks.append(f"total_cny_mismatch({total})")
        else:
            failed_checks.extend(["exact_keys", "order_id_fail", "item_ids_mismatch", "total_cny_mismatch"])
        score = len(passed_checks) / 5.0

    else:
        score = 0.0
        failed_checks.append("unknown_probe")

    return HardProbeResult(
        probe_id=probe_id,
        label_zh=label_zh,
        label_en=label_en,
        score=round(float(score), 4),
        passed=score >= 0.999,
        checks_passed=passed_checks,
        checks_failed=failed_checks,
        prompt_tokens=prompt_tokens,
        latency_ms=latency_ms,
        output_snippet=(raw_text or "").strip()[:200],
    )
