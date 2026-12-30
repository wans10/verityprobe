// VerityProbe 0.5.0 UI. Only rendering and form logic are shared with the installed app.
// All examples are simulated by this static page. No backend, credentials or persistence.
"use strict";
(() => {
const state = {
  lang: "zh",
  presets: [],
  server: false,
  profiles: [],
  reasoningAvailable: false,
  nativeUsage: {},
  probeQuality: null,
  history: [],
  historyFilter: "all",
  hideDemoHistory: false,
  lastJobId: null,
};

const STAGE_ORDER = ["preflight", "tokenizer", "stylometry", "hard_probes", "single_token", "reasoning"];
const GAUGE_ARC_LEN = 374;

const I18N = {
  zh: {
    subtitle: "黑盒 LLM API 核验 · 家族识别 · 模型 ID 比对",
    privacy_pill: "🔒 本地运行 · 官方密钥仅用于直连",
    tab_verify: "模型核验",
    tab_enroll: "指纹采集",
    tab_registry: "指纹库",
    tab_history: "检测历史",
    hist_title: "检测历史",
    hist_desc: "报告保存在本机，可回看与导出。分享前请检查地址与诊断信息。",
    demo_title: "✨ 还没有填 Key？一键试跑模拟演示",
    demo_desc: "四组模拟数据，仅演示流程，不计入参考库。",
    demo_gpt_ds: "DeepSeek 冒充 GPT",
    demo_claude_kimi: "Kimi 冒充 Claude",
    demo_partial: "模拟 25% 混合路由",
    demo_genuine: "模拟同一模型",
    verify_form_title: "检测中转站接口",
    verify_form_hint: "中转站可使用别名。请核对官方对照 ID，尽量固定版本和采样设置。",
    lbl_base_url: "中转站 API 地址 (Base URL)",
    lbl_protocol: "接口协议",
    openai_auto: "OpenAI 兼容（自动）", openai_api: "OpenAI 接口", auto_api: "自动（优先 Responses）",
    lbl_claimed_model: "中转站模型名",
    mode_ab_title: "官方实时对照",
    mode_ab_desc: "同时调用待测与官方接口",
    mode_reg_title: "本地指纹库",
    mode_reg_desc: "使用已采集的同型号指纹",
    lbl_off_provider: "官方厂商",
    lbl_off_model: "对照模型 ID（可选）",
    lbl_off_key: "官方 API Key（若已保存可留空）",
    lbl_depth: "检测深度",
    contrast_label: "预选替代指纹（实验性）",
    contrast_off: "关闭",
    contrast_hint: "仅在事先怀疑某个型号时，选择独立采集的其他家族指纹。选错可能漏报。报警不能确认替代型号。",
    contrast_empty: "关闭 · 还没有相应深度的指纹",
    split_label: "首轮短答分时采样",
    split_off: "关闭 · 连续采样",
    split_30: "分两批 · 间隔 30 秒",
    split_60: "分两批 · 间隔 1 分钟",
    split_300: "分两批 · 间隔 5 分钟",
    split_900: "分两批 · 间隔 15 分钟",
    split_hint: "适合排查不同时段的变化。两端一起等待，不增加首轮探针。关闭页面不会取消任务。",
    focus_hint: "实验性集中采样（每端 12 题各 15 次，探针总数不变，无需历史指纹，可能漏掉其他题型的差异）",
    burst_hint: "实验性短时集中检查（寻找集中出现的少见回答，不增加请求，缓存可能导致误报）",
    pool_hint: "实验性历史合并检查（仅用独立采集、版本一致的可信指纹，旧数据可能增加误报）",
    enrollment_hint: "实验性历史指纹加权（使用已录入的同型号指纹，不增加请求，可能增加误报）",
    adaptive_hint: "边界结果自动复测（每端最多追加 100 次短答探针，可能产生费用）",
    btn_start_verify: "开始鉴定",
    why_title: "为什么问“你是谁”没用？",
    why_p1: "系统提示词可以改写自我介绍，中转站也能修改响应字段。比较独立基准可以发现异常，但无法证明每次请求的底层身份。",
    m1_title: "短答分布与置换检验",
    m1_desc: "重复询问数字、颜色和成语等，再对比两端回答分布。共同题数和样本不足时保留未知。",
    m2_title: "差分 Tokenizer 词表探针",
    m2_desc: "用两次输入计数的差值抵消固定开销。动态模板、共享词表或重写用量都可能影响判断。",
    m3_title: "风格与协议线索",
    m3_desc: "响应模型名、ID 前缀和账号可见列表只提供线索，不能单独判假。",
    m4_title: "长上下文与任务得分",
    m4_desc: "比较长文本计数、逻辑题和结构化输出得分。异常时更换时段或长度复测。",
    m5_title: "低频回答与计数波动",
    m5_desc: "检查低频回答与同题计数波动。该层复用短答样本，不能据此估算换模比例。",
    batch_title: "批量采集与续采",
    batch_hint: "先核对计划，确认后才会使用本机已配置的官方密钥。请下载并保留计划文件，重启后载入同一份计划即可查看进度。",
    batch_file: "载入已下载的计划 JSON", batch_review: "核对试算计划与进度",
    batch_start: "开始或继续采集（会产生费用）", batch_pause: "当前型号完成后暂停",
    batch_limit: "所有重试都计入请求上限。金额按试算规则控制，实际账单可能更高。暂停会等待当前型号完成，关闭网页不会暂停。修改型号、接口模式、顺序、币种或单价将创建新批次。",
    plan_title: "批量采集试算",
    plan_hint: "只在本机计算，不用密钥，不会启动采集。按优先顺序添加型号。单价可留空，统一使用同一币种。",
    plan_add: "＋ 添加型号", plan_requests: "请求预算（可选）", plan_budget: "金额预算（可选）",
    plan_currency: "币种（不换算汇率）", plan_preview: "只试算，不采集", plan_download: "下载计划 JSON",
    plan_note: "请求数包含每个型号各一次预检和列表查询。费用按输入每个 UTF-8 字节一个 Token、输出用满初始额度试算，不含封装、协商、额外推理和重试。实际费用可能更高，试算不会限制真实扣费。",
    enroll_title: "官方密钥管理",
    enroll_desc: "主动保存的密钥存于本机 ~/.verityprobe/keys.json（权限 0600，明文）。采集时仅向对应厂商发送。",
    enroll_action_title: "一键采集官方基准指纹",
    lbl_provider: "官方厂商",
    lbl_model_id: "官方模型 ID",
    profile_quality_hint: "短答质量按该档位的计划次数计算。满 30 天提醒复核，不自动重采。历史版本只保存在本机，不参与识别。",
    reg_title: "本地与官方指纹库",
    reg_desc: "导出的指纹用于复核和共享。提交前请检查模型 ID、采集来源和输出片段。",
    reasoning_option: "模型用量复核（实验，可能额外收费）",
    pair_option: "仅比较该协议下两款型号的短答（实验）",
    recheck_hint: "实验性逐题复核（不增加请求。真实版本未入库时，可能更容易误认相近版本）",
    identify_title: "候选家族与模型 ID",
    identify_desc: "比较 Qwen、Kimi、GLM、Doubao、DeepSeek 等已录入的家族。需要至少两个家族，同家族有多个版本才能进一步区分 ID。",
  },
  en: {
    subtitle: "LLM API verification · Family and model comparison",
    privacy_pill: "🔒 Local processing · Direct provider authentication",
    tab_verify: "Verify",
    tab_enroll: "Enrollment",
    tab_registry: "Registry",
    tab_history: "History",
    hist_title: "History",
    hist_desc: "Reports stay in local history. Review URLs and diagnostics before sharing.",
    demo_title: "✨ No API key handy? Run an instant demo",
    demo_desc: "Four synthetic scenarios. Demo profiles stay outside the registry.",
    demo_gpt_ds: "DeepSeek posing as GPT",
    demo_claude_kimi: "Kimi posing as Claude",
    demo_partial: "Simulated 25% mixed routing",
    demo_genuine: "Simulated same model",
    verify_form_title: "Audit a Relay Endpoint",
    verify_form_hint: "Check the reference ID and match versions and sampling settings when possible.",
    lbl_base_url: "Relay API Base URL",
    lbl_protocol: "Protocol",
    openai_auto: "OpenAI compatible (auto)", openai_api: "OpenAI API", auto_api: "Auto (Responses first)",
    lbl_claimed_model: "Relay model name",
    mode_ab_title: "Live comparison",
    mode_ab_desc: "Test against the official API.",
    mode_reg_title: "Local registry",
    mode_reg_desc: "Compare to an enrolled ID.",
    lbl_off_provider: "Official Provider",
    lbl_off_model: "Reference ID (optional)",
    lbl_off_key: "Official API Key (Optional if saved)",
    lbl_depth: "Scan Depth",
    contrast_label: "Preselect an alternative fingerprint (experimental)",
    contrast_off: "Off",
    contrast_hint: "Only if you already suspect a particular model, select an independent enrollment from another family. A wrong choice can miss drift. Alerts cannot identify a substitute.",
    contrast_empty: "Off · No enrollment at this depth",
    split_label: "Space out the initial short answers",
    split_off: "Off · Continuous sampling",
    split_30: "Two batches · 30 seconds apart",
    split_60: "Two batches · 1 minute apart",
    split_300: "Two batches · 5 minutes apart",
    split_900: "Two batches · 15 minutes apart",
    split_hint: "Check for changes over time. Both endpoints pause together with no extra initial probes. Closing this page does not cancel the job.",
    focus_hint: "Experimental focused sampling (12 prompts × 15 per side, same probe count, no enrollment needed, may miss other differences)",
    burst_hint: "Experimental check for clusters of rare answers (no extra requests, caching can cause false alarms)",
    pool_hint: "Experimental pooling with a trusted, independent enrollment of the same revision. Stale data can cause false alarms.",
    enrollment_hint: "Experimental weighting from a matching enrollment (no extra requests, may increase false alarms)",
    adaptive_hint: "Retest borderline results (up to 100 extra probes per endpoint, charges may apply)",
    btn_start_verify: "Start Verification",
    why_title: "Why asking 'Who are you?' fails",
    why_p1: "Prompts and relays can rewrite an identity claim. Independent comparisons can detect drift but cannot prove identity.",
    m1_title: "Short-answer permutation test",
    m1_desc: "Compare repeated answers across prompts. Sparse samples stay inconclusive.",
    m2_title: "Differential Tokenizer Probing",
    m2_desc: "Subtract a baseline to remove constant overhead. Dynamic templates, shared vocabularies and rewritten usage can obscure differences.",
    m3_title: "Style and protocol clues",
    m3_desc: "Echoes, ID prefixes and account model lists are only diagnostic clues.",
    m4_title: "Long context and task scores",
    m4_desc: "Check long-context counts, logic and structured outputs. Retest anomalies at other lengths and times.",
    m5_title: "Rare answers and token count changes",
    m5_desc: "Inspect rare answers and varying counts for identical prompts. These reuse the short answers and cannot estimate a routing fraction.",
    batch_title: "Batch enrollment and resume",
    batch_hint: "Review the plan before using locally configured provider keys. Download the plan and reload the same file after restarting to check progress.",
    batch_file: "Load a downloaded JSON plan", batch_review: "Review plan and progress",
    batch_start: "Start or resume (charges apply)", batch_pause: "Pause after this model",
    batch_limit: "All retries count against the request limit. Actual charges may exceed the scenario budget. Closing this tab does not pause a batch. Changing models, API modes, order, currency or rates creates a new batch.",
    plan_title: "Plan a batch of enrollments",
    plan_hint: "Preview locally without keys or model calls. Add models in priority order. Rates are optional. Use one currency for all entries.",
    plan_add: "+ Add model", plan_requests: "Request budget (optional)", plan_budget: "Spending budget (optional)",
    plan_currency: "Currency (no conversion)", plan_preview: "Preview only", plan_download: "Download plan JSON",
    plan_note: "Includes one preflight and one catalog request per model. Assumes one input token per UTF-8 byte and full initial output limits. Excludes protocol overhead, negotiation, extra reasoning and retries. Actual costs can be higher. This preview cannot limit spending.",
    enroll_title: "Official API Keys & Fingerprint Enrollment",
    enroll_desc: "Saved keys are stored in plaintext at ~/.verityprobe/keys.json with mode 0600. Enrollment sends them to the selected provider.",
    enroll_action_title: "Enroll an Official Reference Fingerprint",
    lbl_provider: "Official Provider",
    lbl_model_id: "Official Model ID",
    profile_quality_hint: "Short-answer quality uses the planned sample size. Review reminders start after 30 days. No automatic requests. Local archives never enter rankings.",
    reg_title: "Local & Official Fingerprint Registry",
    reg_desc: "Review model IDs, provenance and output excerpts before sharing exported profiles.",
    reasoning_option: "Model usage check (experimental, extra charges possible)",
    pair_option: "Compare short answers from two signed references (experimental)",
    recheck_hint: "Experimental prompt recheck (no extra requests, higher risk of a wrong ID if the actual revision is missing)",
    identify_title: "Candidate families and model IDs",
    identify_desc: "Compare at least two enrolled families. Distinguishing model IDs requires multiple versions in the same family.",
  },
};

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function syncPairHint() {
  const box = document.getElementById("iPairHint");
  const control = document.getElementById("iPair");
  if (!box || !control) return;
  const usage = document.getElementById("iReasoning");
  if (usage) {
    const provider = document.getElementById("iProvider").value;
    const native = ["anthropic", "gemini"].includes(provider);
    const supported = native ? typeof state.nativeUsage[provider] === "boolean"
      : ["openai_compat", "responses"].includes(provider);
    const visible = !control.disabled && control.checked && supported;
    const available = native ? state.nativeUsage[provider] === true : state.reasoningAvailable;
    document.getElementById("iReasoningOption").hidden = !visible;
    usage.disabled = !visible || !available;
    if (usage.disabled) usage.checked = false;
    const zh = state.lang === "zh";
    const task = provider === "anthropic"
      ? (zh ? "Haiku / Opus · 优先队列" : "Haiku / Opus · Priority queue")
      : (zh ? "Hydrogen / Carbon · 订单对账" : "Hydrogen / Carbon · Order reconciliation");
    document.getElementById("iReasoningHint").textContent = available
      ? native
        ? (zh ? `${task}。比较总输出用量。短答有候选时最多追加 4 次请求，每次输出上限 2,048 Token，不重试。追加用量累计 10,000 Token 停发，末次可能略超。结果不改变型号判定。`
          : `${task}. Compare total output only after a short-answer candidate. Up to 4 additional requests at 2,048 output tokens each. No retries. Stop at 10,000 tokens with possible final overrun. Attribution stays unchanged.`)
        : (zh ? "仅限 Luna 与 Astra。短答有候选时，另发最多 12 次请求，每次输出上限 2,048 Token，不重试。追加用量累计 20,000 Token 停发，最后一次可能略超。结果不改变型号判定。"
        : "Luna and Astra only. A short-answer candidate can trigger up to 12 additional requests at 2,048 output tokens each, without retries. Extra sampling stops at 20,000 tokens with possible final overrun. Attribution stays unchanged.")
      : (zh ? "需要 V2 签名库和匹配的私有用量范围文件。未启用，不会追加请求。"
        : "Requires signed V2 and matching private ranges. Disabled. No extra requests.");
  }
  box.hidden = !control.checked;
  if (box.hidden) return;
  const provider = document.getElementById("iProvider").value;
  const family = {anthropic:"anthropic", gemini:"google"}[provider] || "openai";
  const profiles = state.profiles.filter(p => p.distributed && p.family === family && p.pair_reference !== false);
  const zh = state.lang === "zh";
  if (profiles.length !== 2 || profiles.some(p => p.health?.tasks?.limited)) {
    box.textContent = zh ? "找不到两份合格的签名基准，请先检查指纹库版本。"
      : "Two eligible references are required. Check the signed library.";
    return;
  }
  const names = profiles.map(p => p.model_id).sort().join(zh ? " 与 " : " and ");
  const extra = family === "anthropic"
    ? (zh ? "Claude 行为题和难题初始上限为 1,024 Token。" : "Claude behavior and hard tasks start at 1,024 tokens. ")
    : "";
  box.textContent = zh
    ? `仅在 ${names} 两款中判断。扩展库仍使用原 V2 固定对照。标准档 203 次探针，预检和重试另计。按签名设置采样，短答与分词题上限为 256 Token。${extra}费用可能增加。长题可能走不同线路，真实型号也可能在库外。`
    : `Choose only between ${names}. Expanded libraries retain the fixed V2 pair. Standard uses 203 probes plus preflight and retries. Signed settings allow 256 tokens for short answers and tokenizer probes. ${extra}Usage may increase. Longer tasks may be routed differently. Other models remain possible.`;
}

function syncOfficialModes() {
  for (const [preset, id] of [["vOffPreset", "vOffApiMode"], ["ePreset", "eApiMode"]]) {
    const enabled = document.getElementById(preset).value === "openai";
    document.getElementById(id + "Field")?.classList.toggle("hidden", !enabled);
    const mode = document.getElementById(id);
    if (mode) mode.disabled = !enabled;
  }
}

function renderContrastProfiles() {
  const select = document.getElementById("vContrast");
  const depth = document.getElementById("vDepth").value;
  const previous = select.value;
  const labels = I18N[state.lang];
  const profiles = state.profiles.filter(p =>
    p.profile_id && p.family !== "unknown" && p.provider !== "mock" && p.source !== "demo" &&
    (p.depth === "deep" || (depth === "standard" && p.depth === "standard"))
  );
  select.disabled = depth === "quick" || !profiles.length;
  document.getElementById("vContrastOption").classList.toggle("hidden", depth === "quick");
  select.innerHTML = `<option value="">${profiles.length ? labels.contrast_off : labels.contrast_empty}</option>` +
    profiles.map(p => `<option value="${escapeHtml(p.profile_id)}">${escapeHtml(p.model_id)} · ${escapeHtml(p.depth)} · ${escapeHtml(p.profile_id)}</option>`).join("");
  select.value = !select.disabled && profiles.some(p => p.profile_id === previous) ? previous : "";
}

function verdictText(verdict) {
  const map = {
    VERIFIED_GENUINE: { zh: "✅ 未检出明显差异", en: "✅ No substantial difference detected" },
    SUSPICIOUS_MODIFIED: { zh: "⚠️ 存在差异，建议复测", en: "⚠️ Differences detected. Retest." },
    FAKE_SPOOFED: { zh: "🚨 明显偏离基准，疑似换模", en: "🚨 Suspected substitution" },
    INCONCLUSIVE: { zh: "❓ 证据不足", en: "❓ INCONCLUSIVE" },
  };
  return (map[verdict] || { zh: verdict, en: verdict })[state.lang];
}

function hasMeasuredSimilarity(item) {
  if (!Number.isFinite(item.composite_similarity)) return false;
  if (item.similarity_status != null) return item.similarity_status === "measured";
  // Legacy histories used zero for an empty registry. A real measured zero
  // still belongs on the chart when a candidate was compared.
  if (item.mode !== "identify") return item.verdict !== "INCONCLUSIVE";
  if ((item.probe_stats?.total_calls ?? item.total_calls) === 0) return false;
  return (item.identification?.compared_models ?? item.closest_models?.length ?? 0) > 0;
}

function similarityLabel(item) {
  return hasMeasuredSimilarity(item) ? (item.composite_similarity * 100).toFixed(1) + "%" : "—";
}

function taskRoutingBadge(status) {
  const zh = state.lang === "zh";
  if (status === "review") return zh ? "长题建议复测" : "Retest longer tasks";
  if (status === "clue") return zh ? "长题有弱线索" : "Weak task clue";
  return "";
}

// Keep translations available only for as long as the result remains on screen.

function shortRejections(report) {
  const stats = report?.probe_stats || {};
  const sections = [
    ["target", stats], ["relay", stats.target], ["official", stats.official], ["repeat", stats.repeat_usage],
  ];
  const names = new Map([
    ["num_1_100_en", ["1-100 随机整数 (英)", "Random integer 1-100 (EN)"]],
    ["num_1_100_zh", ["1-100 随机整数 (中)", "Random integer 1-100 (ZH)"]],
    ["num_1_10_en", ["1-10 随机整数 (英)", "Random integer 1-10 (EN)"]],
    ["coin_flip_en", ["抛硬币正反面 (英)", "Coin flip (EN)"]],
    ["coin_flip_zh", ["抛硬币正反面 (中)", "Coin flip (ZH)"]],
    ["rps_en", ["石头剪刀布 (英)", "Rock-Paper-Scissors (EN)"]],
    ["rps_zh", ["石头剪刀布 (中)", "Rock-Paper-Scissors (ZH)"]],
    ["color_en", ["首先想到的颜色 (英)", "First color (EN)"]],
    ["color_zh", ["首先想到的颜色 (中)", "First color (ZH)"]],
    ["city_world_en", ["随机世界城市 (英)", "Random world city (EN)"]],
    ["city_cn_zh", ["随机中国城市 (中)", "Random Chinese city (ZH)"]],
    ["surname_zh", ["随机中文姓氏 (中)", "Random Chinese surname (ZH)"]],
    ["fruit_en", ["随机水果 (英)", "Random fruit (EN)"]],
    ["animal_en", ["随机动物 (英)", "Random animal (EN)"]],
    ["prog_lang_en", ["随机编程语言 (英)", "Random programming language (EN)"]],
    ["letter_az_en", ["随机字母 A-Z (英)", "Random letter A-Z (EN)"]],
    ["month_en", ["随机月份 (英)", "Random month (EN)"]],
    ["planet_en", ["随机太阳系行星 (英)", "Random planet (EN)"]],
    ["element_en", ["随机化学元素 (英)", "Random element (EN)"]],
    ["sport_en", ["随机运动 (英)", "Random sport (EN)"]],
    ["idiom_zh", ["随机四字成语 (中)", "Random Chinese idiom (ZH)"]],
    ["dynasty_zh", ["随机中国朝代 (中)", "Random Chinese dynasty (ZH)"]],
    ["card_suit_en", ["扑克花色 (英)", "Card suit (EN)"]],
    ["word_random_en", ["完全随机英文名词", "Random English noun"]],
  ]);
  const labels = new Map([
    ["request_error", ["请求失败", "Request failed"]],
    ["truncated", ["输出截断", "Truncated response"]],
    ["empty", ["空回复", "Empty reply"]],
    ["reasoning", ["思考标签未闭合或无可见答案", "Unfinished reasoning or no visible answer"]],
    ["service", ["疑似服务提示或拒答", "Possible service message or refusal"]],
    ["template", ["跨题重复模板", "Repeated template across prompts"]],
    ["multiple_words", ["要求单词，收到多个词", "Multiple words in a single-word response"]],
    ["markup", ["词内格式标记", "Formatting inside a word"]],
    ["script", ["包含非拉丁字母", "Non-Latin letters"]],
    ["length", ["长度不符", "Invalid length"]],
    ["choice", ["不在可选范围内", "Outside the allowed choices"]],
    ["number", ["整数格式或范围不符", "Invalid integer or range"]],
    ["format", ["格式不符", "Unsupported format"]],
  ]);
  const result = [];
  for (const [scope, side] of sections) {
    if (!side?.short_rejections) continue;
    for (const [probe, values] of Object.entries(side.short_rejections)) {
      if (!names.has(probe) || !values || typeof values !== "object") continue;
      for (const [code, count] of Object.entries(values)) {
        if (!labels.has(code) || !Number.isInteger(count) || count < 1 || count > 30) continue;
        result.push({scope, probe, code, count});
      }
    }
  }
  return {result, names, labels};
}

function rejectionPanel(report) {
  const {result, names, labels} = shortRejections(report);
  if (!result.length) return "";
  const zh = state.lang === "zh", ix = zh ? 0 : 1;
  const sides = {target:["目标","Target"],relay:["中转站","Relay"],official:["官方对照","Official"],
    repeat:["第二轮","Second round"]};
  const lines = result.map(({scope, probe, code, count}) =>
    `<li>${sides[scope][ix]} · ${escapeHtml(names.get(probe)[ix])} <code>${escapeHtml(probe)}</code> · ${labels.get(code)[ix]} × ${count}</li>`);
  return `<details class="sibling-panel" ${lines.length <= 3 ? "open" : ""}><summary>${zh ? "未计入的短答" : "Excluded short answers"}</summary><ul>${lines.join("")}</ul></details>`;
}

function repeatPanel(report, compact = false) {
  const data = report.reference_info?.repeat_check;
  if (report.mode !== "registry" || !data || data.limit !== 193 ||
      !Number.isInteger(data.extra_calls) || data.extra_calls < 0 || data.extra_calls > 193) return "";
  const zh = state.lang === "zh";
  const reasons = new Map([
    ["not_needed", ["首轮未满足追加条件", "No follow-up needed"]],
    ["quality", ["回答或稳定性检查不完整", "Incomplete or unstable responses"]],
    ["meter", ["计数变化或证据不足", "Different or insufficient counts"]],
    ["variation", ["短答变化不足", "Insufficient variation"]],
    ["reference", ["无法排除库内参考", "Some references remain plausible"]],
    ["settings", ["请求设置发生变化", "Settings changed"]],
    ["replay", ["样本疑似重复，请排查缓存", "Possible replay. Check caching"]],
    ["shift", ["两轮回答分布不同", "The two rounds differ"]],
    ["margin", ["两轮之间的相似性优势不足", "Insufficient agreement between rounds"]],
  ]);
  let label;
  if (data.reason === "replicated" && data.triggered === true && data.extra_calls === 193 &&
      report.verdict === "FAKE_SPOOFED" && report.similarity_status === "sampling_mismatch" &&
      data.original_verdict === "INCONCLUSIVE") {
    label = zh ? "两轮均偏离基准" : "Shift reproduced in two rounds";
  } else if (data.reason === "partial_retest") {
    const key = data.omitted_probe, turn = data.missing_round;
    const stats = report.probe_stats, extra = stats?.repeat_usage;
    const rejected = (turn === 1 ? stats : extra)?.short_rejections;
    if (data.triggered !== false || data.original_verdict !== "INCONCLUSIVE" ||
        data.review_one_missing !== true || data.extra_calls !== 193 ||
        report.verdict !== "INCONCLUSIVE" || report.confidence !== 0 ||
        report.similarity_status !== "sampling_mismatch" || report.composite_similarity !== null ||
        report.reference_info.library_version !== 3 || ![1, 2].includes(turn) ||
        !["animal_en","color_en","fruit_en"].includes(key) || data.retained_prompts !== 17 ||
        data.paired_answers !== 170 || extra?.total_calls !== 193 ||
        !rejected || Object.keys(rejected).length !== 1 || rejected[key]?.multiple_words !== 1 ||
        Object.keys(rejected[key]).length !== 1 || (turn === 1 ? extra : stats)?.short_rejections) return "";
    label = zh ? "17 题仍有偏移，证据不足，建议对齐设置复测" : "Shift on 17 prompts. Inconclusive. Retest with aligned settings.";
    if (!compact) label += zh
      ? `。第 ${turn} 轮一条多词回复，两轮都排除 ${key}，每轮保留 170 条短答。`
      : ` Round ${turn} had one multi-word reply. Excluded ${key} from both rounds, retaining 170 answers each.`;
  } else if (data.triggered === false && data.original_verdict === report.verdict && reasons.has(data.reason)) {
    const firstMissing = report.verdict === "INCONCLUSIVE" && data.reason === "not_needed" &&
      !data.extra_calls && data.detail === "first_incomplete";
    const firstReceipt = report.verdict === "INCONCLUSIVE" && data.reason === "quality" &&
      !data.extra_calls && data.detail === "first_missing_id";
    if (compact && !data.extra_calls && !firstMissing && !firstReceipt) return "";
    let message = reasons.get(data.reason);
    if (firstReceipt) {
      message = ["首轮缺少有效回执 ID，未启动第二轮", "Missing or invalid first-round response ID. No second round"];
    } else if (firstMissing) {
      message = ["首轮有效短答不足 180 条", "Fewer than 180 valid short answers in the first round"];
    } else if (report.verdict === "INCONCLUSIVE" && data.reason === "margin" && data.extra_calls === 193) {
      message = new Map([
        ["round_distance", ["两轮短答分布的距离超出允许范围", "Distance between rounds outside the accepted range"]],
        ["reference_data", ["签名参考数据不完整", "Incomplete signed reference data"]],
        ["reference_gap", ["相对签名参考的相似性优势不足", "Insufficient distance advantage over a signed reference"]],
        ["choices_omission", ["数字与选择题去掉两题后，相似性优势不足", "Insufficient agreement after removing two number or choice prompts"]],
        ["other_omission", ["其他短答去掉两题后，相似性优势不足", "Insufficient agreement after removing two other short prompts"]],
      ]).get(data.detail) || message;
    } else if (report.verdict === "INCONCLUSIVE" && data.reason === "quality" && data.extra_calls) {
      message = new Map([
        ["truncated", ["第二轮输出被截断，已停止", "A truncated response stopped the second round"]],
        ["request_error", ["第二轮请求出错，已停止", "A failed request stopped the second round"]],
        ["empty", ["第二轮收到空回复，已停止", "An empty reply stopped the second round"]],
        ["invalid_answer", ["第二轮短答无效，已停止", "An invalid short answer stopped the second round"]],
        ["missing_id", ["第二轮缺少有效回执 ID，已停止", "A missing or invalid response ID stopped the second round"]],
      ]).get(data.detail) || message;
    }
    label = message[zh ? 0 : 1];
    if (report.verdict === "INCONCLUSIVE" && report.similarity_status === "sampling_mismatch" &&
        report.composite_similarity === null && data.reason === "margin" && data.extra_calls === 193 &&
        ["choices_omission", "other_omission"].includes(data.detail) && data.review === "aligned_retest") {
      label += compact
        ? (zh ? "，建议对齐设置复测" : ". Retest with aligned settings")
        : (zh ? "。全卷去掉任意两题后仍有偏移，证据仍不足。建议对齐推理设置后另行复测，可能产生费用。"
              : ". The full set still shows a shift after any two omissions. Evidence remains inconclusive. Consider a separate scan with aligned settings. It may incur charges.");
      const prior = report.reference_info.settings_review;
      if (prior?.reason === "priority" && prior.corroboration === "supported" &&
          report.reference_info.library_version === 3 && report.confidence === 0) {
        if (data.control_check === "supported") {
          label += zh ? " 两轮均与同一份独立本地对照相符，无法确认实际型号。"
            : " Both rounds agreed with the same independent local control. Identity remains unknown.";
        } else if (data.control_check === "unconfirmed") {
          label += zh ? " 独立本地对照未能同时印证两轮结果。"
            : " The independent local control did not corroborate both rounds.";
        }
      }
    }
  } else return "";
  if (compact) return '<small class="sibling-brief">' + label + '</small>';
  const note = zh ? `追加 ${data.extra_calls} 次请求。复核不能确认实际型号或平台行为。`
    : `${data.extra_calls} additional requests. This cannot establish model identity or provider behavior.`;
  return '<section class="sibling-panel repeat-panel"><strong>' + label +
    '</strong><p class="card-hint">' + note + '</p></section>';
}

function settingsReviewPanel(report, compact = false) {
  if (report.reference_info?.repeat_check?.extra_calls) return "";
  const info = report.reference_info, item = info?.settings_review;
  if (report.mode !== "registry" || report.verdict !== "INCONCLUSIVE" ||
      report.similarity_status !== "sampling_mismatch" || info?.sampling_mismatch !== true ||
      info.library_version !== 3 || info.direct_check || info.matched_settings ||
      item?.changes_verdict !== false || item.same_samples !== true ||
      !["responses", "generateContent"].includes(item.protocol)) return "";
  const zh = state.lang === "zh";
  const priority = item.reason === "priority" && item.corroboration === "supported";
  let note;
  if (priority) note = zh ? "短答与分词计数均支持同一份本地对照，仍无法确认换模。"
    : "Both signals support one local control. Substitution remains unconfirmed.";
  else if (item.corroboration === "not_checked") note = new Map([
    ["meter", zh ? "计数证据不足或可由计量方式解释。" : "Metering evidence was weak or consistent with a billing adjustment."],
    ["answers", zh ? "短答差异可能来自设置。" : "Settings may explain the answer differences."],
    ["quality", zh ? "样本完整性或稳定性不足。" : "Insufficient sample quality or stability."],
  ]).get(item.reason);
  else if (item.reason === "unconfirmed") note = new Map([
    ["unavailable", zh ? "本地对照不可用或校验失败。" : "Local controls were unavailable or invalid."],
    ["disabled", zh ? "未配置本地对照。" : "Local controls are disabled."],
    ["unmetered", zh ? "本地对照缺少分词增量。" : "Local controls lack token deltas."],
    ["no_support", zh ? "本地对照未同时印证短答和计数。" : "No control corroborated both signals."],
  ]).get(item.corroboration);
  if (!note) return "";
  const shifted = item.reason === "unconfirmed";
  if (shifted) note = (zh
    ? "短答偏离声明厂商的四份参考，分词增量与 12 份签名参考均有差异。设置或网关计量也可能影响结果。"
    : "Replies differ from the provider’s four references and token deltas differ from all 12 signed references. Settings or metering may contribute. ") + note;
  const label = priority ? (zh ? "优先复测" : "Priority retest")
    : shifted ? (zh ? "短答与计数均偏离，来源未确认" : "Answers and counts differ. Source unconfirmed")
    : (zh ? "请对齐推理设置" : "Align reasoning settings");
  if (compact) return '<small class="sibling-brief">' + label + '</small>';
  const protocol = item.protocol === "responses" ? "Responses" : "generateContent";
  const how = zh ? "选择标准档和“直接替换核验”，再手动开始。可能产生费用。"
    : "Select Standard and Direct substitution check. Starting a new scan may incur charges.";
  return '<section class="sibling-panel settings-review"><strong>' + label +
    '</strong><p class="card-hint">' + note + '</p><p><code>' + protocol +
    ' · low</code> ' + how + '</p></section>';
}

function localControlPanel(report, compact = false) {
  const info = report.reference_info, check = info?.answer_review;
  if (report.mode !== "registry" || info?.library_version !== 3 ||
      !info.direct_check || info.matched_settings !== true || info.sampling_mismatch !== false ||
      check?.status !== "retest" || check.reason !== "outside_reference_group" ||
      check.same_samples !== true || check.changes_verdict !== false ||
      check.uses_billing_counts !== false) return "";
  const zh = state.lang === "zh";
  const text = new Map([
    ["supported", zh
      ? "本批短答更接近一份独立采集的本地参考。建议另取样本复测，不能据此确认实际型号或平台行为。"
      : "The replies are closer to a separately collected local reference. Repeat with a fresh sample. This cannot identify the model or establish what a service did."],
    ["no_support", zh
      ? "本地参考未能印证这条线索。请核对采样设置，仍无法排除库外型号。"
      : "Local controls did not corroborate this lead. Check sampling settings. An unrepresented model remains possible."],
    ["unavailable", zh
      ? "本地参考无法读取或未通过校验，仅保留短答复查结果。"
      : "Local controls were unavailable or invalid. Only the answer review is available."],
    ["disabled", zh
      ? "未配置本地交叉检查。复测建议仅来自与声明厂商的短答对比。"
      : "Local controls are disabled. The retest lead uses only the declared provider’s references."],
  ]).get(check.corroboration);
  if (!text) return "";
  const title = check.corroboration === "supported"
    ? (zh ? "本地参考支持复测" : "Local controls support a retest")
    : (zh ? "短答偏移，建议复测" : "Short answers shifted. Retest");
  if (compact) return '<small class="sibling-brief">' + title + '</small>';
  return '<section class="sibling-panel local-controls"><strong>' + title +
    '</strong><p class="card-hint">' + text + '</p></section>';
}

function retestContrast(report, compact = false) {
  const info = report.reference_info, point = info?.retest_contrast;
  const omitted = info?.retest_omissions;
  if (omitted !== undefined) {
    const n = omitted?.lead_changes, tied = omitted?.claim_comparison_changes;
    if (point !== undefined || report.mode !== "registry" ||
        report.verdict !== "SUSPICIOUS_MODIFIED" || report.similarity_status !== "measured" ||
        info.library_version !== 3 || !info.direct_check || info.matched_settings !== true ||
        info.sampling_mismatch !== false || info.direct_substitution?.retest_reference ||
        info.task_routing?.status === "review" || omitted?.same_samples !== true ||
        omitted.checks !== 153 || !Number.isInteger(n) || n < 1 || n > 153 ||
        !Number.isInteger(tied) || tied < 0 || tied > n ||
        typeof omitted.claim_nearest !== "boolean" || (omitted.claim_nearest && tied !== n)) return "";
    const zh = state.lang === "zh";
    const title = zh ? `最近参考不稳定 · ${n}/153` : `Unstable closest reference · ${n}/153`;
    if (compact) return `<small class="sibling-brief">${title}</small>`;
    const text = zh
      ? "每次去掉两道短答题，统计原本最近的参考出现并列或被超过的次数。请用相同设置独立复测，不能据此确定实际型号。"
      : "Each check omits two prompts. The count includes ties and reversals. Repeat independently with the same settings before drawing conclusions about model identity.";
    return `<section class="sibling-panel retest-contrast"><strong>${title}</strong><p class="card-hint">${text}</p></section>`;
  }
  if (report.mode !== "registry" || report.verdict !== "SUSPICIOUS_MODIFIED" ||
      report.similarity_status !== "measured" || info?.library_version !== 3 ||
      info.matched_settings !== true || info.sampling_mismatch !== false ||
      !info.direct_check || point?.same_samples !== true ||
      typeof point.reference !== "string" || !point.reference.trim() ||
      typeof info.model_id !== "string" || !info.model_id.trim() ||
      point.claim_nearest !== (point.reference === info.model_id)) return "";
  const values = [point.overall_p, point.varying_p, point.nearest_p, point.claim_distance,
    point.nearest_distance, point.min_two_omission_gap];
  if (!values.every(v => Number.isFinite(v) && v > 0 && v <= 1) ||
      point.overall_p > 0.0025 || point.varying_p > 0.01 || point.min_two_omission_gap <= 1e-12 ||
      (point.claim_nearest
        ? point.nearest_distance !== point.claim_distance || point.nearest_p !== point.overall_p
        : point.nearest_distance > 0.15 || point.nearest_p < 0.01 ||
          point.claim_distance - point.nearest_distance <= 1e-12)) return "";
  const zh = state.lang === "zh", name = escapeHtml(point.reference);
  const title = point.claim_nearest
    ? (zh ? "声明型号仍最接近" : "Claim remains closest")
    : (zh ? "复测参考 · " : "Retest against ") + name;
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const gap = point.min_two_omission_gap.toPrecision(3);
  const text = zh
    ? `在 18 道短答题中去掉任意两题，最接近的同厂商参考都没有改变。它与第二名的平均 JS 散度差最小为 ${gap}。复用同批回答，不能确认实际型号。`
    : `The same reference stays closest after removing any two of 18 prompts. Its minimum mean JS divergence advantage is ${gap}. This reuses one sample and cannot establish identity.`;
  return `<section class="sibling-panel retest-contrast"><strong>${title}</strong><p class="card-hint">${text}</p></section>`;
}

function exampleControls(r,compact=false) {
  if(r.simulation && r.reference_info?.retest_omissions) return retestContrast({...r,mode:"registry"},compact);
  if(r.simulation && r.reference_info?.repeat_check) return repeatPanel({...r,mode:"registry"},compact);
  if(r.simulation && r.reference_info?.settings_review) return settingsReviewPanel({...r,mode:"registry"},compact);
  if(!r.simulation || !r.reference_info?.answer_review) return "";
  return localControlPanel({...r,mode:"registry"},compact);
}
function renderReport(report, containerId, jobId, scroll = true) {
  const el = document.getElementById(containerId);
  el.classList.remove("hidden");

  const summary = report.mode==="identify" ? t("此处仅演示候选排序，没有调用模型，不能据此确认身份。","Simulated ranking only. No model was queried or identified.") : describeSample(report);
  const zh = state.lang === "zh";
  const decision = report.identification;
  const pair = report.mode === "identify" && report.reference_info?.signed_pair;
  const title = pair
    ? (zh ? "限定两款的短答候选 · " : "Short-answer candidate within this pair · ") +
      (pair.candidate || (zh ? "证据不足" : "Inconclusive"))
    : report.mode === "identify" ? (zh ? "库内候选分析" : "Attribution only")
    : verdictText(report.verdict);
  const refId = report.reference_info?.model_id;
  const metricLabel = hasMeasuredSimilarity(report)
    ? (pair ? (zh ? "库内最高相似度" : "Top library score") : (zh ? "相似度" : "Similarity"))
    : report.similarity_status === "sampling_mismatch"
      ? (zh ? "设置不可比" : "Settings differ")
      : (zh ? "证据不足" : "Insufficient");
  const stats = report.layers?.find((l) => l.name === "single_token")?.details;
  const sideRates = stats?.target_valid_rate != null && stats?.ref_valid_rate != null
    ? ` (${zh ? "目标有效率" : "target valid"} ${(Number(stats.target_valid_rate) * 100).toFixed(1)}% · ${zh ? "基准有效率" : "ref valid"} ${(Number(stats.ref_valid_rate) * 100).toFixed(1)}%)`
    : "";
  const permutation = stats?.permutation_p != null
    ? ` · ${Number(stats.n_permutations)} ${zh ? "次置换检验" : "permutations"} · p = ${Number(stats.permutation_p).toPrecision(3)}`
    : "";
  const evidence = stats?.coverage != null && stats?.paired_answers != null
    ? `<p class="card-hint">${zh ? "共同题数" : "Shared prompts"} ${Number(stats.num_probes)} ·
        ${zh ? "有效回答对数" : "Paired answers"} ${Number(stats.paired_answers)} ·
        ${zh ? "有效覆盖率" : "Coverage"} ${(Number(stats.coverage) * 100).toFixed(1)}%${sideRates}${permutation}</p>`
    : "";
  const demoBadge = report.simulation ? `<span class="demo-tag">模拟演示 / DEMO</span>` : "";

  const redFlagsHtml =
    report.red_flags && report.red_flags.length
      ? `<div class="red-flag-box">
          <h4>🚨 异常告警 (Red Flags)</h4>
          <ul>${report.red_flags.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>
        </div>`
      : "";

  const layerNames = {
    single_token: state.lang === "zh" ? "短答分布 (JSD)" : "Short-answer distribution",
    tokenizer: state.lang === "zh" ? "差分 Tokenizer 指纹" : "Differential Tokenizer",
    hard_probes: state.lang === "zh" ? "高难度防分流探针" : "Hard Anti-Routing Probes",
    api_tail: state.lang === "zh" ? "低频回答检查" : "Short-answer tails",
    stylometry: state.lang === "zh" ? "写作风格与排版" : "Stylometry",
  };
  const statusLabels = {
    pass: state.lang === "zh" ? "通过" : "PASS",
    warn: state.lang === "zh" ? "警告" : "WARN",
    fail: state.lang === "zh" ? "异常" : "FAIL",
    skipped: state.lang === "zh" ? "跳过" : "SKIP",
  };

  const layersHtml =
    report.layers && report.layers.length
      ? `<div class="layer-grid">
          ${report.layers
            .map(
              (l) => `
            <div class="layer-card">
              <div class="layer-head">
                <strong>${escapeHtml(layerNames[l.name] || l.name)}</strong>
                <span class="status-chip chip-${escapeHtml(l.status)}">${escapeHtml(statusLabels[l.status] || l.status)}</span>
              </div>
              <div class="layer-score-num">${l.available ? `${(l.score * 100).toFixed(1)}%` : "—"}</div>
              <p class="layer-desc">${escapeHtml(state.lang === "zh" ? l.summary_zh : l.summary_en)}</p>
            </div>
          `
            )
            .join("")}
        </div>`
      : "";

  const famHtml =
    report.closest_families && report.closest_families.length
      ? `<div class="card">
          <h3 class="card-title">🎯 ${state.lang === "zh" ? "家族相似度排名" : "Family similarity"}</h3>
          ${report.closest_families
            .map((f, idx) => {
              const pct = (f.best_similarity * 100).toFixed(1);
              return `
                <div class="bar-row">
                  <span>#${idx + 1} ${escapeHtml(state.lang === "zh" ? f.label_zh : f.label_en)}</span>
                  <div class="bar-track"><div class="bar-fill ${idx === 0 && decision?.family === f.family && f.family !== "unknown" ? "bar-fill-ok" : ""}" data-percent="${Math.max(2, f.best_similarity * 100)}"></div></div>
                  <strong>${pct}%</strong>
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

  const modelHtml =
    report.closest_models && report.closest_models.length
      ? `<div class="card">
          <h3 class="card-title">🔎 ${state.lang === "zh" ? "库内模型相似度排名" : "Model similarity"}</h3>
          ${pair
            ? `<p class="card-hint">${zh ? "本次双型号比较只适用于所选范围。排名第一不能确认身份。" : "The pair result applies to two models only. Rank alone cannot establish identity."}</p>`
            : decision && !decision.model_id
            ? `<p class="card-hint">${zh ? "本次未给出具体型号。下列排名只比较库内样本，真实版本可能未入库。" : "No model ID assigned. The ranking only compares enrolled samples. The actual version may be missing."}</p>`
            : ""}
          ${report.closest_models
            .map((m, idx) => {
              const pct = (m.composite_similarity * 100).toFixed(1);
              return `
                <div class="bar-row">
                  <span>#${idx + 1} <code>${escapeHtml(m.model_id)}</code></span>
                  <div class="bar-track"><div class="bar-fill" data-percent="${Math.max(2, m.composite_similarity * 100)}"></div></div>
                  <strong>${pct}%</strong>
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

  const subgridHtml = famHtml || modelHtml ? `<div class="preview-ranks">${famHtml}${modelHtml}</div>` : "";
  const ps = report.probe_stats;
  const exportLinks = `<div class="preview-actions">
    <button class="btn btn-secondary btn-sm" type="button" data-report="md">${t("导出 Markdown 报告","Export Markdown")}</button>
    <button class="btn btn-ghost btn-sm" type="button" data-report="json">${t("导出 JSON","Export JSON")}</button>
  </div>`;
  el.innerHTML = `
    <div class="verdict-banner verdict-${escapeHtml(report.verdict)}">
      <div>
        <h2 class="verdict-title">${demoBadge}${escapeHtml(title)}</h2>
        <p class="verdict-summary">${escapeHtml(summary)}</p>
        <div>
          ${zh ? "请求模型" : "Requested model"} <code>${escapeHtml(report.claimed_model)}</code>
          ${refId ? ` · ${zh ? "对照模型" : "Reference"} <code>${escapeHtml(refId)}</code>` : ""}
          ${report.reference_info?.library_version ? ` · ${zh ? "模拟目录" : "Demo catalog"} v${escapeHtml(report.reference_info.library_version)}` : ""}
          ${report.reference_info?.matched_settings ? ` · ${zh ? "已按签名基准设置请求" : "Signed request settings applied"}` : ""}
          · <code>${escapeHtml(report.target_base_url)}</code><div class="route-line"><span>POST</span><code>${escapeHtml(report.simulated_request_url)}</code></div>
        </div>
        ${evidence}
      </div>
      <div class="verdict-metrics">
        <div class="metric-pill">
          <div class="metric-val">${similarityLabel(report)}</div>
          <div class="metric-lbl">${metricLabel}</div>
        </div>
      </div>
    </div>
    ${exampleControls(report)}${rejectionPanel(report)}
    ${redFlagsHtml}
    ${layersHtml}
    ${subgridHtml}
    <div class="export-bar"><span>${t("模拟探针","Simulated probes")} ${ps.total_calls} · ${t("真实请求 0 次","0 real requests")}</span>${exportLinks}</div>`;
  el.querySelectorAll("[data-percent]").forEach(node=>node.style.width = node.dataset.percent+"%");
  activeReports.set(containerId, report);
  el.querySelectorAll("[data-report]").forEach(button => {
    button.onclick = () => exportReport(report, button.dataset.report);
  });
  if (scroll) el.scrollIntoView({block:"start"});
}
function formatElapsed(ms) {
  const totalSec = ms / 1000;
  const mins = Math.floor(totalSec / 60);
  const secs = Math.floor(totalSec % 60);
  const tenths = Math.floor((ms % 1000) / 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

function setGaugeProgress(prefix, ratio, done, total, stage) {
  const pct = Math.max(0, Math.min(100, Math.round(ratio * 100)));
  const pctEl = document.getElementById(`${prefix}ProgressPct`);
  const bar = document.getElementById(`${prefix}ProgressBar`);
  const arc = document.getElementById(`${prefix}GaugeArc`);
  const dot = document.getElementById(`${prefix}GaugeDot`);
  const cnt = document.getElementById(`${prefix}ProbeCount`);
  if (pctEl) pctEl.textContent = `${pct}%`;
  if (bar) bar.style.width = `${pct}%`;
  if (arc) {
    const offset = GAUGE_ARC_LEN * (1 - Math.max(0, Math.min(1, ratio)));
    arc.style.strokeDashoffset = String(offset);
  }
  if (dot) {
    const deg = -124 + Math.max(0, Math.min(1, ratio)) * 248;
    dot.setAttribute("transform", `rotate(${deg.toFixed(1)} 120 112)`);
  }
  if (cnt && total > 0) cnt.textContent = `${done} / ${total}`;

  const stagesWrap = document.getElementById(`${prefix}Stages`);
  if (stagesWrap && stage) {
    const activeIdx = STAGE_ORDER.indexOf(stage);
    stagesWrap.querySelectorAll(".stage-pill").forEach((pill) => {
      const idx = STAGE_ORDER.indexOf(pill.getAttribute("data-stage"));
      pill.classList.toggle("active", idx === activeIdx);
      pill.classList.toggle("done", activeIdx >= 0 && idx < activeIdx);
    });
  }
}

function verdictBadgeShort(verdict) {
  const m = {
    VERIFIED_GENUINE: { cls: "chip-pass", zh: "未见明显差异", en: "CONSISTENT" },
    SUSPICIOUS_MODIFIED: { cls: "chip-warn", zh: "有差异，需复测", en: "RECHECK" },
    FAKE_SPOOFED: { cls: "chip-fail", zh: "疑似换模", en: "POSSIBLE SUBSTITUTION" },
    INCONCLUSIVE: { cls: "chip-skipped", zh: "证据不足", en: "INCONCLUSIVE" },
  };
  const item = m[verdict] || { cls: "chip-skipped", zh: verdict, en: verdict };
  return `<span class="status-chip ${item.cls}">${escapeHtml(item[state.lang])}</span>`;
}

function formatDateTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 19).replace("T", " ");
  return d.toLocaleString(state.lang === "zh" ? "zh-CN" : "en-US", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function renderHistoryChart(items) {
  const wrap = document.getElementById("historyChartWrap");
  const chart = document.getElementById("historyChart");
  const comparable = items.filter(hasMeasuredSimilarity);
  if (!comparable.length) {
    wrap.classList.add("hidden");
    chart.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  const ordered = [...comparable].reverse(); // oldest -> newest
  const W = 760;
  const H = 140;
  const padL = 36;
  const padR = 18;
  const padT = 16;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const colorOf = (v) =>
    v === "VERIFIED_GENUINE" ? "#10b981" : v === "SUSPICIOUS_MODIFIED" ? "#f59e0b" : v === "FAKE_SPOOFED" ? "#ef4444" : "#94a3b8";

  const pts = ordered.map((it, idx) => {
    const x = ordered.length === 1 ? padL + plotW / 2 : padL + (idx / (ordered.length - 1)) * plotW;
    const sim = Math.max(0, Math.min(1, it.composite_similarity));
    const y = padT + (1 - sim) * plotH;
    return { x, y, sim, it };
  });

  const gridLines = [0, 50, 100]
    .map((pct) => {
      const y = padT + (1 - pct / 100) * plotH;
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.16)" stroke-dasharray="3 3" />
              <text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-size="10" fill="#94a3b8">${pct}%</text>`;
    })
    .join("");

  const polyline =
    pts.length > 1
      ? `<polyline fill="none" stroke="#098777" stroke-width="2.2" points="${pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}" />`
      : "";

  const circles = pts
    .map((p) => {
      const plan = samplingLabel(p.it);
      const tip = `${formatDateTime(p.it.created_at)} | ${p.it.claimed_model}${plan} | ${(p.sim * 100).toFixed(1)}%`;
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5" fill="${colorOf(p.it.verdict)}" stroke="#0b1020" stroke-width="1.5"><title>${escapeHtml(tip)}</title></circle>`;
    })
    .join("");

  chart.innerHTML = `<svg class="history-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${gridLines}${polyline}${circles}</svg>`;
}

function samplingLabel(item) {
  const zh = state.lang === "zh";
  const focus = item.focused ? (zh ? " · 集中采样" : " · Focused") : "";
  const delay = Number(item.split_delay);
  const spaced = delay > 0 ? (zh ? ` · 分时 ${delay} 秒` : ` · Spaced ${delay}s`) : "";
  const contrast = item.contrast_applied === true ? (zh ? " · 预选指纹" : " · Preselected")
    : item.contrast_applied === false ? (zh ? " · 预选指纹未使用" : " · Preselection skipped") : "";
  return focus + spaced + contrast;
}

function historyModeLabel(item) {
  const zh = state.lang === "zh";
  if (item.mode === "demo") return zh ? "模拟" : "Demo";
  if (item.mode === "identify") {
    if (item.pair_review === true) return zh ? "溯源 · 证据有分歧" : "Attribution · Evidence differs";
    if (item.task_usage_review === true) return zh ? "溯源 · 长题与用量待复测" : "Attribution · Retest tasks and usage";
    if (item.total_output_check) return zh ? "溯源 · 输出用量复核" : "Attribution · Total output usage";
    if (item.reasoning_check) return zh ? "溯源 · 推理用量复核" : "Attribution · Reasoning usage";
    if (item.signed_pair) return zh ? "溯源 · 双型号短答" : "Attribution · Short-answer pair";
    if (item.identification?.recheck_siblings) return zh ? "溯源 · 逐题复核" : "Attribution · Recheck";
    return zh ? "溯源" : "Attribution";
  }
  if (item.mode !== "live_ab") return zh ? "指纹库" : "Registry";
  return (zh ? "实时对照" : "Live A/B") + samplingLabel(item);
}

function renderHistoryTable() {
  const wrap = document.getElementById("historyTableWrap");
  const badge = document.getElementById("historyCountBadge");
  if (state.history.length > 0) {
    badge.textContent = String(state.history.length);
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }

  let filtered = state.history;
  if (state.hideDemoHistory) filtered = filtered.filter((it) => !it.simulation);
  if (state.historyFilter !== "all") filtered = filtered.filter((it) => it.verdict === state.historyFilter);

  renderHistoryChart(filtered);

  if (!filtered.length) {
    wrap.innerHTML = `<div class="alert">
      ${state.lang === "zh" ? "暂无符合条件的鉴定记录。" : "No matching verification records yet."}
    </div>`;
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>时间</th>
          <th>宣称模型</th>
          <th>目标地址</th>
          <th>模式</th>
          <th>结论</th>
          <th>候选家族</th>
          <th>相似度</th>
          <th>耗时</th>
          <th>操作</th>
        </tr>
      </thead>
      <tbody>
        ${filtered
          .map(
            (it) => `
          <tr>
            <td>${escapeHtml(formatDateTime(it.created_at))}</td>
            <td><code>${escapeHtml(it.claimed_model)}</code></td>
            <td title="${escapeHtml(it.target_base_url)}">${escapeHtml(it.target_base_url)}</td>
            <td>${historyModeLabel(it)}${it.reasoning_review === true
              ? `<small class="task-routing-note">${state.lang === "zh" ? "单题建议复测" : "Retest one question"}</small>` : ""}</td>
            <td>${it.mode === "identify" ? "候选分析" : verdictBadgeShort(it.verdict)}${taskRoutingBadge(it.task_status)
              ? `<small class="task-routing-note">${taskRoutingBadge(it.task_status)}</small>` : ""}</td>
            <td>${it.identification && it.identification.level !== "unknown" ? escapeHtml(it.identification.family) : "—"}</td>
            <td>${similarityLabel(it)}</td>
            <td>${Number(it.duration_s || 0).toFixed(1)}s</td>
            <td>
              <button class="btn btn-secondary btn-sm" type="button" data-view-hist="${escapeHtml(it.report_id)}">查看</button>
              <button type="button" class="btn btn-ghost btn-sm" data-history-export="${it.report_id}">MD</button>
              <button class="btn btn-danger btn-sm" type="button" data-del-hist="${escapeHtml(it.report_id)}">删</button>
            </td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
  `;
}
const plan = {items: [], revision: 0, result: null, download: null};

function clearPlanResult() {
  stopBatch();completed=0; $("batchDetails").hidden=true;
  plan.revision++;
  document.getElementById("batchReview").disabled=true;
  plan.result = plan.download = null;
  document.getElementById("planResult").hidden = true;
  document.getElementById("planDownload").disabled = true;
  document.getElementById("planPreview").disabled = false;
}

function addPlanRow() {
  if (plan.items.length >= 100) return;
  plan.items.push({provider: "openai", model: byProvider("openai")[0].id, depth: "standard",
    input_per_million: "", output_per_million: ""});
  clearPlanResult();
  renderPlanRows();
}

function renderPlanRows() {
  const zh = state.lang === "zh";
  const rates = zh ? ["输入单价 / 百万 Token", "输出单价 / 百万 Token"] :
    ["Input per million tokens", "Output per million tokens"];
  const depths = {quick: zh ? "快速" : "Quick", standard: zh ? "标准" : "Standard", deep: zh ? "深度" : "Deep"};
  const options = (values, current) => values.map(([key, text]) =>
    `<option value="${escapeHtml(key)}"${current === key ? " selected" : ""}>${escapeHtml(text)}</option>`).join("");
  const providers = state.presets.flatMap(p => p.id === "openai" ? [
    ["openai", zh ? "OpenAI（优先 Responses）" : "OpenAI (Responses first)"],
    ["openai/responses", "OpenAI Responses"],
    ["openai/chat_completions", "OpenAI Chat Completions"]
  ] : [[p.id, zh ? p.label_zh : p.label_en]]);
  document.getElementById("planAdd").disabled = plan.items.length >= 100;
  document.getElementById("planRows").innerHTML = plan.items.map((item, i) => `
    <div class="plan-row" data-plan-index="${i}">
      <label class="field">${zh ? "厂商" : "Provider"} ${i+1}
        <select data-plan-field="provider" required>${options(providers, item.api_mode && item.api_mode !== "auto" ? item.provider + "/" + item.api_mode : item.provider)}</select></label>
      <label class="field">${zh ? "模型 ID" : "Model ID"}
        <select data-plan-field="model" required>${options(byProvider(item.provider).map(m=>[m.id,m.id]),item.model)}</select></label>
      <label class="field">${zh ? "深度" : "Depth"}
        <select data-plan-field="depth">${options(Object.entries(depths), item.depth)}</select></label>
      ${["input_per_million", "output_per_million"].map((key, j) => `
        <label class="field">${rates[j]}
          <input type="number" min="0" max="1000000000" step="0.00000001" inputmode="decimal"
            data-plan-field="${key}" value="${escapeHtml(item[key])}" /></label>`).join("")}
      <button type="button" class="btn btn-ghost" data-remove-row="${i}" ${plan.items.length === 1 ? "disabled" : ""}>${zh ? "移除" : "Remove"}</button>
    </div>`).join("");
}

function planPayload() {
  const requests = document.getElementById("planRequests").value;
  return {
    currency: document.getElementById("planCurrency").value,
    budget: document.getElementById("planBudget").value || null,
    request_budget: requests === "" ? null : Number(requests),
    models: plan.items.map(item => ({
      provider: item.provider, model: item.model.trim(), depth: item.depth,
      ...(item.api_mode && item.api_mode !== "auto" ? {api_mode: item.api_mode} : {}),
      input_per_million: item.input_per_million || null,
      output_per_million: item.output_per_million || null,
    })),
  };
}

function renderPlanResult() {
  const data = plan.result;
  if (!data) return;
  const box = document.getElementById("planResult");
  const zh = state.lang === "zh";
  const price = n => n == null ? (zh ? "未知" : "Unknown") : escapeHtml(n + " " + data.currency);
  const heading = zh
    ? `${data.rows.length} 项 · ${data.families} 个家族 · ${data.probes} 次探针 · 共 ${data.requests} 次请求`
    : `${data.rows.length} entries · ${data.families} families · ${data.probes} probes · ${data.requests} total requests`;
  const status = zh ? {over: "超出预算", unknown: "缺少单价，无法判断总费用", within: "符合所填预算"} :
    {over: "Over budget", unknown: "Missing rates, total cost unknown", within: "Within specified budget"};
  const label = status[data.budget_status];
  const verdict = !label ? "" : zh
    ? `${label}，按当前顺序可覆盖前 ${data.covered_prefix} 项。`
    : `${label}. The first ${data.covered_prefix} entries fit in order.`;
  const columns = zh ? ["型号", "深度", "本地指纹", "探针", "请求", "情景费用"] :
    ["Model", "Depth", "Local file", "Probes", "Requests", "Scenario cost"];
  box.hidden = false;
  box.innerHTML = `<strong>${escapeHtml(heading)}</strong>
    <p>${zh ? "情景总费用" : "Total scenario cost"} ${price(data.scenario_cost)}</p>
    ${label ? `<p class="alert ${data.budget_status === "within" ? "alert-ok" : "alert-warn"}">${escapeHtml(verdict)}</p>` : ""}
    <div class="table-wrap"><table>
      <thead><tr>${columns.map(c => `<th scope="col">${c}</th>`).join("")}</tr></thead>
      <tbody>${data.rows.map(r => `<tr>
        <td>${escapeHtml(r.provider)}${r.api_mode && r.api_mode !== "auto" ? " (" + escapeHtml(r.api_mode) + ")" : ""} / ${escapeHtml(r.model)}</td>
        <td>${escapeHtml(r.depth)}</td>
        <td>${r.refresh ? (zh ? "更新已有" : "Refresh") : (zh ? "新建" : "New")}</td>
        <td>${r.probes}</td><td>${r.requests}</td><td>${price(r.scenario_cost)}</td>
      </tr>`).join("")}</tbody></table></div>`;
}

function setupEnrollmentPlan() {
  const form = document.getElementById("planForm");
  const rows = document.getElementById("planRows");
  const download = document.getElementById("planDownload");
  addPlanRow();
  document.getElementById("planAdd").addEventListener("click", addPlanRow);
  rows.addEventListener("click", e => {
    const idx = e.target.dataset.removeRow;
    if (idx === undefined || plan.items.length === 1) return;
    plan.items.splice(Number(idx), 1);
    clearPlanResult();
    renderPlanRows();
  });
  form.addEventListener("input", e => {
    const field = e.target.dataset.planField;
    if (field) {
      const index = e.target.closest("[data-plan-index]").dataset.planIndex;
      if (field === "provider") {
        const [provider, mode = "auto"] = e.target.value.split("/");
        Object.assign(plan.items[index], {provider, api_mode: mode});
        if (!byProvider(provider).some(m=>m.id===plan.items[index].model)) {
          plan.items[index].model=byProvider(provider)[0].id;
          renderPlanRows();
        }
      } else {
        plan.items[index][field] = e.target.value;
      }
    }
    clearPlanResult();
  });
  form.addEventListener("submit", async e => {
    e.preventDefault();
    previewPlan();
  });
  download.addEventListener("click", () => {
    if (plan.download) saveFile("plan",plan.download);
  });
}
  const labels = {
    workbench: ["核验工作台", "Verification workspace"],
    intro: [
      "将模型响应与可信基准比对，检查模型替换与混合路由。",
      "Check model responses against a trusted reference for substitution or mixed routing.",
    ],
    guide: ["检测原理", "How it works"],
    targets: ["检测目标", "Targets"],
    reset: ["重置", "Reset"],
    layout_single: ["单项核验", "Single test"],
    layout_models: ["同址多模型", "Multiple models"],
    layout_endpoints: ["多址同模型", "Multiple APIs"],
    url: ["API 地址", "API base URL"],
    key: ["API Key", "API key"],
    model: ["模型 ID", "Model ID"],
    shared_model: ["共享模型 ID", "Shared model ID"],
    baseline: ["对照基准", "Reference"],
    repeat_check: ["双轮复核（实验性，可能增加费用）", "Repeat check (experimental, may cost extra)"],
    one_missing: ["允许一次已知多词名称后继续复核", "Continue after one recognized multi-word name"],
    one_missing_detail: [
      "仅限名单内的英文动物、水果或颜色名，如 red panda。仍可能追加最多 193 次收费请求。两轮都排除该题，只给复测建议。",
      "Only listed English animal, fruit or color names, such as red panda. Up to 193 extra billable requests may still run. Exclude the prompt from both rounds for retest guidance only.",
    ],
    repeat_detail: [
      "仅用于 GPT、Gemini 普通标准档。推理设置不一致且短答和分词均明显偏离时，按当前设置最多追加 193 次请求。每个目标首轮 203 次探针，预检及首轮重试另计。两轮都需完整且不重复的回执 ID。不能确认替代来源。",
      "Standard GPT or Gemini checks only. If reasoning settings differ and both answers and counts shift, repeat up to 193 requests with the current settings. Each initial scan uses 203 probes, plus preflight and initial retries. Both rounds require distinct response IDs for every probe. No substitute is identified.",
    ],
    direct_check: ["直接替换核验（V3 标准档）", "Direct substitution check (V3 standard)"],
    direct_detail: [
      "适合检查整批换模。自动对齐签名库的短答参数，长题上限统一为 1,024 Token，以减少截断。可能增加费用。请选择对应的原生协议。短答复查复用本次回答，仅提示是否需要另取样本。",
      "Check whole-model substitutions using signed short-answer settings and a 1,024-token ceiling for long tasks to reduce truncation. Costs may increase. Use the native protocol. The short-answer review reuses replies and may suggest a fresh scan.",
    ],
    match_settings: ["按签名基准发送请求（标准档）", "Use signed request settings (standard)"],
    match_detail: [
      "仅用签名库。请选相同协议。对齐推理与温度，短答和分词每次最多 256 个输出 Token，V3 新增六款的行为题和难题每题最多 1,024 个输出 Token，费用可能增加。接口拒绝参数时不自动切换。",
      "Use the same protocol as the signed reference. Matches reasoning and temperature. Short answers and tokenizer probes allow 256 output tokens. Long tasks for the six new V3 models allow 1,024 tokens each. Costs may increase. No parameter fallback.",
    ],
    ref_model: ["对照模型 ID（可选）", "Reference model ID (optional)"],
    direct_key: ["官方 API Key", "Official API key"],
    advanced: ["高级采样选项", "Advanced sampling"],
    settings: ["检测设置", "Test settings"],
    depth_quick: ["快速", "Quick"],
    depth_standard: ["标准", "Standard"],
    depth_deep: ["深度", "Deep"],
    per_side: ["次 / 端", "per side"],
    concurrency: ["并发任务数", "Parallel jobs"],
    tasks: ["检测任务", "Targets"],
    calls: ["预计首轮探针", "Initial probes"],
    try_title: ["先看一份示例", "Try a sample"],
    try_desc: ["使用模拟数据，无需 API Key", "Simulated data. No API key needed."],
    try_btn: ["模拟演示", "Try demo"],
    demo_title: ["模拟演示", "Offline demo"],
    demo_desc: [
      "使用模拟数据，不访问外部模型。可一次比较四组结果，或单独查看一个场景。",
      "Compare four simulations or inspect one scenario. No external requests.",
    ],
    demo_compare: ["对比四组模拟结果", "Compare all four scenarios"],
    comparison: ["结果对比", "Comparison"],
    export_summary: ["导出汇总", "Export summary"],
    uncertain: ["证据不足", "Inconclusive"],
  };
  for (const [key, pair] of Object.entries(labels)) {
    I18N.zh[key] = pair[0];
    I18N.en[key] = pair[1];
  }
  function show(group, visible) {
    group.hidden = !visible;
    for (const input of group.querySelectorAll("input, select, button")) input.disabled = !visible || input.matches("[data-demo-key],.reveal");
  }
  function selectField(id, key, label, source) {
    return `<div class="field"><label for="${id}" data-label="${key}">${label}</label>
      <select id="${id}" data-input="${key}">${$(source).innerHTML}</select></div>`;
  }

  function localize(row) {
    const vendor = field(row, "preset");
    if (vendor) {
      for (const option of vendor.options) {
        const names = { openai: "OpenAI", anthropic: "Claude", gemini: "Gemini", xai: "Grok" };
        if (names[option.value]) option.textContent = names[option.value];
      }
    }
    for (const option of field(row, "protocol").options) {
      if (option.value === "openai_compat") option.textContent = t("OpenAI 自动", "OpenAI auto");
      if (option.value === "anthropic") option.textContent = t("Claude 原生", "Claude Messages");
      if (option.value === "gemini") option.textContent = t("Gemini 原生", "Gemini native");
    }
    const dict = I18N[state.lang];
    for (const el of row.querySelectorAll("[data-label]")) {
      const key = el.dataset.label;
      el.textContent =
        dict[{ ref: "ref_model", preset: "lbl_off_provider", protocol: "lbl_protocol" }[key] || key];
      if (key === "model") field(row, key).placeholder = t("输入模型 ID", "Model ID");
      if (key === "ref") field(row, key).placeholder = $("vOffModel").placeholder;
      if (key === "key") field(row, key).placeholder = $("vApiKey").placeholder;
    }
  }

  function vendorKeys() {
    const box = $("providerKeys");
    const used = new Set(
      rowsOf("models")
        .map((row) => field(row, "preset").value)
        .filter(Boolean),
    );
    // Credentials are bound to a provider, never to a row index.
    for (const el of [...box.children]) if (!used.has(el.dataset.vendor)) el.remove();
    for (const id of used) {
      const provider = state.presets.find((p) => p.id === id);
      if (!provider) continue;
      let key = $("official-" + id);
      if (!key) {
        const holder = document.createElement("div");
        holder.className = "field-grid full";
        holder.dataset.vendor = id;
        const mode = id === "openai" ? selectField("batchMode", "mode", "", "vOffApiMode") : "";
        holder.innerHTML = keyField("official-" + id, "", "official") + mode;
        if (mode) holder.classList.remove("full");
        box.append(holder);
        key = $("official-" + id);
      }
      key.placeholder = $("vOffKey").placeholder;
      const label = key.closest(".field").querySelector("label");
      label.textContent = t(provider.label_zh, provider.label_en) + " API Key";
      if (id === "openai") $("batchMode").previousElementSibling.textContent = I18N[state.lang].openai_api;
    }
  }


  const targetFields = (() => {
  const groups = [
    ["OpenAI", "openai", "responses", ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]],
    ["Anthropic", "anthropic", "anthropic", ["claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]],
    ["Google", "gemini", "gemini", ["gemini-4-carbon", "gemini-4-neon", "gemini-helium", "gemini-4-hydrogen"]],
  ];
  const ids = groups.flatMap((group) => group[3]);
  const rank = (name) => ids.includes(name) ? ids.indexOf(name) : ids.length;
  const groupFor = (id) => groups.find((group) => group[3].includes(id));
  function address(text) {
    const raw = text.trim();
    if (!raw || /[\s\\?#@<>"]/.test(raw) || /^https?:\/{3}/i.test(raw)) return null;
    const complete = /^https?:\/\//i.test(raw);
    if (!complete && raw.includes("://")) return null;
    try {
      const url = new URL(complete ? raw : "https://" + raw);
      if (!url.hostname || url.port === "0" || url.username || url.password) return null;
      if (!complete && !/[.:]/.test(url.hostname) && url.hostname !== "localhost") return null;
      return url;
    } catch {
      return null;
    }
  }

  function aliasReference(name, reference, protocol) {
    if (!name || !reference || !document.querySelector('input[name="vMode"][value="registry"]').checked) return null;
    const provider = ["responses", "openai_compat", "chat_completions"].includes(protocol)
      ? "openai" : protocol;
    return state.profiles.find(p => p.distributed && p.library_version === 3 &&
      p.provider === provider && p.model_id !== name &&
      p.model_id.toLowerCase() === reference.trim().toLowerCase());
  }

  // A shortcut may change a protocol selector, never a pasted resource or host.
  function directRoute(reference, raw) {
    const id = reference.toLowerCase(), group = groupFor(id);
    const signed = state.profiles.filter(p => p.distributed && p.library_version === 3);
    if (!group || signed.length !== ids.length || !ids.every(name =>
      signed.some(p => p.model_id === name && p.provider === groupFor(name)[1] &&
        p.depth === "standard" && p.health?.usable !== false))) return null;
    const protocol = group[2], url = address(raw);
    if (raw && !url) return null;
    const path = (url?.pathname || "").replace(/\/+$/, "").toLowerCase();
    const explicit = path.endsWith("/chat/completions") || path.endsWith("/completions") ? "chat_completions"
      : path.endsWith("/responses") ? "responses" : path.endsWith("/messages") ? "anthropic"
      : path.endsWith(":generatecontent") ? "gemini" : null;
    return { id, protocol, conflict: !!explicit && explicit !== protocol };
  }


  return {directRoute,aliasReference};
  })();
  function directPlan() {
    if (live() || value("vDepth") !== "standard" || $("vRepeatCheck").checked ||
        $("vMatchSettings").checked) return null;
    const kind = layout(), rows = kind === "single" ? [null] : rowsOf(kind);
    const changes = [], conflicts = [], protocols = new Set();
    let effort = false, claude = false;
    for (const [i, row] of rows.entries()) {
      const model = kind === "models" ? field(row, "model").value.trim()
        : value(kind === "single" ? "vModel" : "sharedModelId");
      const ref = (kind === "models" ? field(row, "ref").value.trim() : value("vOffModel")) || model;
      const raw = kind === "endpoints" ? field(row, "url").value.trim() : value("vBaseUrl");
      const select = row ? field(row, "protocol") : $("vProvider");
      const route = targetFields.directRoute(ref, raw);
      if (!model || !route || ![...select.options].some(o => o.value === route.protocol)) return null;
      if (route.conflict) conflicts.push(i + 1);
      if (select.value !== route.protocol && !(route.protocol === "responses" && select.value === "openai_compat"))
        changes.push([select, route.protocol]);
      protocols.add({responses: "Responses", anthropic: "Messages", gemini: "generateContent"}[route.protocol]);
      if (["gpt-6-luna", "gpt-6.1-terra"].includes(route.id)) effort = true;
      if (route.protocol === "anthropic") claude = true;
    }
    if (!rows.length || ($("vDirectCheck").checked && !changes.length && !conflicts.length)) return null;
    return {changes, conflicts, protocols: [...protocols].join(" / "), effort, claude};
  }

  function directHint() {
    const panel = $("directSetup"), apply = $("applyDirectSetup"), plan = directPlan();
    panel.hidden = !plan;
    apply.hidden = !plan || !!plan.conflicts.length;
    const text = $("directSetupText");
    text.textContent = "";
    if (!plan) return;
    if (plan.conflicts.length) {
      const list = plan.conflicts.join(", ");
      text.textContent = t(
        `第 ${list} 项的地址指定了其他协议。直接替换核验需要对应的原生接口，请核对地址或填写服务根地址。`,
        `The URL in row(s) ${list} specifies another protocol. Check the native route or use the service base URL for a direct check.`);
      return;
    }
    const reasons = [];
    if (plan.effort) reasons.push(t("Luna 和 Terra 按基准使用 low 推理。", "Use low reasoning for Luna and Terra."));
    if (plan.claude) reasons.push(t("Claude 长题上限提高到 1,024 Token 可减少截断。", "Allow 1,024 tokens on Claude long tasks to reduce truncation."));
    if (plan.changes.length) reasons.push(t(
      `将调整 ${plan.changes.length} 项协议。本批使用 ${plan.protocols}。`,
      `Change ${plan.changes.length} protocol selection(s). This set uses ${plan.protocols}.`));
    if (!reasons.length) reasons.push(t("可按官方基准设置检查整批替换。", "Use reference settings to check whole-model substitution."));
    reasons.push(t("正式版可能增加用量。本页只做模拟。", "Usage may increase in the installed app. Simulations only here."));
    text.textContent = reasons.join(state.lang === "zh" ? "" : " ");
    apply.textContent = t("应用直接替换核验设置", "Apply direct check settings");
  }

  // Read only the active layout. Editing a model must not recreate credential fields.
  function referenceHints() {
    const kind = layout();
    const signed = $("vMatchSettings").checked || $("vDirectCheck").checked;
    const matches = new Set();
    const opus = (id) => id.toLowerCase().replaceAll(".", "-") === "claude-opus-5-6";
    let largerBudget = false, hasAlias = false;
    for (const row of kind === "single" ? [null] : rowsOf(kind)) {
      const model = kind === "models" ? field(row, "model").value.trim()
        : value(kind === "single" ? "vModel" : "sharedModelId");
      const ref = (kind === "models" ? field(row, "ref").value.trim() : value("vOffModel")) || model;
      const protocol = row ? field(row, "protocol").value : value("vProvider");
      const provider = kind === "models" ? field(row, "preset").value : value("vOffPreset");
      if (ref) matches.add(ref.toLowerCase());
      if (!signed && targetFields.aliasReference(model, ref, protocol)) hasAlias = true;
      const nativeReference = live() ? provider === "anthropic"
        : state.profiles.some((p) => p.model_id.toLowerCase() === ref.toLowerCase() &&
            (!signed || p.distributed) && p.family === "anthropic");
      if ((protocol === "anthropic" && !signed && opus(model)) ||
          (nativeReference && opus(ref) && (live() || protocol === "anthropic"))) largerBudget = true;
    }
    $("registryNote").hidden = live();
    const limited = [];
    for (const id of matches) {
      const profiles = state.profiles.filter((p) =>
        p.model_id.toLowerCase() === id && (!signed || p.distributed) &&
        !["unsupported", "unstable", "template"].includes(p.health?.reason));
      if (profiles.length && profiles.every((p) => p.health?.tasks?.limited))
        limited.push(profiles[0].model_id);
    }
    $("registryNote").textContent = t(
      `模拟指纹库中有 ${state.profiles.length} 份记录。正式版只需待测端密钥。缺少同名基准时可能只提供候选线索。`,
      `${state.profiles.length} profiles. Only the target key is needed in the installed app. Without an exact reference, only candidate evidence may be available.`,
    );
    if (limited.length) {
      $("registryNote").textContent += t(
        ` 任务覆盖不足的基准仅可筛查差异（${limited.join("、")}），建议使用实时对照。`,
        ` References with incomplete tasks can only screen for drift (${limited.join(", ")}). Consider live A/B.`,
      );
    }
    directHint();
    if ($("directSetup").hidden && !live() && value("vDepth") === "standard" && !signed &&
        [...matches].some((id) => ["gpt-6-luna", "gpt-6.1-terra"].includes(id) &&
          state.profiles.some((p) => p.distributed && p.model_id.toLowerCase() === id))) {
      $("registryNote").textContent += t(
        " Luna 和 Terra 的默认推理设置可能与基准不同。建议选择直接替换核验或按签名基准发送请求。",
        " Luna and Terra defaults can differ from the reference. Consider a direct check or signed settings.",
      );
    }
    if (hasAlias) {
      $("registryNote").textContent += t(
        " 仍请求网关别名，初始参数按对照型号的常规默认值设置。推理和输出用量可能变化。",
        " The gateway receives the alias. Initial settings use the reference model’s ordinary defaults. Reasoning and output costs may change.",
      );
    }
    return largerBudget && !$("vDirectCheck").checked;
  }

  function estimate() {
    const count = isBatch() ? rowsOf(layout()).length : 1;
    const probes = { quick: 71, standard: 203, deep: 504 }[value("vDepth")] * count * (live() ? 2 : 1);
    $("targetCount").textContent = count;
    $("probeCount").textContent = probes.toLocaleString("en-US");
    const extra = live() && $("vAdaptive").checked ? count * 200 : 0;
    $("costHint").textContent =
      ($("vRepeatCheck").checked
        ? t(`模拟双轮复核最多另加 ${count * 193} 次请求，不收费。`, `Up to ${count*193} additional simulated requests. No charges. `)
        : "") +
      (referenceHints()
        ? t("Opus 5.6 原生协议每道行为题上限 1,024 Token。", "Native Opus 5.6 allows 1,024 tokens per behavior task. ")
        : "") +
      ($("vDirectCheck").checked
        ? t("V3 短答和分词题上限 256，长题上限 1,024 Token，可能增加用量。", "V3 limits of 256 short-answer and tokenizer tokens and 1,024 long-task tokens may increase usage. ")
        : $("vMatchSettings").checked
        ? t("已选择签名参数，可能增加用量。", "Signed settings may increase token usage. ")
        : "") +
      (extra ? t(`自动复测最多另加 ${extra} 次。`, `Retests can add up to ${extra} probes. `) : "") +
      t(
        "仅模拟请求量，本页不访问接口、不产生费用。",
        "Simulated volume only. No network calls or charges.",
      );
    $("submitLabel").textContent = busy
      ? t("模拟中…", "Simulating…")
      : isBatch()
        ? t(`开始模拟核验 · ${count} 项`, `Simulate ${count} tests`)
        : t("开始模拟核验", "Run simulation");
  }

  function refresh() {

    const kind = layout(),
      models = kind === "models",
      endpoints = kind === "endpoints";
    const multi = isBatch();
    show($("sharedAddress"), !endpoints);
    show($("singleTarget"), !multi);
    show($("sharedModel"), endpoints);
    $("multiTargets").hidden = !multi;
    $("parallel").parentElement.hidden = !multi;
    if (multi && !rowsOf(kind).length) {
      add(kind);
      add(kind);
    }
    show($("modelRows"), models);
    show($("endpointRows"), endpoints);
    if (multi) {
      const rows = rowsOf(kind);
      rows.forEach((row, i) => {
        row.querySelector(".target-row-title span").dataset.index = i + 1;
        row.querySelector(".target-row-title span").textContent =
          (models ? t("模型", "Model") : "API") + " " + (i + 1);
        const remove = row.querySelector("[data-remove]");
        remove.disabled = rows.length <= 2;
        remove.setAttribute("aria-label", t("移除第 " + (i + 1) + " 项", "Remove target " + (i + 1)));
        if (models) show(field(row, "preset").parentElement, live());
        localize(row);
      });
      $("multiHint").textContent = models
        ? t(
            "共用上方地址和密钥，每个模型可单独选择协议与基准。",
            "Reuse the URL and key above. Choose a protocol and reference per model.",
          )
        : t(
            "各地址独立使用密钥和协议，均与同一基准比对。",
            "Each endpoint has its own key and protocol, with one shared reference.",
          );
      $("addTarget").disabled = rows.length >= limit;
      $("addTarget").querySelector("span").textContent =
        rows.length >= limit
          ? t("已达 20 项", "20 targets maximum")
          : models
            ? t("添加模型", "Add model")
            : t("添加 API 地址", "Add API endpoint");
    }
    show($("sharedReference"), !models);
    show($("officialPresetField"), !models && live());
    $("liveAbOptions").classList.toggle("hidden", !live());
    const canMatch = !live() && value("vDepth") === "standard";
    $("matchSettingsGroup").hidden = !canMatch;
    if (!canMatch) {
      $("vMatchSettings").checked = false;
      $("vDirectCheck").checked = false;
    }
    $("vRepeatCheck").disabled = library !== 3;
    if (!canMatch || library !== 3) $("vRepeatCheck").checked=false;
    $("matchDetail").hidden = $("vDirectCheck").checked || $("vRepeatCheck").checked;
    $("repeatDetail").hidden = $("vDirectCheck").checked || $("vMatchSettings").checked;
    $("oneMissingGroup").hidden = !$("vRepeatCheck").checked;
    if (!$("vRepeatCheck").checked) $("vReviewOneMissing").checked = false;
    $("repeatOption").hidden = !$("vRepeatCheck").checked || $("vReviewOneMissing").checked;
    $("repeatGuide").hidden = !$("vRepeatCheck").checked;
    $("vDirectCheck").disabled = library !== 3;
    if (library !== 3) $("vDirectCheck").checked = false;
    show($("officialCredentials"), !models && live());
    syncOfficialModes();
    if (models) vendorKeys();
    show($("providerKeys"), models && live());
    for (const btn of document.querySelectorAll(".reveal")) {
      btn.setAttribute(
        "aria-label",
        btn.getAttribute("aria-pressed") === "true" ? t("隐藏密钥", "Hide key") : t("显示密钥", "Show key"),
      );
    }
    estimate();
  }

  function artwork() {
    const lines = Array.from({ length: 16 }, (_, i) => {
      const r = 9 + i * 5,
        h = r * 1.14,
        end = 110 + r * 0.55;
      return `<path d="M${91 - r} ${end + 8} Q${98 - r} ${end - 12} ${96 - r} 85 a${r} ${h} 0 0 1 ${2 * r} 0 q4 52 -23 ${106 - i * 1.5}"/>`;
    });
    document.querySelector(".print-art").innerHTML =
      `<svg viewBox="0 0 200 205" fill="none" stroke-width="1.4" stroke-linecap="round">
      <defs><linearGradient id="printLines" x1="0%" x2="100%" y1="0%" y2="10%">
        <stop stop-color="#49ffca" stop-opacity=".05"/><stop offset=".5" stop-color="#46e7c0" stop-opacity=".66"/>
        <stop offset="1" stop-color="#16bcbb" stop-opacity=".1"/></linearGradient></defs>
      <g stroke="url(#printLines)">${lines.join("")}<path d="M96 82q6 55-33 103"/></g>
      </svg>`;
  }
  // Public catalog labels only. The synthetic examples never load a profile or a real score.
  // Keep presentation order separate from protocol and signed library membership.
  // Within each provider, the product tiers follow the project's curated P0 list.
  const catalog = [
    { vendor: "OpenAI", protocol: 0, models: [
      { id: "gpt-6.3-astra", since: 1 },
      { id: "gpt-6.2-sol", since: 3 },
      { id: "gpt-6.1-terra", since: 3 },
      { id: "gpt-6-luna", since: 1 },
    ] },
    { vendor: "Anthropic", protocol: 1, models: [
      { id: "claude-fable-5-2", since: 3 },
      { id: "claude-opus-5-6", since: 1 },
      { id: "claude-sonnet-5-6", since: 3 },
      { id: "claude-haiku-5-5", since: 1 },
    ] },
    { vendor: "Google", protocol: 2, models: [
      { id: "gemini-4-carbon", since: 1 },
      { id: "gemini-4-neon", since: 3 },
      { id: "gemini-helium", since: 3 },
      { id: "gemini-4-hydrogen", since: 1 },
    ] },
  ];
  const models = catalog.flatMap(({vendor, protocol, models: entries}) =>
    entries.map(entry => ({...entry, vendor, protocol}))
  ).map((entry, index) => ({...entry, index}));
  const version = "0.5.0";
  let library = 3;
  const available = () => models.filter(m => m.since <= library);
  const size = () => available().length;
  const leaders = () => catalog.map(group => available().find(m => m.vendor === group.vendor));
  const byVendor = (entries, draw) => {
    const selected = new Set(entries.map(m => m.index));
    return catalog.map(({ vendor }) => {
      const group = models.filter(m => m.vendor === vendor && selected.has(m.index));
      return group.length ? draw(vendor, group) : "";
    }).join("");
  };

  let stopSetting = 2;
  const stopCounts = [32, 18, 4];
  const stopNames = () => [
    tr("两组都完整", "Both panels complete"),
    tr("一组首题截断", "One panel truncated at the start"),
    tr("两组首题均截断", "Both panels truncated at the start"),
  ];
  const bases = ["https://api.llmhub.com.cn", "https://api.omninodetech.com"];

  // Parse only in memory. Never attach an entered address to a navigable element.
  function normalizeBase(input) {
    const text = input.trim();
    if (!text || /[\s\\?#@<>"`%]/.test(text) || /^(?:sk-|AIza|ghp_|github_pat_)/i.test(text)) return "";
    const explicit = /^https?:\/\//i.test(text);
    if ((!explicit && text.includes("://")) || /^https?:\/\/\//i.test(text)) return "";
    try {
      const url = new URL(explicit ? text : "https://" + text);
      if (!url.hostname || url.username || url.password || url.port === "0") return "";
      if (!explicit && !/[.:]/.test(url.hostname) && url.hostname !== "localhost") return "";
      const prefix = url.pathname.replace(/\/+$/, "")
        .replace(/\/(?:chat\/completions|responses|messages|models\/[^/]+:generateContent)$/i, "")
        .replace(/(?:\/v1(?:beta)?)+$/i, "");
      if (/(?:^|\/)(?:keys?|api[_-]?keys?|token|secret|bearer|password|auth)(?:\/|$)|\/(?:sk-|AIza|ghp_|github_pat_)/i.test(prefix)) return "";
      return url.origin + prefix;
    } catch {
      return "";
    }
  }
  const levels = [71, 203, 504];
  const signals = [
    { color: "pass", sim: 96.8, seconds: 18.7, layers: [98, 100, 91, 94] },
    { color: "warn", sim: 72.3, seconds: 24.2, layers: [61, 100, 74, 66] },
    { color: "fail", sim: 31.7, seconds: 21.6, layers: [19, 38, 60, 36] },
    { color: "skipped", sim: null, seconds: 8.4, layers: [null, null, 56, null] },
  ];
  const outcomes = () => [
    tr("未见明显差异", "Consistent"),
    tr("建议复测", "Review"),
    tr("疑似换模", "Mismatch"),
    tr("证据不足", "Inconclusive"),
  ];
  const depths = () => [tr("快速", "Quick"), tr("标准", "Standard"), tr("深度", "Deep")];
  const opt = (list, index) =>
    list.map((v, i) => `<option value="${i}" ${index === i ? "selected" : ""}>${v}</option>`).join("");
  const pick = (id, label, values, index) => `<div class="field"><label for="${id}">${label}</label>
    <select id="${id}">${opt(values, index)}</select></div>`;
  function lab() {
    const used = stopCounts[stopSetting];
    return `<div class="card offline-lab">
      <div class="section-head"><h2>${icon("bolt")}${tr("提前停发演示", "Early stopping")}</h2></div>
      <p class="tip">${tr("离线实验 · 两款模拟型号，两个题型。每组答完后检查截断，仅停止已经无法通过的题型。", "Offline lab · Two models and two panels. After each group, retire panels with truncated replies.")}</p>
      ${pick("stopSetting",tr("模拟条件", "Simulation"),stopNames(),stopSetting)}
      <div class="stop-metrics" aria-live="polite">
        <div><small>${tr("模拟执行", "Simulated")}</small><strong id="usedCount">${used} / 32</strong></div>
        <div><small>${tr("跳过", "Skipped")}</small><strong id="savedCount">${32 - used}</strong></div>
      </div><div class="stop-dots" aria-hidden="true">${Array.from({length:32}, (_,i)=>`<i class="${i<used?"used":""}"></i>`).join("")}</div>
      <p class="tip">${tr("这是独立实验，不改变上方核验的请求量或结论。", "Independent of the scan above. These counts do not change its estimate or verdict.")}</p></div>`;
  }

  function reason(r) {
    if(r.reference_info?.repeat_check?.reason==="partial_retest")return tr("排除一题后仍需复测","Retest after one omitted prompt");
    if(r.reference_info?.settings_review?.reason==="unconfirmed") return tr(
      "模拟短答和分词计数均偏离。配置不同，且没有同一份独立对照印证。仍然证据不足，本页不发送请求。",
      "Simulated answers and counts differ. Unmatched settings and lack of corroboration leave the result inconclusive. No network requests.");
    if (r.reference_info?.repeat_check) return r.reference_info.repeat_check.triggered ? tr("两轮偏离参考","Repeated shift") : tr("未重现偏移","Shift not reproduced");
    if(r.reference_info?.settings_review) return tr("推理设置不同","Reasoning settings differ");
    return [
      tr("短答和分词接近参考", "Short answers and counts agree"),
      tr("部分题目改变复核方向", "Sensitive to individual prompts"),
      tr("多组证据偏离声明", "Multiple groups differ"),
      tr("有效样本不足", "Insufficient usable responses"),
    ][r.signal];
  }
  function describeSample(r) {
    if(r.reference_info?.repeat_check?.reason==="partial_retest")return tr(
       "模拟首轮有一条多词答复。两轮排除同一题，均保留 170 条短答。结果仍为证据不足。","One simulated multi-word reply. Both rounds omit the same prompt and retain 170 answers. The result remains inconclusive.");
    if (r.reference_info?.repeat_check) return r.reference_info.repeat_check.triggered ?
      tr("模拟两轮短答与计数均出现偏移。无法确认实际来源。真实请求为零。","Simulated repeated shift. Source unconfirmed. Zero real requests.") :
      tr("模拟第二轮差异不稳定。保留证据不足。真实请求为零。","Simulated second sample was unstable. Inconclusive. Zero real requests.");
    if(r.reference_info?.settings_review?.reason==="unconfirmed") return tr(
      "模拟短答和分词计数均偏离。配置不同，且没有同一份独立对照印证。仍然证据不足，本页不发送请求。",
      "Simulated answers and counts differ. Unmatched settings and lack of corroboration leave the result inconclusive. No network requests.");
    if(r.reference_info?.settings_review) return tr(
      "模拟推理设置不一致。两组信号建议优先复测，当前仍然证据不足。本页不读取真实指纹，也不会发送请求。",
      "Simulated settings mismatch. Two signals support a priority retest. The verdict remains inconclusive. No real data or model calls.");
    if(r.reference_info?.answer_review) return tr(
      "模拟短答偏离声明厂商的四份参考，本地对照也支持另取样本复测。本页没有读取真实指纹或调用模型。",
      "Simulated answers differ from all four references. A simulated local control supports retesting. No real fingerprints or model requests were used.");

    return [
      tr("模拟样本与参考接近。未检出差异仍无法排除低比例分流。", "This sample resembles its reference. Occasional rerouting can still go undetected."),
      tr("移除个别题目后，短答偏移方向发生变化。请核对接口协议与推理设置，换时段用独立样本复测。建议复测不计为检出。", "The direction changes when individual questions are removed. Check protocol and reasoning settings, then take a fresh sample. A retest suggestion does not count as a detection."),
      tr("两组短答与分词计数同时偏离参考，应核查上游路由和计量方式。该结果无法确认实际使用的型号。", "Both short-answer groups and token counts diverge. Check routing and metering. This result cannot establish a replacement ID."),
      tr("网关超时或输出截断可能减少有效样本。未完成的回答不计作错误，综合相似度暂不显示。", "Timeouts or truncation can leave too few usable samples. Missing answers are excluded and the similarity score is withheld."),
    ][r.signal];
  }

const unitBudgets = [{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]},{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]},{"quick":[71,18967,3368],"standard":[203,29775,6472],"deep":[504,52318,11784]},{"quick":[71,18967,3368],"standard":[203,29775,6472],"deep":[504,52318,11784]},{"quick":[71,18967,3368],"standard":[203,29775,6472],"deep":[504,52318,11784]},{"quick":[71,18967,8192],"standard":[203,29775,11296],"deep":[504,52318,16608]},{"quick":[71,18967,3368],"standard":[203,29775,6472],"deep":[504,52318,11784]},{"quick":[71,18967,3368],"standard":[203,29775,6472],"deep":[504,52318,11784]},{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]},{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]},{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]},{"quick":[71,18967,18728],"standard":[203,29775,53032],"deep":[504,52318,130344]}];
state.presets = [{"id": "openai", "label_zh": "OpenAI 官方", "label_en": "OpenAI Official"}, {"id": "anthropic", "label_zh": "Anthropic (Claude) 官方", "label_en": "Anthropic (Claude) Official"}, {"id": "gemini", "label_zh": "Google Gemini 官方", "label_en": "Google Gemini Official"}];

// Preview adapter. Simulations are computed locally, with no credentials.
const $ = id => document.getElementById(id);
const t = (zh, en) => state.lang === "zh" ? zh : en;
const tr = t;
const icon = name => `<svg class="ico" aria-hidden="true"><use href="#ic-${name}"/></svg>`;
const value = id => $(id).value.trim();
const layout = () => document.querySelector('input[name="layout"]:checked').value;
const live = () => document.querySelector('input[name="vMode"]:checked').value === "live_ab";
const isBatch = () => layout() !== "single";
const rowsOf = kind => [...$(kind === "models" ? "modelRows" : "endpointRows").children];
const field = (row, key) => row.querySelector(`[data-input="${key}"]`);
const limit = 20;
let busy = false, serial = 0, runNumber = 0, lastBatch = [], updating = false;
const personal = new Map(), activeReports = new Map();
const vendors = ["openai", "anthropic", "gemini"];
const nativeModes = ["responses","anthropic","gemini"];
const verdicts = ["VERIFIED_GENUINE","SUSPICIOUS_MODIFIED","FAKE_SPOOFED","INCONCLUSIVE"];
const probeCounts = { quick:71, standard:203, deep:504 };
const options = list => list.map(([key,text]) => `<option value="${escapeHtml(key)}">${escapeHtml(text)}</option>`).join("");
const extraLabels = {
  repeat_guide: [
    "想看第二轮效果，请选 GPT 或 Gemini，在「模拟场景设置」中将首轮设为「证据不足」。勾选或取消「模拟第二轮仍有相同偏移」，再点「开始模拟核验」查看两种结果。",
    "Choose GPT or Gemini. In Simulation scenarios, set the first round to Inconclusive. Toggle the second-round shift and run the simulation to compare both outcomes.",
  ],
  repeatAgrees:["模拟第二轮仍有相同偏移","Simulate the same shift in a second round"],
  paired_example:["模拟设置不一致时，两项信号由同一份本地对照印证","Simulate one control supporting both signals with mismatched settings"],
  enroll_action_title:["一键采集官方基准指纹","Enroll an official reference"],
  url:["API 地址","API base URL"],
  key:["API Key","API key"],
  temporary_key:["官方 API Key","Official API key"],
  intro: ["模拟预览 · 密钥框仅展示位置，不接收密钥，不访问所选接口。", "Preview only. Key fields are disabled. No API calls."],
  notice: ["VerityProbe 0.5.0 · 所有结果均为模拟，刷新后清空。", "VerityProbe 0.5.0 · Simulated results reset on reload."],
  release: ["获取正式版 ↗", "Get the app ↗"],
  examples: ["模拟场景设置", "Simulation scenarios"],
  hist_desc: ["历史仅保留在当前页面。导出内容含模拟结果及地址，刷新后清空。", "Session history resets on reload. Exports include simulated results and addresses."],
  enroll_title: ["官方密钥与指纹采集", "Official API keys and enrollment"],
  enroll_desc: ["预览中无法输入或保存密钥。正式版可在这里配置官方密钥。", "Only the installed app accepts or stores official keys."],
  batch_hint: ["可用上方的试算计划模拟批量采集。文件导入、付费请求与跨会话续采仅正式版可用。", "Simulate a batch from the plan above. File import, paid requests and saved progress require the installed app."],
  batch_limit: ["模拟进度只在本页保留，不产生费用。", "Progress is simulated in this page and incurs no cost."],
  batch_start: ["开始或继续模拟采集", "Start or resume simulation"],
  batch_pause: ["暂停模拟", "Pause simulation"],
  identify_desc: ["演示候选排序。真实身份需要独立证据，不能通过排名确定。", "Simulated ranking. A rank cannot establish identity."],
  reg_desc: ["按厂商分组，组内高档位在前。型号名称来自公开目录，覆盖情况及采集操作为模拟。", "Public model IDs grouped by provider, higher tiers first. Coverage and enrollment are simulated."],
  profile_quality_hint: ["正式版可核查每份指纹的覆盖情况和采集日期。模拟采集仅保留至本页刷新。", "The installed app checks coverage and age. Simulated enrollments reset on reload."],
  split_hint: ["正式版可分时采样。模拟不会等待或发送请求。", "The installed app supports delayed sampling. This simulation does not wait or make requests."],
  plan_hint: ["用公开型号试算，单价可留空。仅在浏览器内计算，不会发起请求。", "Estimate a plan using the catalog. Rates are optional. No provider requests."],
  demo_desc: ["选择一个模拟场景或比较全部四种结果。所有示例只在本页运行。", "Try one scenario or compare all four. Examples run in this page only."],
  demo_gpt_ds: ["模拟跨厂商替换", "Cross-provider substitution"],
  demo_claude_kimi: ["模拟证据不足", "Insufficient evidence"],
  demo_partial: ["模拟需要复测", "Retest suggested"],
  comparison: ["模拟结果对比", "Simulation results"],
  export_summary: ["导出模拟汇总", "Export demo JSON"],
};
for (const [name, pair] of Object.entries(extraLabels)) {
  I18N.zh[name]=pair[0];
  I18N.en[name]=pair[1];
}
const lookup = id => models.find(m => m.id === String(id).trim().toLowerCase());
const providerOf = id => vendors[lookup(id)?.protocol ?? 0];
const native = id => nativeModes[lookup(id)?.protocol ?? 0];
const byProvider = id => available().filter(m => vendors[m.protocol] === id);
function replaceOptions(el, html, fallback = "") {
  const previous = el.value;
  el.innerHTML=html;
  if ([...el.options].some(o=>o.value === previous)) el.value=previous;
  else if (fallback && [...el.options].some(o=>o.value === fallback)) el.value=fallback;
}
function modelOptions(optional = false, entries=available()) {
  const blank = optional ? options([["", t("留空则使用同名模型","Use target model ID")]]) : "";
  return blank + byVendor(entries,(vendor,group) =>
    `<optgroup label="${vendor}">${options(group.map(m=>[m.id,m.id]))}</optgroup>`);
}
function makeEditable(select) {
  const box=document.createElement("div");
  box.className="picker-control";
  select.replaceWith(box);
  const raw=document.createElement("input");
  raw.type="text";
  raw.maxLength=150;
  raw.id=select.id;
  const optional=raw.id==="vOffModel" || select.dataset.input==="ref";
  if(select.dataset.input)raw.dataset.input=select.dataset.input;
  raw.value=raw.defaultValue=optional?"":select.value;
  raw.autocomplete="off";
  raw.required=!optional;
  raw.className="model-entry";
  select.removeAttribute("id");
  select.removeAttribute("data-input");
  select.required=false;
  select.className="model-presets";
  select.dataset.for=raw.id;
  box.append(raw,select);
  refreshPicker(raw);
  select.addEventListener("change",e=>{
    e.stopPropagation();
    if(!select.value)return;
    raw.value=select.value;
    select.value="";
    modelChanged(raw);
    clearResults();syncForm();
  });
}
function refreshPicker(raw) {
  const picker=raw.nextElementSibling;
  picker.innerHTML=modelOptions(true);
  picker.options[0].textContent=t("型号","Models");
  picker.options[0].disabled=true;
  picker.selectedIndex=0;
  picker.setAttribute("aria-label",t("选择型号","Choose model"));
  raw.placeholder=raw.required?t("可输入别名","Enter an alias"):t("留空则使用同名模型","Use target ID");
}
function modelControl(id, optional=false) {
  const old=$(id);
  const select=document.createElement("select");
  select.id=id;
  select.required=!optional;
  select.innerHTML=modelOptions(optional);
  if (old.parentElement.classList.contains("control")) old.parentElement.replaceWith(select);
  else old.replaceWith(select);
  if(["vModel","sharedModelId","vOffModel"].includes(id))makeEditable(select);
}
function keyField(id, label, role="key") {
  return `<div class="field"><label for="${id}" data-label="${role}">${label}</label>
    <div class="control"><input id="${id}" data-input="${role}" type="password" disabled readonly
      data-demo-key data-1p-ignore data-lpignore="true" autocomplete="off" spellcheck="false">
      <button type="button" class="reveal" disabled tabindex="-1" aria-label="${t("仅正式版可用","Installed app only")}">${icon("eye")}</button>
    </div></div>`;
}
function markKeys() {
  const placeholder=t("仅正式版可用","Installed app only");
  for(const input of document.querySelectorAll("[data-demo-key]")) {
    input.placeholder = placeholder;
    input.disabled = true;
    input.readOnly = true;
    input.title=t("预览不接收任何密钥","The preview accepts no keys");
  }
  for (const button of document.querySelectorAll(".reveal")) {
    button.disabled=true;
    button.setAttribute("aria-label",placeholder);
  }
  document.querySelector('[data-i18n="key_note"]').textContent=live()
    ? t("正式版中，上方填写待测接口密钥，此处填写官方直连密钥。", "In the app, enter the target key above and the provider key here.")
    : t("使用指纹库只需待测接口密钥。", "Library checks need only the target key.");
}
function presetsHTML() {
  return options(state.presets.map(p=>[p.id,t(p.label_zh,p.label_en)]));
}
function address(input,base) {
  const box=document.createElement("div");
  box.className="base-control";
  const field=input.closest(".field");
  field.classList.add("address-field");
  const host=input.parentElement.classList.contains("control") ? input.parentElement : input;
  host.replaceWith(box);
  input.className="base-input";
  input.autocomplete="off";
  input.spellcheck=false;
  input.maxLength=1024;
  input.value=base;
  input.defaultValue=base;
  input.placeholder="https://";
  box.append(input);
  box.insertAdjacentHTML("beforeend",`<select class="base-presets" data-for="${input.id}">
    <option value="" disabled selected></option>${options(bases.map(b=>[b,b]))}</select>`);
  const message=document.createElement("small");
  message.className="base-error";
  message.id=input.id+"-error";
  input.setAttribute("aria-describedby",message.id);
  message.setAttribute("role","status");
  message.hidden=true;
  field.append(message);
}
function localizeBases() {
  document.querySelectorAll(".base-presets").forEach(picker=>{
    picker.options[0].textContent=t("预设","Presets");
    picker.setAttribute('aria-label',t("选择预设地址","Choose preset URL"));
  });
}
function route(base,protocol,model) {
  if (!base || !model) return "";
  const mode=protocol==="openai_compat" ? (model.startsWith("gpt-") ? "responses":"chat_completions") : protocol;
  const paths = {responses:"/v1/responses",chat_completions:"/v1/chat/completions",
    anthropic:"/v1/messages",gemini:`/v1beta/models/${lookup(model)?model:"{model}"}:generateContent`};
  return base+paths[mode];
}
function selectPreset(picker) {
  const input=$(picker.dataset.for);
  if (!bases.includes(picker.value)) return;
  const previous=normalizeBase(input.value);
  if (input.closest("#endpointRows")) {
    const other=[...document.querySelectorAll("#endpointRows .base-input")].find(
      el=>el!==input && normalizeBase(el.value)===picker.value);
    if (other && previous) other.value=previous;
  }
  input.value=picker.value;
  picker.value="";
  input.focus({preventScroll:true});
}
function scenarioSelect(id, label) {
  return `<label class="field">${escapeHtml(label)}<select data-scenario="${id}">${options(outcomes().map((v,i)=>[i,v]))}</select></label>`;
}
function targetRows() {
  const kind=layout();
  return (kind==="single"?[null]:rowsOf(kind)).map((row,index)=>{
    const multi=kind==="models", separate=kind==="endpoints";
    const input=separate?field(row,"url"):$("vBaseUrl");
    const model=multi?field(row,"model").value:value(separate?"sharedModelId":"vModel");
    const protocol=row?field(row,"protocol").value:value("vProvider");
    const base=normalizeBase(input.value);
    const preset=multi?field(row,"preset").value:value("vOffPreset");
    const reference=(multi?field(row,"ref").value:value("vOffModel")) || model;
    const mode=live() && preset==="openai" ? value(multi?"batchMode":"vOffApiMode") : null;
    return {row, input, base, model, protocol, reference, preset, mode,
      url:route(base,protocol==="openai_compat" && targetFields.aliasReference(model,reference,protocol) &&
          !/\/chat\/completions\/*$/i.test(input.value)?"responses":protocol,model),id:row?.dataset.serial || "single",index};
  });
}
function validateAddress(input, used=new Set()) {
  const value=normalizeBase(input.value);
  const problem=!value ? t("输入不含账号、密钥或查询参数的 HTTP(S) 地址。","Enter an HTTP(S) URL without credentials or query parameters.")
    : used.has(value) ? t("地址重复，请使用不同的地址。","Use a different address for each row.") : "";
  const error=$(input.id+"-error");
  error.hidden=!problem;
  error.textContent=problem;
  input.setAttribute("aria-invalid",String(!!problem));
  input.setCustomValidity(problem);
  return !problem;
}
function validateTargets() {
  const used=new Set(),inputs=new Set();
  let valid=true;
  for (const item of targetRows()) {
    const safeID=v=>/^[a-zA-Z0-9_.:/-]{1,150}$/.test(v) && !/^(sk-|ghp_|AIza|github_pat_)/i.test(v);
    if(!safeID(item.model) || !safeID(item.reference))valid=false;
    if($("vRepeatCheck").checked && (!lookup(item.reference) || providerOf(item.reference)==="anthropic" ||
        item.protocol==="anthropic" || (item.protocol==="gemini" && providerOf(item.reference)!=="gemini"))) valid=false;
    if($("vDirectCheck").checked && (targetFields.directRoute(item.reference,item.input.value)?.conflict || !lookup(item.reference) ||
       ![native(item.reference),...(providerOf(item.reference)==="openai"?["openai_compat"]:[])].includes(item.protocol)))valid=false;
    if (!inputs.has(item.input)) {
      if (!validateAddress(item.input,used)) valid=false;
      used.add(item.base);
      inputs.add(item.input);
    }
    const line=item.row?.querySelector(".route-line") || $("singlePath");
    line.innerHTML=`<span>POST</span><code>${escapeHtml(item.url||"—")}</code>`;
  }
  $("singlePath").hidden=isBatch();
  $("verifySubmitBtn").disabled=busy || !valid;
  return valid;
}
function add(kind) {
  const multiple=kind==="models";
  const row=document.createElement("div");
  const id=`target${++serial}-`;
  row.dataset.serial=String(serial);
  row.className="target-row";
  const items=rowsOf(kind);
  const ids=items.map(r=>field(r,"model")?.value);
  const next=[...leaders(),...available()].find(m=>!ids.includes(m.id));
  if (multiple && !next) return;
  row.innerHTML=`<div class="target-row-title"><span></span>
    <button type="button" class="quiet-btn" data-remove>${icon("trash")}</button></div>
    <div class="field-grid">
      ${multiple
        ? `<div class="field"><label for="${id}model" data-label="model"></label><select id="${id}model" data-input="model">${modelOptions()}</select></div>`
        : `<div class="field"><label for="${id}url" data-label="url"></label><input type="url" id="${id}url" data-input="url" required></div>`+keyField(id+"key","")}
      ${selectField(id+"protocol","protocol","","vProvider")}
      ${multiple ? `<div class="field"><label for="${id}ref" data-label="ref"></label><select id="${id}ref" data-input="ref">${modelOptions(true)}</select></div>`+
       selectField(id+"preset","preset","","vOffPreset") : ""}
    </div><div class="route-line"></div>`;
  if (multiple) {
    makeEditable(field(row,"model"));makeEditable(field(row,"ref"));
    field(row,"model").value=next.id;
    field(row,"model").dataset.previous=next.id;
    field(row,"preset").value=providerOf(next.id);
  } else {
    const selected=items.map(r=>normalizeBase(field(r,"url").value));
    address(field(row,"url"),items.length<2 ? bases.find(b=>!selected.includes(b))||"" : "");
  }
  field(row,"protocol").value=native(multiple?next.id:value("sharedModelId"));
  $(multiple?"modelRows":"endpointRows").append(row);
  return row;
}
function modelChanged(input) {
  const model=input.value;
  if(!lookup(model))return;
  if(input.id==="vModel" || input.id==="sharedModelId") {
    if (input.id==="vModel") $("vProvider").value=native(model);
    else rowsOf("endpoints").forEach(r=>field(r,"protocol").value=native(model));
    if(!value("vOffModel"))$("vOffPreset").value=providerOf(model);
  } else if(input.id==="vOffModel") {
    $("vOffPreset").value=providerOf(model||value("vModel"));
  } else if(input.dataset.input==="model") {
    const row=input.closest(".target-row");
    const other=rowsOf("models").find(r=>r!==row && field(r,"model").value===model);
    if (other) {
      field(other,"model").value=input.dataset.previous;
      field(other,"model").dataset.previous=input.dataset.previous;
      field(other,"protocol").value=native(input.dataset.previous);
      field(other,"preset").value=providerOf(input.dataset.previous);
      field(other,"ref").value="";
    }
    input.dataset.previous=model;
    field(row,"protocol").value=native(model);
    if(!field(row,"ref").value)field(row,"preset").value=providerOf(model);
  } else if(input.dataset.input==="ref") {
    const row=input.closest(".target-row");
    field(row,"preset").value=providerOf(model||field(row,"model").value);
  }
}
function syncForm() {
  const values=new Map([...document.querySelectorAll("[data-scenario]")].map(el=>[el.dataset.scenario,el.value]));
  refresh();
  markKeys();
  localizeBases();
  $("pairedExampleLine").hidden=live() || value("vDepth")!=="standard" || library!==3 ||
    $("vMatchSettings").checked || $("vDirectCheck").checked || $("vRepeatCheck").checked;
  if (layout()==="models") $("addTarget").disabled=rowsOf("models").length>=size();
  $("scenarioRows").innerHTML=targetRows().map(({id,index,model})=>
    scenarioSelect(id,layout()==="endpoints"?`API ${index+1}`:model)).join("");
  document.querySelectorAll("[data-scenario]").forEach(el=>el.value=values.get(el.dataset.scenario)||"0");
  validateTargets();
}

function saveFile(name, payload, format="json") {
  const file = new Blob([format==="json" ? JSON.stringify(payload,null,2):payload],{
    type:format==="json"?"application/json":"text/markdown;charset=utf-8"
  });
  const url=URL.createObjectURL(file);
  const link=document.createElement("a");
  link.download=`verityprobe-simulation-${name}.${format}`;
  link.href=url;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function exportReport(r,format) {
  if (format==="md") {
    saveFile("report",`# VerityProbe · ${t("模拟报告","Simulation")}\n\n${r.claimed_model}\n\n${describeSample(r)}\n\n${t("真实请求 0 次","0 real requests")}\n`,"md");
  } else saveFile("report",r);
}
function sample(item, signal, identify=false) {
  const example=signals[signal];
  const direct=!identify && !live() && library===3 && $("vDirectCheck").checked;
  const depth=value(identify?"iDepth":"vDepth");
  const provider=lookup(item.model);
  const report={
    simulation:true,real_requests:0,signal,mode:identify?"identify":"demo",
    report_id:`sample-${++runNumber}`,created_at:new Date().toISOString(),
    claimed_model:item.model,target_base_url:item.base,simulated_request_url:item.url,
    protocol:item.protocol,depth,verdict:identify?"INCONCLUSIVE":verdicts[signal],
    reference_info:identify?{library_version:library}:{
      model_id:item.reference,
      ...(live()?{official_preset:item.preset,official_mode:item.mode}:
        {library_version:library,matched_settings:direct || $("vMatchSettings").checked,
          ...(direct ? {direct_check:{long_limit:1024},sampling_mismatch:false,
            answer_review:signal===2?{status:"retest",reason:"outside_reference_group",same_samples:true,
              uses_billing_counts:false,changes_verdict:false,corroboration:"supported"}:undefined}: {})}),
    },
    similarity_status:example.sim==null?"insufficient_data":"measured",
    composite_similarity:example.sim==null?null:example.sim/100,
    duration_s:example.seconds,
    probe_stats:{total_calls:probeCounts[depth]*(identify||!live()?1:2),duration_s:example.seconds},
    layers:["single_token","tokenizer","stylometry","hard_probes"].map((name,i)=>{
      const score=example.layers[i];
      return {name,available:score!=null,score:(score||0)/100,status:score==null?"skipped":score<50?"fail":score<80?"warn":"pass",
        summary_zh:"预设模拟分数，仅展示报告格式。",summary_en:"Simulated score for the report walkthrough."};
    }),
  };
  if(direct && signal===1){
    report.reference_info.retest_omissions={checks:153,lead_changes:2,claim_comparison_changes:1,
      claim_nearest:false,same_samples:true};
  }
  if(!identify && !live() && !direct && depth==="standard" && library===3 &&
     !report.reference_info.matched_settings && signal===3 && lookup(item.reference) &&
     ["openai","gemini"].includes(providerOf(item.reference))) {
    report.similarity_status="sampling_mismatch";
    report.reference_info.sampling_mismatch=true;
    if($("vRepeatCheck").checked){
      if ($("vReviewOneMissing").checked) {
        report.verdict="INCONCLUSIVE";
        report.confidence=0;
        report.composite_similarity=null;
        report.reference_info.repeat_check={reason:"partial_retest",review_one_missing:true,
          missing_round:1,omitted_probe:"animal_en",extra_calls:193,limit:193,
          paired_answers:170,retained_prompts:17,original_verdict:"INCONCLUSIVE",triggered:false};
        report.probe_stats.short_rejections={animal_en:{multiple_words:1}};
        report.probe_stats.repeat_usage={total_calls:193};
        report.probe_stats.total_calls+=193;
        return report;
      }
      const trigger=$("repeatAgrees").checked;
      report.verdict=trigger?"FAKE_SPOOFED":"INCONCLUSIVE";
      report.reference_info.repeat_check={reason:trigger?"replicated":"margin",extra_calls:193,limit:193,original_verdict:"INCONCLUSIVE",triggered:trigger};
      report.probe_stats.total_calls+=193;
      return report;
    }
    const paired=$("pairedExample").checked;
    report.reference_info.settings_review={reason:paired?"priority":"unconfirmed",corroboration:paired?"supported":"no_support",
      protocol:providerOf(item.reference)==="openai"?"responses":"generateContent",same_samples:true,changes_verdict:false};
  }
  if (identify) {
    const limited=$("iPair").checked;
    const pool=available().filter(m=>!limited || (m.vendor===provider.vendor && m.since===1));
    report.closest_models=[...pool].sort((a,b)=>Number(b.id===item.model)-Number(a.id===item.model)).slice(0,3)
      .map((m,i)=>({model_id:m.id,composite_similarity:[.91,.83,.78][i]}));
    report.composite_similarity=.91;
    report.identification={level:"unknown",compared_models:pool.length};
  }
  return report;
}
function clearPanel(id) {
  activeReports.delete(id);
  $(id).replaceChildren();
  $(id).classList.add("hidden");
}
function clearResults() {
  if (busy) return;
  clearPanel("reportContainer");
  lastBatch=[];
  $("comparison").hidden=true;
}
function updateHistory() {
  renderHistoryTable();
  const en=state.lang==="en";
  if (en) {
    const titles=["Time","Claim","Endpoint","Mode","Result","Family","Similarity","Duration","Actions"];
    $("historyTableWrap").querySelectorAll("th").forEach((n,i)=>n.textContent=titles[i]);
    $("historyTableWrap").querySelectorAll("[data-view-hist]").forEach(b=>b.textContent="View");
    $("historyTableWrap").querySelectorAll("[data-del-hist]").forEach(b=>b.textContent="Delete");
  }
}
function compare() {
  if (!lastBatch.length) return;
  const headings=t(["模型 / 地址","核验结果","相似度","耗时","探针调用","报告"],
    ["Model / endpoint","Verdict","Similarity","Duration","Probes","Report"]);
  $("batchCount").textContent=t("已结束 ","Finished ")+lastBatch.filter(x=>x.done===100).length+" / "+lastBatch.length;
  $("exportSummary").disabled=busy;
  $("comparison").hidden=false;
  const content=lastBatch.map(({report:r,done},i)=>{
    const ready=done===100;
    const cells=[
      `<strong>${escapeHtml(r.claimed_model)}</strong><small>${escapeHtml(r.target_base_url)}</small>`,
      ready?verdictBadgeShort(r.verdict)+exampleControls(r,true)+`<small>${reason(r)}</small>`:
        done?`<progress value="${done}" max="100"></progress> ${done}%`:t("等待执行","Queued"),
      ready?similarityLabel(r):"—",ready?r.duration_s+"s":"—",r.probe_stats.total_calls,
      ready?`<button type="button" class="quiet-btn" data-detail="${i}">${t("查看详情","View")}</button>`:"—"
    ];
    return `<tr>${cells.map((v,k)=>`<td ${k?'data-title="'+headings[k]+'"':""}>${v}</td>`).join("")}</tr>`;
  });
  $("compareTable").innerHTML=`<table><thead><tr>${headings.map(v=>`<th>${v}</th>`).join("")}</tr></thead><tbody>${content.join("")}</tbody></table>`;
}
function simulate(reports,identify=false) {
  if (busy || !reports.length) return;
  clearResults();
  const single=reports.length===1;
  const prefix=identify?"identify":"verify";
  const id=identify?"identifyReportContainer":"reportContainer";
  clearPanel(id);
  busy=true;
  $("verificationSetup").disabled=true;
  $("identifySubmitBtn").disabled=true;
  estimate();
  const jobs=reports.map(report=>({report,done:0}));
  if (single) {
    $(prefix+"Progress").classList.remove("hidden");
    $(prefix+"ProgressText").textContent=t("正在模拟，无真实请求","Simulation only. No provider calls.");
    $(prefix+"ScannerSub").textContent=reports[0].claimed_model+" · "+t("模拟演示","Simulation");
    setGaugeProgress(prefix,0,0,reports[0].probe_stats.total_calls,"preflight");
  } else {
    lastBatch=jobs;
    compare();
    $("comparison").scrollIntoView({block:"start"});
  }
  const start=performance.now();
  const tick=setInterval(()=>{
    for(const job of jobs.filter(j=>j.done<100).slice(0,Number(value("parallel"))||1)) {
      job.done=Math.min(job.done+20,100);
    }
    if(single) {
      const ratio=jobs[0].done/100, total=reports[0].probe_stats.total_calls;
      setGaugeProgress(prefix,ratio,Math.round(total*ratio),total,STAGE_ORDER[Math.min(4,Math.floor(ratio*5))]);
      $(prefix+"Elapsed").textContent=formatElapsed(performance.now()-start);
    } else compare();
    if (jobs.some(j=>j.done<100)) return;
    clearInterval(tick);
    busy=false;
    $("verificationSetup").disabled=false;
    $("identifySubmitBtn").disabled=false;
    syncForm();
    state.history=[...reports,...state.history].slice(0,60);
    updateHistory();
    if (single) {
      $(prefix+"Progress").classList.add("hidden");
      renderReport(reports[0],id,null,$(id).closest(".tab-panel").classList.contains("active"));
    } else compare();
  },140);
}
let libraryAudit=null, auditPending=false, auditFailed=false, auditedSet="";
function renderLibraryAudit() {
  const button = document.getElementById("auditLibraryBtn");
  const box = document.getElementById("libraryAudit");
  if (!button || !box) return;
  const zh = state.lang === "zh";
  button.disabled = auditPending;
  button.textContent = auditPending ? (zh ? "自检中…" : "Checking…")
    : (zh ? "指纹库自检" : "Check library");
  const report = libraryAudit;
  if (!report) {
    box.textContent = auditFailed
      ? (zh ? "自检未完成，请稍后重试。" : "Check incomplete. Try again later.")
      : (zh ? "本页使用虚构统计展示隐藏型号或家族后的自检结果，不会读取任何指纹。"
            : "This walkthrough uses simulated statistics only. It reads no fingerprints.");
    return;
  }
  const notes = [];
  if (report.excluded_conflicts) notes.push(zh
    ? `已排除 ${report.excluded_conflicts} 个跨家族同名 ID，请核对标签。`
    : `Excluded ${report.excluded_conflicts} IDs shared across families. Check their labels.`);
  if (report.unknown_settings) notes.push(zh
    ? `${report.unknown_settings} 个型号缺少完整采样设置，结果需复核。`
    : `${report.unknown_settings} models lack complete sampling settings. Review these results.`);
  if (!report.models) {
    notes.push(zh ? "暂无可用的真实指纹，请先录入不同家族的参考。" : "No usable references. Enroll models from different families first.");
    box.textContent = notes.join(" ");
    return;
  }
  const fields = ["without_id", "without_family"];
  const hidden = zh ? ["隐藏型号", "隐藏家族"] : ["Hide ID", "Hide family"];
  const heading = labels => labels.map(x => `<th scope="col">${escapeHtml(x)}</th>`).join("");
  const summary = fields.map((field, i) => {
    const s = report[field];
    const cells = [hidden[i], s.tested, s.insufficient, s.tested ? s.wrong_families : "—",
      s.id_compared, s.id_compared ? s.wrong_ids : "—"];
    return `<tr>${cells.map(c => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`;
  }).join("");
  const risk = r => r.status === "wrong_id" || r.status === "wrong_family";
  const flagged = row => fields.some(f => risk(row[f]));
  const rows = [...report.rows].sort((a,b) => Number(flagged(b)) - Number(flagged(a)));
  const result = r => {
    if (risk(r)) {
      const label = escapeHtml(r.called_id || r.called_family);
      return `<strong class="chip chip-warn">${zh ? "误认" : "Mistaken for"} ${label}</strong>`;
    }
    if (r.status === "family_only") return zh ? "仅原家族" : "Original family only";
    if (r.status === "abstained") return zh ? "未归因" : "No attribution";
    return zh ? "证据不足" : "Insufficient data";
  };
  const stats = zh
    ? ["模拟场景", "可测", "证据不足", "误认家族", "可比型号", "误认型号"]
    : ["Scenario", "Tested", "Insufficient", "Wrong family", "ID comparisons", "Wrong ID"];
  const title = zh ? `${report.models} 个型号 · ${report.families} 个家族 · 模拟结果`
    : `${report.models} models · ${report.families} families · Simulated`;
  notes.push(zh
    ? "隐藏后需保留两个可比家族。区分型号还需同族对照和至少 100 对短答。— 表示无法评估。自检仅复现库内混淆，不能推算线上准确率。"
    : "Two comparable families must remain. ID comparisons also need a sibling and at least 100 paired replies. A dash means untested. These checks cannot estimate live accuracy.");
  box.innerHTML = `
    <p>${escapeHtml(title)}</p>
    <div class="table-wrap"><table><thead><tr>${heading(stats)}</tr></thead><tbody>${summary}</tbody></table></div>
    <p class="card-hint">${escapeHtml(notes.join(" "))}</p>
    <details ${rows.some(flagged) ? "open" : ""}>
      <summary>${zh ? "逐项结果" : "Individual results"}</summary>
      <div class="table-wrap"><table><thead><tr>${heading([zh ? "原型号" : "Original ID", ...hidden])}</tr></thead>
      <tbody>${rows.map(row => `<tr><td>${escapeHtml(row.model_id)}</td>${fields.map(f => `<td>${result(row[f])}</td>`).join("")}</tr>`).join("")}</tbody>
      </table></div>
    </details>`;
}


function simulateAudit(){
  const entries=available(), n=entries.length;
  const item=status=>({status,called_id:null,called_family:"unknown"});
  libraryAudit={
    models:n,families:3,unknown_settings:0,excluded_conflicts:0,
    without_id:{tested:n,insufficient:0,wrong_families:0,id_compared:0,wrong_ids:0},
    without_family:{tested:0,insufficient:n,wrong_families:0,id_compared:0,wrong_ids:0},
    rows:entries.map((m,i)=>({model_id:m.id,without_id:item(i%2?"family_only":"abstained"),without_family:item("insufficient")}))
  };
  renderLibraryAudit();
}
function updateLibrary() {
  const signature=JSON.stringify([library,[...personal.keys()]]);
  if(signature!==auditedSet)libraryAudit=null;
  auditedSet=signature;
  renderLibraryAudit();
  const all=available();
  state.profiles=all.map(m=>({
    model_id:m.id, profile_id:m.id, provider:providerOf(m.id), family:["openai","anthropic","google"][m.protocol],
    depth:"standard",distributed:true,library_version:library,pair_reference:m.since===1,
    health:{tasks:{limited:library===1 && m.id.includes("opus")}},
  }));
  for (const m of personal.values()) state.profiles.push({...m,distributed:false,source:"user"});
  $("libraryPanel").hidden=false;
  $("libraryTitle").textContent=t("官方直连参考库","Direct reference library")+" · v"+library;
  $("libraryNote").textContent=t(`${all.length} 个公开型号 · 模拟预览 · 版本切换仅影响本页`,
    `${all.length} public models · Simulated version switching for this page only`);
  const back=document.querySelector("[data-library=rollback]");
  back.hidden=library===1;
  back.textContent=t("回退至 v","Roll back to v")+(library-1);
  const latest=document.querySelector("[data-library=update]");
  latest.textContent=library===3?t("检查更新","Check for updates"):t("恢复本机最新版","Use latest local release");
  $("libraryAuto").textContent=updating?t("暂停自动更新","Pause updates"):t("恢复自动更新","Resume updates");
  const headings=t(["模型 ID","家族","深度","探针数","基准覆盖","来源","操作"],["Model ID","Family","Depth","Prompts","Coverage","Source","Action"]);
  const entries=state.profiles.map(p=>{
    const m=lookup(p.model_id);
    const cells=[`<code>${m.id}</code>`,m.vendor,p.depth,p.depth==="quick"?6:p.depth==="deep"?24:18,
      p.health?.tasks.limited?t("仅筛查","Screen only"):t("模拟","Demo"),
      p.distributed?t("公开目录","Catalog"):t("个人模拟","Sample"),
      `<button class="btn btn-secondary btn-sm" data-inspect="${m.index}">${t("模拟核验","Try model")}</button>`+
      (p.distributed?"":` <button class="btn btn-danger btn-sm" data-remove-example="${m.index}">${t("删除","Delete")}</button>`)];
    return `<tr>${cells.map(c=>`<td>${c}</td>`).join("")}</tr>`;
  });
  $("profilesTableWrap").innerHTML=`<table><thead><tr>${headings.map(s=>`<th>${s}</th>`).join("")}</tr></thead><tbody>${entries.join("")}</tbody></table>`;
  replaceOptions($("iModel"),modelOptions());
  document.querySelectorAll(".model-entry").forEach(refreshPicker);
  replaceOptions($("eModel"),modelOptions(false,byProvider(value("ePreset"))));
  syncPairHint();
  renderContrastProfiles();
}
function changeLibrary(next) {
  if (busy) return;
  if (library!==next) {
    library=next;
    reset();
    updateLibrary();
    modelChanged($("vModel"));
    $("iProvider").value=native(value("iModel"));
    clearPlanResult();
    plan.items.forEach(item=>{
      if (!byProvider(item.provider).some(x=>x.id===item.model)) item.model=byProvider(item.provider)[0].id;
    });
    renderPlanRows();
    syncForm();
  }
  $("libraryMessage").textContent=t("模拟操作已完成","Simulation complete");
}
function enroll(id,depth) {
  const m=lookup(id);
  if(!m) return;
  personal.set(m.index,{model_id:id,profile_id:"sample-"+m.index,provider:providerOf(id),family:["openai","anthropic","google"][m.protocol],depth});
  updateLibrary();
  syncForm();
}
function previewPlan() {
  const body=planPayload();
  clearPlanResult();
  const box=$("planResult");
  let requests=0, probes=0, unknown=0, total=0, prefix=0;
  const seen=new Set();
  const rows=[];
  for(const item of body.models) {
    const m=lookup(item.model);
    if (!m || providerOf(item.model)!==item.provider || seen.has(item.model) ||
      (item.input_per_million===null)!==(item.output_per_million===null)) {
      box.hidden=false;
      box.textContent=t("请检查型号、重复项及成对单价。","Check model selection, duplicate entries and paired rates.");
      return;
    }
    seen.add(m.id);
    const [count,input,output]=unitBudgets[m.index][item.depth];
    const cost=item.input_per_million===null?null:(input*Number(item.input_per_million)+output*Number(item.output_per_million))/1e6;
    if(cost===null)unknown++; else total+=cost;
    probes+=count;requests+=count+2;
    if((body.request_budget===null||requests<=body.request_budget) && (body.budget===null||(!unknown&&total<=Number(body.budget))))prefix++;
    rows.push({...item,probes:count,requests:count+2,scenario_cost:cost,refresh:personal.has(m.index)});
  }
  const over=(body.request_budget!==null&&requests>body.request_budget)||(body.budget!==null&&total>Number(body.budget));
  plan.result={rows,probes,requests,families:new Set(rows.map(r=>r.provider)).size,currency:body.currency,
    scenario_cost:unknown?null:total,budget_status:body.budget===null&&body.request_budget===null?"not_set":over?"over":unknown&&body.budget!==null?"unknown":"within",covered_prefix:prefix};
  plan.download=body;
  renderPlanResult();
  $("planDownload").disabled=false;
  $("batchReview").disabled=false;
}

let batchTimer=0, completed=0;
function stopBatch() {
  clearInterval(batchTimer);batchTimer=0;
  $("batchPause").disabled=true;
  $("batchStart").disabled=!plan.result || completed>=plan.result.rows.length;
}
function showBatch() {
  const rows=plan.result.rows;
  $("batchDetails").hidden=false;
  $("batchStatus").textContent=t("模拟采集","Simulated enrollment")+` · ${completed} / ${rows.length}`;
  $("batchProgress").max=rows.length;
  $("batchProgress").value=completed;
  $("batchModels").innerHTML=`<table><tbody>${rows.map((x,i)=>`<tr><td>${escapeHtml(x.model)}</td>
    <td>${i<completed?t("已模拟","Completed"):t("等待","Waiting")}</td></tr>`).join("")}</tbody></table>`;
  $("batchPause").disabled=!batchTimer;
  $("batchStart").disabled=!!batchTimer || completed>=rows.length;
}
function changeTab(name) {
  document.querySelectorAll(".tab-btn").forEach(button=>{
    const on=name===button.dataset.tab;
    button.classList.toggle("active",on);
    button.setAttribute("aria-pressed",String(on));
  });
  document.querySelectorAll(".tab-panel").forEach(p=>p.classList.toggle("active",p.id==="tab-"+name));
  if(name==="history") updateHistory();
  if(name==="registry") updateLibrary();
}
function depthOptions() {
  const depth=document.querySelector("[name=depthPick]:checked").value;
  $("vDepth").value=depth;
  renderContrastProfiles();
  for (const key of ["Focus","Split","Enrollment","Burst","Pool"]) {
    const unavailable=depth==="quick" || (key==="Focus"&&depth!=="standard") || (key==="Pool"&&!$("vEnrollment").checked);
    $("v"+key+"Option").classList.toggle("hidden",unavailable);
    const input=$("v"+(key==="Split"?"SplitDelay":key));
    input.disabled=unavailable;
    if (unavailable) {
      if(key==="Split") input.value="0"; else input.checked=false;
    }
  }
}
function syncIdentify() {
  const d=value("iDepth");
  const enabled=d==="standard"&&value("iProvider")!=="chat_completions";
  if (!enabled) $("iPair").checked=false;
  $("iPairOption").hidden=!enabled;
  $("iRecheckOption").hidden=d==="quick"||$("iPair").checked;
  if ($("iRecheckOption").hidden) $("iRecheck").checked=false;
  syncPairHint();
}
function reset() {
  if(busy)return;
  $("verifyForm").reset();
  for (const id of ["modelRows","endpointRows","providerKeys","scenarioRows"]) $(id).replaceChildren();
  $("verifyError").classList.add("hidden");
  $("verifyForm").querySelectorAll("details").forEach(el=>el.open=false);
  $("vModel").value=$("sharedModelId").value=available()[0].id;
  $("vOffModel").value="";
  $("vOffPreset").value=providerOf(value("vModel"));
  $("vProvider").value=native(value("vModel"));
  stopSetting=2;
  $("offlineLab").innerHTML=lab();
  clearResults();
  depthOptions();syncForm();
}
function language() {
  document.documentElement.lang=t("zh-CN","en");
  document.querySelectorAll("[data-i18n]").forEach(el=>{
    const text=I18N[state.lang][el.dataset.i18n];
    if(text)el.textContent=text;
  });
  $("serviceHealth").textContent=t("模拟预览","Demo")+" · "+version;
  $("langToggle").textContent=t("EN","中文");
  $("providerCards").innerHTML=state.presets.map(p=>`<div class="provider-card">
    <div class="provider-card-head"><strong>${escapeHtml(t(p.label_zh,p.label_en))}</strong>
      <span class="status-chip chip-skipped">${t("模拟预览","Demo")}</span></div>
    <div class="card-hint">${byProvider(p.id).slice(0,2).map(x=>x.id).join(", ")}</div>
    <div class="provider-key-row">
      <input id="key-input-${p.id}" aria-label="${p.id} API Key" type="password" disabled readonly data-demo-key data-1p-ignore data-lpignore="true" autocomplete="off">
      <button type="button" class="btn btn-secondary btn-sm" disabled>${t("保存","Save")}</button>
    </div></div>`).join("");
  for(const id of ["vOffPreset","ePreset"]) replaceOptions($(id),presetsHTML());
  for(const id of ["vProvider","iProvider"]) {
    $(id).querySelector('[value="anthropic"]').textContent=t("Claude 原生","Claude Messages");
    $(id).querySelector('[value="gemini"]').textContent=t("Gemini 原生","Gemini native");
  }
  for(const id of ["eDepth","iDepth"]) {
    [...$(id).options].forEach((o,i)=>o.textContent=depths()[i]+" · "+levels[i]+t(" 次探针"," probes"));
  }
  $("fetchModelsBtn").textContent=t("查看官方型号目录","View model catalog");
  $("enrollSubmitBtn").textContent=t("模拟采集指纹","Simulate enrollment");
  $("identifySubmitBtn").textContent=t("模拟比较候选模型","Simulate attribution");
  $("refreshProfilesBtn").textContent=t("刷新列表","Refresh");
  $("refreshHistoryBtn").textContent=t("刷新","Refresh");
  $("clearHistoryBtn").textContent=t("清空历史","Clear history");
  $("iBaseUrl").closest(".field").querySelector("label").textContent=I18N[state.lang].url;
  document.querySelector('label[for="iModel"]').textContent=t("模型参数名","Model ID");
  document.querySelector('label[for="iDepth"]').textContent=t("扫描深度","Depth");
  const filters=t(["全部","未见明显差异","建议复测","疑似换模","证据不足"],["All","Consistent","Retest","Possible substitution","Inconclusive"]);
  document.querySelectorAll("[data-hfilter]").forEach((b,i)=>b.textContent=filters[i]);
  document.querySelector(".toggle-demo-chk span").textContent=t("隐藏模拟演示","Hide demos");
  document.querySelector(".history-chart-head span").textContent=t("模拟相似度趋势","Simulated similarity trend");
  document.querySelector(".chart-legend").hidden=state.lang==="en";
  $("offlineLab").innerHTML=lab();
  syncOfficialModes();updateLibrary();depthOptions();syncForm();syncIdentify();
  renderPlanRows();renderPlanResult();
  if (!$("batchDetails").hidden && plan.result) showBatch();
  updateHistory();compare();
  for (const [id,r] of activeReports)renderReport(r,id,null,false);
}
function init() {
  $("auditLibraryBtn").onclick=simulateAudit;
  // Avoid moving the shortcut between pointer down and up on an edited model.
  $("applyDirectSetup").addEventListener("mousedown",event=>{
    if(event.button===0)event.preventDefault();
  });
    $("applyDirectSetup").onclick = () => {
      const plan = directPlan();
      if (busy || !plan || plan.conflicts.length) return;
      for (const [select, protocol] of plan.changes) select.value = protocol;
      $("vDirectCheck").checked = true;
      $("vDirectCheck").dispatchEvent(new Event("change", { bubbles: true }));
      $("vDirectCheck").focus({ preventScroll: true });
    };

  for(const id of ["vModel","sharedModelId","vOffModel","eModel","iModel"])modelControl(id,id==="vOffModel");
  for(const id of ["vBaseUrl","iBaseUrl"])address($(id),bases[0]);
  $("vProvider").value="responses";
  $("iProvider").value="responses";
  $("vOffPreset").innerHTML=$("ePreset").innerHTML=presetsHTML();
  state.nativeUsage={anthropic:false,gemini:false};
  artwork();
  setupEnrollmentPlan();
  language();
  for(const form of document.forms)form.setAttribute("autocomplete","off");
  document.querySelectorAll("[data-tab]").forEach(btn=>btn.onclick=()=>changeTab(btn.dataset.tab));
  $("langToggle").onclick=()=>{state.lang=t("en","zh");language();};
  document.querySelectorAll("[data-open]").forEach(btn=>btn.onclick=()=>$(btn.dataset.open).showModal());
  for(const dialog of document.querySelectorAll("dialog")){
    dialog.querySelector("[data-close]").onclick=()=>dialog.close();
    dialog.addEventListener("click",e=>{if(e.target===dialog && !dialog.matches(":hover"))dialog.close();});
  }
  document.addEventListener("input",e=>{
    const input=e.target;
    if(input.matches(".model-entry")) {clearResults();syncForm();return;}
    if(!input.matches(".base-input"))return;
    if(input.id==="iBaseUrl")validateAddress(input);
    else {clearResults();estimate();validateTargets();}
  });
  document.addEventListener("change",e=>{
    const el=e.target;
    if (el.matches(".base-presets"))selectPreset(el);
    if (el.matches(".base-input") && !/\/(?:chat\/completions|responses|messages|completions|models\/[^/]+:generateContent)\/*$/i.test(el.value.trim()))
      el.value=normalizeBase(el.value)||el.value;
    if (el.closest("#identifyForm")) {
      if (el.id==="iModel")$("iProvider").value=native(el.value);
      validateAddress($("iBaseUrl"));syncIdentify();return;
    }
    if (el.id==="ePreset") {
      replaceOptions($("eModel"),modelOptions(false,byProvider(el.value)));
      syncOfficialModes();return;
    }
    if (!el.closest("#verifyForm") || busy)return;
    if(el.id==="stopSetting") {
      stopSetting=Number(el.value);
      $("offlineLab").innerHTML=lab();$("stopSetting").focus({preventScroll:true});return;
    }
    if (el.name==="layout") {
      const m=layout()==="endpoints"?value("sharedModelId"):value("vModel");
      $("vOffPreset").value=providerOf(m);$("vOffModel").value="";
    }
    if (el.id==="vRepeatCheck" && el.checked) $("examples").open=true;
    const checks=["vMatchSettings","vDirectCheck","vRepeatCheck"];
    if (el.checked && checks.includes(el.id))for(const id of checks)if(id!==el.id)$(id).checked=false;
    modelChanged(el);
    if(el.name==="depthPick" || el.id==="vEnrollment")depthOptions();
    clearResults();
    syncForm();
  });
  $("resetTargets").onclick=reset;
  $("addTarget").onclick=()=>{
    const row=add(layout());
    clearResults();syncForm();
    row?.querySelector("input:not(:disabled),select")?.focus();
  };
  $("verifyForm").addEventListener("click",e=>{
    const remove=e.target.closest("[data-remove]");
    if(remove && rowsOf(layout()).length>2) {
      remove.closest(".target-row").remove();
      clearResults();syncForm();
    }
  });
  $("verifyForm").onsubmit=e=>{
    e.preventDefault();
    if (!validateTargets() || busy) return;
    simulate(targetRows().map(row=>sample(row,Number(document.querySelector(`[data-scenario="${row.id}"]`).value))));
  };
  $("compareTable").onclick=e=>{
    const btn=e.target.closest("[data-detail]");
    if(btn)renderReport(lastBatch[Number(btn.dataset.detail)].report,"reportContainer",null);
  };
  $("exportSummary").onclick=()=>saveFile("summary",{
    simulation:true,version,real_requests:0,
    samples:lastBatch.map(({report:r})=>({
      simulation:true,model:r.claimed_model,endpoint:r.target_base_url,protocol:r.protocol,simulated_request_url:r.simulated_request_url,
      verdict:r.verdict,reason:reason(r),guidance:describeSample(r),
      repeat_check:r.reference_info.repeat_check,settings_review:r.reference_info.settings_review,
      answer_review:r.reference_info.answer_review,direct_check:r.reference_info.direct_check,
      short_rejections:shortRejections(r).result,retest_omissions:r.reference_info.retest_omissions,
      sample_library:r.reference_info.library_version?"V"+r.reference_info.library_version:null,
      example_similarity_percent:signals[r.signal].sim,estimated_probes:r.probe_stats.total_calls,
    }))});
  $("demoDialog").addEventListener("click",e=>{
    const btn=e.target.closest("[data-demo],#demoCompare");
    if(!btn)return;
    $("demoDialog").close();
    const scenarios={gpt_as_deepseek:2,claude_as_kimi:3,partial_spoof_25pct:1,genuine_gpt:0};
    const row=targetRows()[0];
    if(!row.base) {row.base=bases[0];row.url=route(row.base,row.protocol,row.model);}
    simulate((btn.id==="demoCompare"?[0,1,2,3]:[scenarios[btn.dataset.demo]]).map(n=>sample(row,n)));
  });
  $("libraryPanel").onclick=e=>{
    const btn=e.target.closest("button");
    if(!btn || busy)return;
    if(btn.id==="libraryAuto")updating=!updating;
    changeLibrary(btn.dataset.library==="rollback"?Math.max(1,library-1):btn.id==="libraryAuto"?library:3);
    updateLibrary();
  };
  $("profilesTableWrap").onclick=e=>{
    const btn=e.target.closest("button");
    if(!btn || busy)return;
    if(btn.hasAttribute("data-remove-example")) {
      personal.delete(Number(btn.dataset.removeExample));updateLibrary();syncForm();return;
    }
    const m=models[Number(btn.dataset.inspect)];
    if(m.since>library)changeLibrary(3);
    changeTab("verify");
    document.querySelector('[name="layout"][value="single"]').checked=true;
    document.querySelector('[name="vMode"][value="registry"]').checked=true;
    $("vModel").value=m.id;modelChanged($("vModel"));clearResults();syncForm();
    $("vModel").focus();
  };
  $("refreshProfilesBtn").onclick=updateLibrary;
  $("identifyForm").onsubmit=e=>{
    e.preventDefault();
    if(!validateAddress($("iBaseUrl")))return;
    const base=normalizeBase(value("iBaseUrl")),model=value("iModel"),protocol=value("iProvider");
    simulate([sample({model,base,protocol,url:route(base,protocol,model)},0,true)],true);
  };
  $("fetchModelsBtn").onclick=()=>{
    $("eModel").focus();
    $("enrollResult").classList.remove("hidden");
    $("enrollResult").textContent=byProvider(value("ePreset")).map(m=>m.id).join(" · ");
  };
  $("enrollForm").onsubmit=e=>{
    e.preventDefault();
    const id=value("eModel");
    enroll(id,value("eDepth"));
    $("enrollResult").classList.remove("hidden");
    $("enrollResult").textContent=t("已添加模拟指纹，刷新后清空。","Sample added until reload. ")+id;
  };
  $("batchReview").onclick=()=>{ if(!plan.result || batchTimer)return; showBatch(); };
  $("batchPause").onclick=stopBatch;
  $("batchStart").onclick=()=>{
    if(!plan.result || batchTimer)return;
    batchTimer=setInterval(()=>{
      const item=plan.result.rows[completed++];
      enroll(item.model,item.depth);
      if(completed===plan.result.rows.length)stopBatch();
      showBatch();
    },650);
    showBatch();
  };
  $("historyTableWrap").onclick=e=>{
    const btn=e.target.closest("button");
    if (!btn)return;
    const id=btn.dataset.viewHist||btn.dataset.delHist||btn.dataset.historyExport;
    const report=state.history.find(r=>r.report_id===id);
    if (!report)return;
    if(btn.hasAttribute("data-history-export"))exportReport(report,"md");
    else if(btn.hasAttribute("data-view-hist"))renderReport(report,"historyDetailContainer",null);
    else {
      state.history=state.history.filter(r=>r!==report);
      clearPanel("historyDetailContainer");updateHistory();
    }
  };
  $("clearHistoryBtn").onclick=()=>{state.history=[];clearPanel("historyDetailContainer");updateHistory();};
  $("refreshHistoryBtn").onclick=updateHistory;
  $("hideDemoHistory").onchange=e=>{state.hideDemoHistory=e.target.checked;updateHistory();};
  document.querySelectorAll("[data-hfilter]").forEach(btn=>btn.onclick=()=>{
    document.querySelectorAll("[data-hfilter]").forEach(b=>b.classList.toggle("active",b===btn));
    state.historyFilter=btn.dataset.hfilter;updateHistory();
  });
}
init();
})();
