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
const _stopwatchTimers = {};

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
    lbl_api_key: "中转站 API Key",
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
    lbl_api_key: "Relay API Key",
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

function applyLang() {
  const dict = I18N[state.lang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (dict[k]) el.textContent = dict[k];
  });
  document.getElementById("langToggle").textContent = state.lang === "zh" ? "EN" : "中文";
  renderProviderDropdowns();
  renderProviderCards();
  syncPairHint();
  renderProbeQuality();
  renderLibraryAudit();
  renderContrastProfiles();
  renderPlanResult();
  renderBatch();
  if (document.getElementById("tab-registry").classList.contains?.("active")) loadProfiles();
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
    b.setAttribute?.("aria-pressed", String(b.dataset.tab === tabName));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "registry") loadProfiles();
  if (tabName === "history") loadHistory();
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

function targetProtocol(selection) {
  if (selection === "responses" || selection === "chat_completions") {
    return {target_provider: "openai_compat", target_api_mode: selection};
  }
  return {target_provider: selection};
}

function syncOfficialModes() {
  for (const [preset, id] of [["vOffPreset", "vOffApiMode"], ["ePreset", "eApiMode"]]) {
    const enabled = document.getElementById(preset).value === "openai";
    document.getElementById(id + "Field")?.classList.toggle("hidden", !enabled);
    const mode = document.getElementById(id);
    if (mode) mode.disabled = !enabled;
  }
}

function officialMode(preset, id) {
  return preset === "openai" ? document.getElementById(id)?.value || "auto" : "auto";
}

function renderProviderDropdowns() {
  const vSel = document.getElementById("vOffPreset");
  const eSel = document.getElementById("ePreset");
  const prevV = vSel.value || "openai";
  const prevE = eSel.value || "openai";
  const opts = state.presets
    .map((p) => {
      const label = state.lang === "zh" ? p.label_zh : p.label_en;
      const mark = p.configured ? " ✓" : "";
      return `<option value="${escapeHtml(p.id)}">${escapeHtml(label + mark)}</option>`;
    })
    .join("");
  vSel.innerHTML = opts;
  eSel.innerHTML = opts;
  vSel.value = prevV;
  eSel.value = prevE;
  syncOfficialModes();
  renderPlanRows();
  if (typeof workbench !== "undefined") workbench.presets();
}

function renderProviderCards() {
  const wrap = document.getElementById("providerCards");
  if (state.server) {
    wrap.replaceChildren();
    return;
  }
  wrap.innerHTML = state.presets
    .map((p) => {
      const title = state.lang === "zh" ? p.label_zh : p.label_en;
      const statusChip = p.configured
        ? `<span class="status-chip chip-pass">${escapeHtml(p.masked_key)}</span>`
        : `<span class="status-chip chip-skipped">${state.lang === "zh" ? "未配置" : "Not set"}</span>`;
      const hint = (p.example_models || []).slice(0, 2).join(", ");
      return `
        <div class="provider-card">
          <div class="provider-card-head">
            <strong>${escapeHtml(title)}</strong>
            ${statusChip}
          </div>
          <div style="font-size:0.76rem;color:var(--text-muted)">${escapeHtml(hint)}</div>
          <div class="provider-key-row">
            <input type="password" id="key-input-${escapeHtml(p.id)}" placeholder="${p.configured ? "重新输入以更新..." : "粘贴官方 API Key"}" autocomplete="off" />
            <button type="button" class="btn btn-secondary btn-sm" data-save-key="${escapeHtml(p.id)}">保存</button>
          </div>
        </div>
      `;
    })
    .join("");

  wrap.querySelectorAll("[data-save-key]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pid = btn.getAttribute("data-save-key");
      const input = document.getElementById(`key-input-${pid}`);
      const val = (input.value || "").trim();
      btn.disabled = true;
      try {
        const res = await fetch("/api/keys", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ keys: { [pid]: val } }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Save failed");
        state.presets = data.providers;
        input.value = "";
        renderProviderDropdowns();
        renderProviderCards();
      } catch (err) {
        alert(err.message);
      } finally {
        btn.disabled = false;
      }
    });
  });
}

async function loadPresets() {
  const res = await fetch("/api/presets");
  const data = await res.json();
  state.server = data.server === true;
  state.relayHosts = data.relay_hosts || [];
  if (state.server) {
    const allowed = (data.relay_hosts || []).join(", ");
    const zh = {
      temporary_key: "本次采集的官方密钥（服务器已配置可留空）",
      enroll_title: "服务器密钥设置",
      enroll_desc: "网页不能保存密钥。单次采集可在下方输入，批量采集需由管理员在服务器配置密钥。",
      hist_desc: "报告保存在当前服务器，导出前请检查接口地址与诊断信息。",
      mode_reg_title: "服务器指纹库",
      reg_title: "服务器与官方指纹库",
      batch_hint: "确认后使用服务器配置的官方密钥。请保留计划文件以便查看进度。",
      intro: "单用户服务器 · 密钥将发送至本服务器处理。" +
        (allowed ? " 可用中转域名为 " + allowed : " 当前仅允许预设官方接口，请配置 VERITYPROBE_RELAY_HOSTS 添加中转域名。")
    };
    const en = {
      temporary_key: "Official key for this enrollment (optional if configured)",
      enroll_title: "Server credentials",
      enroll_desc: "Key storage in the UI is disabled. Use a one-time key below. Batch enrollment needs server credentials.",
      hist_desc: "Reports stay on this server. Review URLs and diagnostics before sharing.",
      mode_reg_title: "Server registry",
      reg_title: "Server and official fingerprints",
      batch_hint: "Batch enrollment uses server credentials. Retain the plan to check progress.",
      intro: "Single-user server · Keys are sent to this server. " +
        (allowed ? "Approved relay hosts include " + allowed : "Only official presets enabled. Set VERITYPROBE_RELAY_HOSTS to add relays.")
    };
    Object.assign(I18N.zh,zh);
    Object.assign(I18N.en,en);
    document.getElementById("enrollKeyField").hidden = false;
    document.getElementById("ePreset").addEventListener("change", () => {
      document.getElementById("eKey").value = "";
    });
    document.body.classList.add("server-mode");
    applyLang();
  }
  state.presets = data.providers || [];
  renderProviderDropdowns();
  renderProviderCards();
}

let libraryAudit = null;
let auditPending = false;
let auditFailed = false;
let libraryRevision = 0;

function updateAuditSnapshot(profiles) {
  // The picker sorts by vendor and tier. Ignore ordering on an unchanged refresh.
  const snapshot = rows => JSON.stringify(rows.map(row => JSON.stringify(row)).sort());
  if (snapshot(profiles) !== snapshot(state.profiles)) {
    libraryRevision++;
    libraryAudit = null;
    auditFailed = false;
  }
  renderLibraryAudit();
}

async function runLibraryAudit() {
  if (auditPending) return;
  const revision = libraryRevision;
  auditPending = true;
  auditFailed = false;
  libraryAudit = null;
  renderLibraryAudit();
  try {
    const response = await fetch("/api/audit-library", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
    });
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (revision === libraryRevision) libraryAudit = data;
  } catch {
    auditFailed = revision === libraryRevision;
  } finally {
    auditPending = false;
    renderLibraryAudit();
  }
}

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
      : (zh ? "在本机模拟缺少正确型号或整个家族，查看容易误认的型号。无需 API Key。"
            : "Hide each model or family in turn to find possible mix-ups. Runs locally without an API key.");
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
  const title = zh ? `${report.models} 个型号 · ${report.families} 个家族`
    : `${report.models} models · ${report.families} families`;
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

function renderProbeQuality() {
  const box = document.getElementById("probeQuality");
  if (!box) return;
  const report = state.probeQuality;
  box.hidden = !report || !report.total_profiles;
  const body = document.getElementById("probeQualityContent");
  const title = document.getElementById("probeQualitySummary");
  if (box.hidden) {
    box.open = false;
    body.innerHTML = "";
    title.textContent = "";
    return;
  }
  const zh = state.lang === "zh";
  const rows = report.probes;
  title.textContent = zh
    ? `题目区分力 · ${rows.length} 道可比题目`
    : `Probe quality · ${rows.length} comparable prompts`;
  if (!rows.length) {
    body.textContent = zh
      ? "需要至少两个家族在相同设置下回答同一题，每个型号至少 8 条有效回答且有效率不低于 80%。快速档样本不足。"
      : "A common prompt needs two families with matching settings. Each model needs at least 8 valid answers and 80% coverage. Quick scans are too small.";
    return;
  }
  const intro = zh
    ? `本次比较涵盖 ${report.families} 个家族、${report.models} 个型号。先取同一型号的 ${report.context_size} 条回答，再估算下一条回答是新答案的概率。差值越大，越有助于区分库内家族。`
    : `Comparing ${report.models} models across ${report.families} families. Given ${report.context_size} answers from one model, how often would the next answer be new? Larger gaps suggest better separation between enrolled families.`;
  const note = zh
    ? "每道题的可比型号可能不同。差值按百分点计算，不代表换模检出率。这里只分析已有指纹，不增加请求或改变题组。"
    : "Coverage varies by prompt. Gaps are in percentage points and do not measure detection rates. This analysis uses saved data without extra requests or changes to the scan.";
  const columns = zh
    ? ["题目", "家族数", "型号数", "同型号", "其他家族", "差值（百分点）"]
    : ["Prompt", "Families", "Models", "Same model", "Other family", "Gap (pp)"];
  const percent = value => (100 * value).toFixed(1) + "%";
  body.innerHTML = `
    <p class="card-hint">${escapeHtml(intro)}</p>
    <div class="table-wrap"><table>
      <thead><tr>${columns.map(c => `<th scope="col">${c}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(row => {
        const gap = 100 * row.gap;
        const width = Math.max(0, Math.min(100, gap));
        return `<tr>
          <td>${escapeHtml(zh ? row.label_zh : row.label_en)}</td>
          <td>${Number(row.families)}</td><td>${Number(row.models)}</td>
          <td>${percent(row.same_unseen)}</td><td>${percent(row.other_unseen)}</td>
          <td><div class="quality-gap">
            <div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:${width}%"></div></div>
            <span>${gap > 0 ? "+" : ""}${gap.toFixed(1)}</span>
          </div></td>
        </tr>`;
      }).join("")}</tbody>
    </table></div>
    <p class="card-hint">${escapeHtml(note)}</p>`;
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

function versionDate(value) {
  if (!value || !Number.isFinite(Date.parse(value))) return "—";
  return new Date(value).toLocaleString(state.lang === "zh" ? "zh-CN" : "en-US");
}

function healthText(data) {
  if (!data) return "—";
  const zh = state.lang === "zh";
  const count = data.planned ? ` · ${data.valid}/${data.planned}` : "";
  const date = data.age_days == null ? (zh ? " · 日期待核对" : " · Check date") :
    data.review_due ? (zh ? ` · 已过 ${data.age_days} 天，建议复核` : ` · Review after ${data.age_days} days`) : "";
  const tasks = data.tasks;
  const coverage = tasks ? ` · ${zh ? "行为题" : "Behavior"} ${tasks.behavior_completed}/${tasks.behavior_total} · ${zh ? "难题" : "Hard"} ${tasks.hard_completed}/${tasks.hard_total}` : "";
  const limited = tasks?.limited ? (zh ? " · 仅可筛查差异" : " · Screening only") : "";
  return (zh ? data.zh : data.en) + count + coverage + limited + date;
}

function driftText(drift) {
  const zh = state.lang === "zh";
  if (!drift.available) {
    const reasons = {
      no_history: ["尚无历史版本。", "No earlier version."],
      settings: ["采样设置不同或缺失，跳过比较。", "Sampling settings differ or are missing."],
      invalid_archive: ["上一份历史文件异常，跳过比较。", "The last archive failed validation."],
      different_profile: ["版本或题包不兼容。", "Incompatible versions or probe packs."],
    };
    return (reasons[drift.reason] || ["可比短答不足。", "Insufficient comparable answers."])[zh ? 0 : 1];
  }
  const verdict = drift.suspect ? (zh ? "短答明显偏移，请复测" : "Short answers shifted. Retest")
    : (zh ? "未检出明显偏移" : "No substantial drift detected");
  const detail = zh ? "只比较最近一次被替换的版本，不能据此确认厂商更换了模型。" :
    "Only the last displaced version was compared. A shift cannot establish a provider model change.";
  return `${verdict} · ${drift.paired_answers} ${zh ? "对" : "pairs"} · p=${drift.permutation_p} · ${detail}`;
}

let versionRequest = 0;
async function showVersions(pid) {
  const rev = ++versionRequest;
  const box = document.getElementById("profileVersions");
  const zh = state.lang === "zh";
  const base = "/api/profiles/" + encodeURIComponent(pid);
  box.hidden = false;
  box.textContent = zh ? "正在读取本地版本…" : "Loading local versions…";
  try {
    const res = await fetch(base + "/versions");
    const data = await res.json();
    if (rev !== versionRequest) return;
    if (!res.ok) throw Error(data.detail);
    box.innerHTML = `<div class="card-header-row">
      <strong>${escapeHtml(pid)} · ${zh ? "本地版本" : "Local versions"}</strong>
      <button type="button" class="btn btn-ghost btn-sm" data-close-versions>${zh ? "关闭" : "Close"}</button>
      </div>
      <p>${zh ? "当前" : "Current"} · ${escapeHtml(versionDate(data.created_at))}
        · ${escapeHtml(healthText(data.health))}</p>
      <p class="${data.drift.suspect ? "chip-warn" : "card-hint"}">${escapeHtml(driftText(data.drift))}</p>
      ${data.versions.map((entry,i) => `<div class="version-row">
        <span>${entry.valid ? escapeHtml(versionDate(entry.created_at)) + " · " +
           escapeHtml(healthText(entry.health)) : (zh ? "校验失败" : "Invalid file")}
          · <code>${escapeHtml(entry.version.slice(0,12))}</code></span>
        <button type="button" class="btn btn-secondary btn-sm" data-restore-index="${i}"
          ${entry.restorable ? "" : "disabled"}>${zh ? "恢复此版" : "Restore"}</button>
      </div>`).join("")}`;
    box.querySelector("[data-close-versions]").addEventListener("click",()=>{box.hidden=true;versionRequest++;});
    box.querySelectorAll("[data-restore-index]").forEach(button => {
      button.addEventListener("click", async () => {
        const entry = data.versions[Number(button.dataset.restoreIndex)];
        if (!entry.restorable || rev !== versionRequest) return;
        const when = versionDate(entry.created_at);
        if (!confirm(zh ? `恢复 ${pid} 在 ${when} 采集的版本？会先备份当前版本。关联的批量任务可能需要复核。` :
          `Restore ${pid} from ${when}? The current version will be backed up. Related batches may need review.`)) return;
        button.disabled=true;
        try {
          const result = await fetch(base+"/restore", {
            method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({version:entry.version,expected_current:data.current}),
          });
          if (!result.ok) throw Error((await result.json()).detail);
          if (rev === versionRequest) {
            await loadProfiles();
            await showVersions(pid);
          }
        } catch(err) {
          if (rev === versionRequest) box.textContent=err.message;
        }
      });
    });
    box.scrollIntoView({block:"nearest"});
  } catch(err) {
    if (rev === versionRequest) box.textContent = err.message;
  }
}

async function loadProfiles() {
  versionRequest++;
  document.getElementById("profileVersions").hidden = true;
  const res = await fetch("/api/profiles");
  const data = await res.json();
  updateAuditSnapshot(data.profiles || []);
  state.profiles = data.profiles || [];
  if (typeof targetFields !== "undefined") {
    state.profiles.sort((a, b) => targetFields.rank(a.model_id) - targetFields.rank(b.model_id));
    targetFields.reload();
  }
  state.reasoningAvailable = data.reasoning_available === true;
  state.nativeUsage = data.native_usage_available || {};
  syncPairHint();
  if (typeof workbench !== "undefined") workbench.refresh();
  renderContrastProfiles();
  state.probeQuality = data.probe_quality || null;
  renderProbeQuality();
  document.getElementById("enrolledModels").innerHTML = [...new Set(state.profiles.map(p => p.model_id))]
    .map(id => `<option value="${escapeHtml(id)}"></option>`).join("");
  const wrap = document.getElementById("profilesTableWrap");
  if (!state.profiles.length) {
    wrap.innerHTML = `<div class="alert" style="background:rgba(148,163,184,0.08);border:1px solid var(--border);color:var(--text-muted)">
      ${state.lang === "zh"
        ? "暂无真实官方基准指纹。请先在“指纹采集”页录入 Claude / OpenAI / Gemini / Grok 等官方模型指纹。"
        : "No enrolled official fingerprints yet. Use the Enrollment tab to collect baselines."}
    </div>`;
    return;
  }
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>模型 ID</th>
          <th>家族</th>
          <th>深度</th>
          <th>探针数</th>
          <th>${state.lang === "zh" ? "基准覆盖" : "Reference coverage"}</th>
          <th>Tokenizer</th>
          <th>来源</th>
          <th>操作</th>
        </tr>
      </thead>
      <tbody>
        ${state.profiles
          .map(
            (p) => `
          <tr>
            <td><code>${escapeHtml(p.model_id)}</code></td>
            <td>${escapeHtml(p.family)}</td>
            <td>${escapeHtml(p.depth)}</td>
            <td>${escapeHtml(p.probe_count)}</td>
            <td><span class="status-chip ${p.health?.usable && !p.health.review_due && !p.health.tasks?.limited ? "chip-pass" : "chip-warn"}">${escapeHtml(healthText(p.health))}</span></td>
            <td>${p.has_tokenizer ? "✓" : "—"}</td>
            <td><span class="status-chip chip-pass">${p.distributed ? (state.lang === "zh" ? "签名参考" : "Signed reference") : escapeHtml(p.source)}</span></td>
            <td style="display:flex;gap:6px;">
              <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/profiles/${encodeURIComponent(p.profile_id)}/download">${p.distributed ? (state.lang==="zh"?"编码统计":"Coded counts") : (state.lang==="zh"?"完整 JSON":"Full JSON")}</a>
              ${p.source==="user" ? `<button type="button" class="btn btn-secondary btn-sm" data-public-export="${escapeHtml(p.profile_id)}">${state.lang==="zh"?"导出公开版":"Public export"}</button>` : ""}
              ${p.source === "user" ? `<button class="btn btn-secondary btn-sm" data-versions="${escapeHtml(p.profile_id)}">${state.lang==="zh"?"版本":"Versions"}</button>` : ""}
              ${p.source === "user" ? `<button class="btn btn-danger btn-sm" data-del-profile="${escapeHtml(p.profile_id)}">删除</button>` : ""}
            </td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
  `;
  wrap.querySelectorAll("[data-public-export]").forEach(btn=>{
    btn.addEventListener("click",async()=>{
      const pid = btn.dataset.publicExport;
      const zh = state.lang === "zh";
      if (!confirm(zh ? "公开版仍包括模型 ID 和短答词频。下载后请核对隐私。此操作不会上传文件。" :
        "The public copy retains the model ID and short-answer counts. Review it for privacy before sharing. This download does not upload anything.")) return;
      btn.disabled=true;
      try {
        const res=await fetch(`/api/profiles/${encodeURIComponent(pid)}/public`);
        if (!res.ok) throw Error((await res.json()).detail);
        const link=document.createElement("a");
        link.href=URL.createObjectURL(await res.blob());
        link.download=pid+".json";
        link.click();
        URL.revokeObjectURL(link.href);
      } catch(err) {
        alert(err.message);
      } finally {
        btn.disabled=false;
      }
    });
  });
  wrap.querySelectorAll("[data-versions]").forEach(btn=>{
    btn.addEventListener("click",()=>showVersions(btn.dataset.versions));
  });
  wrap.querySelectorAll("[data-del-profile]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pid = btn.getAttribute("data-del-profile");
      if (!confirm(state.lang==="zh" ? `确定删除本地指纹 ${pid} 和全部历史版本吗？此操作不可撤销。` :
        `Delete ${pid} and all its local versions permanently?`)) return;
      const result=await fetch(`/api/profiles/${encodeURIComponent(pid)}`, { method: "DELETE" });
      if (!result.ok) alert((await result.json()).detail);
      loadProfiles();
    });
  });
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
const pairReports = new WeakMap();

function pairCoverage(report) {
  const info = report.reference_info?.pair_coverage;
  const zh = state.lang === "zh";
  const text = zh ? info?.summary_zh : info?.summary_en;
  if (report.mode !== "identify" || !report.reference_info?.signed_pair ||
      report.reference_info.library_version !== 2 || typeof text !== "string" || !text) return "";
  return `<details class="pair-coverage"><summary>${zh ? "短答分流盲区" : "Short-answer routing limits"}</summary>
    <p>${escapeHtml(text)}</p></details>`;
}

function reasoningPanel(report) {
  const info = report.reference_info?.reasoning_check;
  if (!info || !["consistent", "divergent", "limited", "skipped"].includes(info.status)) return "";
  const zh = state.lang === "zh";
  const native = info.metric === "total_output";
  const joint = report.reference_info?.pair_consistency;
  const jointText = zh ? joint?.summary_zh : joint?.summary_en;
  const combined = typeof jointText === "string" && ["aligned","review","conflict","limited","skipped"].includes(joint?.status)
    ? `<div class="pair-consistency" data-status="${joint.status}"><strong>${zh ? "联合复核" : "Combined check"}</strong><p>${escapeHtml(jointText)}</p></div>` : "";
  const title = native ? (zh ? "输出用量复核 · 实验" : "Total output usage · Experimental")
    : (zh ? "推理用量复核 · 实验" : "Reasoning usage · Experimental");
  const message = zh ? info.summary_zh : info.summary_en;
  const kinds = [["schedule","排程","Scheduling"],["queue","优先队列","Queue"],
    ["grid","网格路径","Grid"],["ledger","订单对账","Ledger"]];
  const review = info.review;
  const flagged = info.status === "consistent" && info.opposite === 1 &&
    review?.reason === "single_opposite" && Number.isInteger(review.question) &&
    review.question >= 1 && review.question <= 3 &&
    kinds.some(([name]) => name === review.task && info.by_task?.[name]?.opposite === 1);
  const lines = kinds.map(([name, cn, en]) => {
    const counts = info.by_task?.[name] || {};
    const a = Number(counts.matching || 0), b = Number(counts.opposite || 0);
    if (!a && !b) return "";
    const mark = flagged && review.task === name
      ? `<span class="reasoning-review">${zh ? `建议复测第 ${review.question} 题` : `Retest question ${review.question}`}</span>`
      : "";
    return `<li>${zh ? cn : en} <b>${a} / ${a+b}</b>${mark}</li>`;
  }).join("");
  const detail = lines && !(native && info.status === "limited") ? `<small>${zh ? "与短答候选一致的题数 / 可区分题数" : "Agree with short answers / decisive tasks"}</small><ul>${lines}</ul>` : "";
  return `<section class="reasoning-evidence" data-status="${info.status}"${flagged ? ' data-review="single"' : ""}>
    ${combined}<strong>${title}</strong>${native && info.status === "limited"
      ? `<span class="usage-limited">${zh ? "证据不足" : "Inconclusive"}</span>` : ""}
    <p>${escapeHtml(message || "")}</p>${detail}
  </section>`;
}

function taskRoutingPanel(report, compact = false) {
  const data = report.reference_info?.task_routing;
  if (!data || !["clue", "review", "limited"].includes(data.status)) return "";
  const zh = state.lang === "zh";
  const badge = taskRoutingBadge(data.status);
  if (compact) return badge ? `<small class="task-routing-note">${badge}</small>` : "";
  const repeated = data.behavior?.panel || data.hard?.panel;
  const title = repeated
    ? (zh ? "长题分流复核 · 重复采样基准" : "Task routing · Repeated references")
    : (zh ? "长题分流复核" : "Task routing");
  const label = data.status === "limited"
    ? (zh ? "无法确认来源" : "Origin unconfirmed")
    : data.status === "review" ? (zh ? "建议复测" : "Retest") : (zh ? "弱线索" : "Weak clue");
  const message = zh ? data.summary_zh : data.summary_en;
  const refs = [data.reference, data.alternative].filter(Boolean).map(escapeHtml).join(" / ");
  return `<section class="task-routing" data-status="${data.status}">
    <div><strong>${title}</strong><span>${label}</span></div>
    <p>${escapeHtml(message)}</p>
    <small>${zh ? "参照" : "Reference"} · ${refs}</small>
    <small>${zh ? "短答候选不代表长题来源。请用相同配置单独复测相关题型。" : "Short answers cannot establish the source of longer replies. Recheck those tasks under matching settings."}</small>
  </section>`;
}

// Use the same finite vocabulary as the short-answer parser. Do not render raw replies.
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

function retestPanel(report, compact = false) {
  const info = report.reference_info;
  if (report.mode !== "registry" || info?.library_version !== 3 ||
      report.similarity_status !== "measured" || info.sampling_mismatch !== false) return "";
  const zh = state.lang === "zh", s = info.broad_shift;
  if (report.verdict === "SUSPICIOUS_MODIFIED" && info.retest_detail?.same_samples === true) {
    const labels = {
      tasks: ["长题证据不足","Incomplete long tasks"],
      routing: ["请分时复测","Repeat at a different time"],
      counts: ["核对分词计数","Check token counts"],
      peer_direction: ["同厂商参考方向不稳定","Unstable comparison with peers"],
      sensitive: ["删题复算不稳定","Sensitive to prompt removal"],
      borderline: ["需独立样本","Fresh sample needed"],
    };
    const reasons = info.retest_detail.reasons;
    if (!compact || !Array.isArray(reasons) || !reasons.length ||
        !reasons.every(k => typeof k === "string" && Object.hasOwn(labels, k))) return "";
    return `<small class="sibling-brief">${reasons.map(k => labels[k][zh ? 0 : 1]).join(" · ")}</small>`;
  }
  if (report.verdict !== "FAKE_SPOOFED" || s?.same_samples !== true ||
      s.original_verdict !== "SUSPICIOUS_MODIFIED" || ![11,12].includes(s.tokenizer_items) ||
      s.hard_counts !== 4 || info.prompt_shift?.triggered !== false || info.within_provider?.triggered ||
      !Number.isInteger(s.varying_prompts) || s.varying_prompts < 8 || s.varying_prompts > 18) return "";
  const tests=[s.overall_p, s.choice_p, s.other_p, s.varying_p, s.worst_deletion_p, s.two_deletion_p, info.prompt_shift.six_bound];
  const limits=[0.001,0.001,0.001,0.001,0.05,0.01,0.01];
  if (!tests.every((v,i) => Number.isFinite(v) && v > 0 && v <= limits[i])) return "";
  const title = zh ? "每组去掉任意两题后仍有偏移" : "Differences persist after removing two prompts";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const p = s.two_deletion_p.toPrecision(3);
  const text = zh
    ? `72 次复算中最大的 p 值为 ${p}。实际核对了 ${s.tokenizer_items}/12 项分词增量和 4 道完整难题的输入计数，没有补算缺失项。`
    : `The largest p-value across 72 checks was ${p}. The scan verified ${s.tokenizer_items}/12 tokenizer deltas and input counts from four completed hard tasks. Missing counts were left missing.`;
  return `<section class="sibling-panel broad-shift"><strong>${title}</strong>
    <p class="card-hint">${text}</p>
    <p class="card-hint">${zh ? "计数只用于检查可比性。复核使用同批样本，无法确认实际型号。" : "Counts only check comparability. These checks reuse one sample and cannot establish identity."}</p></section>`;
}

function substitutionPanel(report, compact = false) {
  const ref = report.reference_info, data = ref?.direct_substitution;
  if (ref && Object.hasOwn(ref,"fixed_contrast")) {
    const point = ref.fixed_contrast;
    if (report.mode !== "registry" || report.verdict !== "FAKE_SPOOFED" ||
        report.similarity_status !== "measured" || ref.library_version !== 3 ||
        ref.sampling_mismatch !== false || point?.same_samples !== true || point.rivals !== 3 ||
        point.original_verdict !== "SUSPICIOUS_MODIFIED" || !Number.isInteger(point.varying_prompts) ||
        point.varying_prompts < 8 || point.varying_prompts > 18) return "";
    const tests = [point.overall_p, point.peer_p, point.peer_lower_p, point.toward_p,
      point.reverse_p, point.varying_p, point.max_direction_p, point.min_distance_gap];
    if (!tests.every(x => Number.isFinite(x) && x > 0 && x <= 1) || point.overall_p > 0.005 ||
        Math.min(point.peer_p,point.peer_lower_p) < 0.01 || point.toward_p > 0.001/3 ||
        point.reverse_p < 0.05 || Math.max(point.varying_p,point.max_direction_p) > 0.05/3 ||
        point.min_distance_gap <= 1e-12) return "";
    const zh = state.lang === "zh";
    const title = zh ? "逐题移除后仍偏向同一份参考" : "The same alternative leads after every omission";
    if (compact) return `<small class="sibling-brief">${title}</small>`;
    const full = (3 * point.toward_p).toPrecision(3), worst = (3 * point.max_direction_p).toPrecision(3);
    const text = zh
      ? `对三份其他参考做校正后，方向检验 p 值为 ${full}。18 次逐题移除后，最大的校正 p 值为 ${worst}。多次复核共用同批短答，不能确定实际型号。`
      : `Adjusted directional p = ${full} across three alternatives. The largest adjusted p-value over 18 omissions was ${worst}. These checks share one sample and cannot establish identity.`;
    return `<section class="sibling-panel direct-substitution"><strong>${title}</strong><p class="card-hint">${text}</p></section>`;
  }
  if (report.mode !== "registry" || report.verdict !== "FAKE_SPOOFED" ||
      report.similarity_status !== "measured" || ref?.library_version !== 3 ||
      ref.sampling_mismatch !== false || data?.triggered !== true ||
      data.same_samples !== true || data.original_verdict !== "SUSPICIOUS_MODIFIED" ||
      ![11,12].includes(data.tokenizer_items) || data.hard_counts !== 4) return "";
  const tests = [data.overall_p, data.choice_p, data.other_p, data.varying_p, data.worst_deletion_p];
  if (Object.hasOwn(data,"full_omissions")) {
    const worst = data.full_omissions?.max_omission_p, margin = data.full_omissions?.min_omission_gap;
    if (![...tests,worst,margin].every(x => Number.isFinite(x) && x > 0 && x <= 1) ||
        tests[0] > 0.001 || Math.max(...tests.slice(1,4)) > 0.01 || worst > 0.01 || margin <= 1e-12 ||
        data.tokenizer_items !== 12 || !Number.isInteger(data.varying_prompts) ||
        data.varying_prompts < 8 || data.varying_prompts > 18 ||
        typeof data.retest_reference !== "string" || !data.retest_reference.trim()) return "";
    const zh = state.lang === "zh";
    const title = zh ? "逐题移除后整组差异仍在" : "Overall difference persists after each omission";
    if (compact) return `<small class="sibling-brief">${title}</small>`;
    const note = zh
      ? `每次保留 17 题，18 次检验中的最大 p 值为 ${worst.toPrecision(3)}。同一份其他参考相对声明的平均 JS 散度优势最小为 ${margin.toPrecision(3)}。`
      : `Across 18 tests on 17 prompts the largest p-value was ${worst.toPrecision(3)}. The same alternative had a minimum JS distance advantage of ${margin.toPrecision(3)} over the claim.`;
    return `<section class="sibling-panel direct-substitution"><strong>${title}</strong>
      <p class="card-hint">${note}</p><p class="card-hint">${zh ? "复用同批回答，不能据此确认实际型号。" : "These checks reuse one sample and cannot establish identity."}</p></section>`;
  }
  const gap = data.claim_gap_bound, lead = data.runner_gap_bound;
  if (![...tests,gap,lead].every(x => Number.isFinite(x) && x > 0 && x <= 1) ||
      Math.max(...tests.slice(0,4)) > 0.001 || tests[4] > 0.01 || gap < 0.06 || lead <= 1e-12) return "";
  const zh = state.lang === "zh", title = zh ? "疑似同厂商直接替换" : "Possible same-provider substitution";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const details = zh
    ? `逐题删除后，两个题组中最大的 p 值为 ${tests[4].toPrecision(3)}。任意删除两题后，声明参考的平均 JS 散度仍比同一份其他参考至少高 ${gap.toPrecision(3)}。`
    : `Largest group p after one omission was ${tests[4].toPrecision(3)}. After any two omissions the mean JS distance to the claim remains at least ${gap.toPrecision(3)} higher than to the same alternative.`;
  return `<section class="sibling-panel direct-substitution"><strong>${title}</strong>
    <p class="card-hint">${details}</p>
    <p class="card-hint">${zh ? "共用本次 180 条短答。不能据此确定实际型号。" : "These checks reuse the same 180 short answers and cannot establish identity."}</p></section>`;
}

function withinProviderPanel(report, compact = false) {
  const info = report.reference_info;
  const check = info?.within_provider;
  if (report.mode !== "registry" || report.verdict !== "FAKE_SPOOFED" ||
      report.similarity_status !== "measured" || info?.library_version !== 3 ||
      check?.original_verdict !== "SUSPICIOUS_MODIFIED" || check.same_samples !== true ||
      check.triggered !== true || info.prompt_shift?.triggered !== false || info.directional_shift ||
      info.sampling_mismatch !== false || !Number.isInteger(check.varying_prompts) ||
      check.varying_prompts < 6 || check.varying_prompts > 18) return "";
  const tests = [check.overall_p, check.choice_p, check.other_p, check.worst_deletion_p, check.varying_p];
  const limits = [0.001, 0.01, 0.01, 0.05, 0.01];
  if (!tests.every((v,i) => Number.isFinite(v) && v > 0 && v <= limits[i])) return "";
  const zh = state.lang === "zh";
  const title = zh ? "同厂商复核 · 两组回答均有偏移" : "Both groups differ from the claimed model";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const [all, choices, other, worst, varying] = tests.map(v => v.toPrecision(3));
  const details = zh
    ? `总变差距离的精确检验 p 值为全卷 ${all}、数字与选择题 ${choices}、其余短答 ${other}。逐题删除后的最大分组 p 值为 ${worst}，仅保留回答有变化的 ${check.varying_prompts} 道题后为 ${varying}。`
    : `Exact total variation tests gave p = ${all} overall, ${choices} for numbers and choices, and ${other} elsewhere. The largest group p after omitting one prompt was ${worst}. The ${check.varying_prompts} prompts with varied answers gave p = ${varying}.`;
  return `<section class="sibling-panel within-provider"><strong>${title}</strong>
    <p class="card-hint">${details}</p>
    <p class="card-hint">${zh ? "复算使用同批样本。p 值不能解释为换模概率，无法据此确定实际型号。" : "These checks reuse one sample. The p-values cannot establish a substitution probability or identify the model."}</p></section>`;
}

function directionalPanel(report, compact = false) {
  const s = report.reference_info?.directional_shift;
  if (report.mode !== "registry" || report.verdict !== "FAKE_SPOOFED" ||
      report.similarity_status !== "measured" || s?.same_samples !== true ||
      s.original_verdict !== "SUSPICIOUS_MODIFIED") return "";
  const k = s.rivals, n = s.varying_prompts;
  const values = [s.toward_p, s.choice_p, s.other_p, s.varying_p, s.reverse_p, s.alternative_p];
  if (!Number.isInteger(k) || k < 1 || k > 3 || !Number.isInteger(n) || n < 3 || n > 18 ||
      !values.every(x => Number.isFinite(x) && x > 0 && x <= 1) ||
      s.toward_p > 0.001/k || Math.max(s.choice_p, s.other_p, s.varying_p) > 0.05/k ||
      Math.min(s.reverse_p, s.alternative_p) < 0.05) return "";
  const zh = state.lang === "zh";
  const title = zh ? "两组短答偏向同一份参考" : "Both groups favor one alternative";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const [p, a, b, v] = values.map(x => x.toPrecision(4));
  const detail = zh
    ? `另外 ${k} 份同厂商参考中有一份符合条件。整体方向检验 p = ${p}，数字与选择题 ${a}，其余题目 ${b}。只保留回答有变化的 ${n} 道题后 p = ${v}。`
    : `One of ${k} same-provider alternatives passed. Directional p = ${p}. Numbers and choices ${a}, other prompts ${b}. The ${n} prompts with varied replies gave p = ${v}.`;
  return `<section class="sibling-panel directional-shift"><strong>${title}</strong>
    <p class="card-hint">${detail}</p>
    <p class="card-hint">${zh ? "复算使用同一批样本，无法确认实际型号。" : "This reuses the same sample and cannot establish identity."}</p></section>`;
}

function promptShiftPanel(report, compact = false) {
  const s = report.reference_info?.prompt_shift;
  if (report.mode !== "registry" || s?.same_samples !== true ||
      report.similarity_status !== "measured" || s.original_verdict !== "SUSPICIOUS_MODIFIED") return "";
  const values = [s.choice_bound, s.other_bound, s.six_bound, s.varying_bound];
  if (!values.every(x => Number.isFinite(x) && x > 0 && x <= 1)) return "";
  const alert = values[0] <= 0.01 && values[1] <= 0.01 && values[2] <= 0.05 && values[3] <= 0.05;
  if (s.triggered !== alert || report.verdict !== (alert ? "FAKE_SPOOFED" : "SUSPICIOUS_MODIFIED")) return "";
  const zh = state.lang === "zh";
  const label = alert ? (zh ? "两组短答均明显偏移" : "Both prompt groups shifted")
    : (zh ? "分组复核后仍建议复测" : "Retest still advised");
  if (compact) return alert ? `<small class="sibling-brief">${label}</small>` : "";
  const [a, b, c, d] = values.map(x => x.toPrecision(4));
  const detail = zh
    ? `校正后 p 值上界为数字与选择题 ${a}、其余题目 ${b}、全卷至少六题偏移 ${c}、忽略全相同回答后 ${d}。四项分别须不超过 0.01、0.01、0.05、0.05。`
    : `Adjusted p-value bounds for numbers and choices ${a}, other prompts ${b}, six or more shifts ${c}, excluding unanimous answers ${d}. Limits are 0.01, 0.01, 0.05 and 0.05 respectively.`;
  return `<section class="sibling-panel prompt-shift"><strong>${label}</strong>
    <p class="card-hint">${detail}</p>
    <p class="card-hint">${zh ? "复算使用相同的 180 对短答，不能确定实际型号。" : "The same 180 answer pairs are reused. They cannot establish identity."}</p></section>`;
}

function claimCheckPanel(report, compact = false) {
  const info = report.reference_info;
  const s = info?.claim_check, c = info?.count_conflict;
  if (report.mode !== "registry" || report.similarity_status !== "sampling_mismatch" ||
      info?.sampling_mismatch !== true || info.library_version !== 3 || s?.same_samples !== true ||
      c?.library_version !== 3 || info.cross_provider || !["INCONCLUSIVE","SUSPICIOUS_MODIFIED"].includes(s.original_verdict)) return "";
  const zh = state.lang === "zh";
  if (s.reason !== "claim_conflict") {
    const notes = {
      tasks: ["长题证据不足", "Incomplete long tasks"],
      counts: ["分词计数不完整", "Incomplete token counts"],
      settings: ["请核对推理设置", "Check reasoning settings"],
      insufficient_support: ["短答证据不足以排除声明", "Short answers do not rule out the claim"],
    };
    if (!compact || report.verdict !== s.original_verdict || !Object.hasOwn(notes, s.reason)) return "";
    return `<small class="sibling-brief">${notes[s.reason][zh ? 0 : 1]}</small>`;
  }
  const gaps = [s.choice_js_gap, s.other_js_gap, s.choice_tv_gap, s.other_tv_gap];
  if (report.verdict !== "FAKE_SPOOFED" || c.common !== 12 || c.matching_references !== 4 ||
      !gaps.every(v => Number.isFinite(v) && v >= 0.06 && v <= 1) ||
      ![s.minimum_js_lead, s.minimum_tv_lead].every(v => Number.isFinite(v) && v > 0 && v <= 1) ||
      !Number.isInteger(s.varying_prompts) || s.varying_prompts < 6 || s.varying_prompts > 18) return "";
  const title = zh ? "两组短答均偏离声明厂商" : "Both groups differ from the declared provider";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const [a,b,c1,d] = gaps.map(v => v.toPrecision(3));
  const text = zh
    ? `数字与选择题、其余题目的 JS 散度差分别为 ${a}、${b}，总变差距离差分别为 ${c1}、${d}。两项都使用同一批回答。`
    : `Gaps for numbers and choices, then the remaining prompts, were ${a} and ${b} by JS divergence and ${c1} and ${d} by total variation. Both measures reuse the same answers.`;
  return `<section class="sibling-panel claim-check"><strong>${title}</strong>
    <p class="card-hint">${text}</p>
    <p class="card-hint">${zh ? "距离差不能解读为换模概率，也无法据此确定实际厂商或型号。" : "The gaps cannot establish identity or a probability of substitution."}</p></section>`;
}

function crossProviderPanel(report, compact = false) {
  const info = report.reference_info;
  const s = info?.cross_provider, c = info?.count_conflict, first = info?.family_review;
  if (report.mode !== "registry" || report.verdict !== "FAKE_SPOOFED" ||
      report.similarity_status !== "sampling_mismatch" || info?.sampling_mismatch !== true ||
      info.library_version !== 3 || s?.same_samples !== true ||
      s.original_verdict !== "SUSPICIOUS_MODIFIED" || first?.original_verdict !== "INCONCLUSIVE" ||
      first.stable_prompts !== 18 || first.matched_family !== s.matched_family ||
      !["openai", "anthropic", "google"].includes(s.matched_family) ||
      c?.matched_family !== s.matched_family || c.common !== 12 || c.matching_references !== 4 ||
      !Number.isInteger(s.varying_prompts) || s.varying_prompts < 6 || s.varying_prompts > 18) return "";
  const gaps = [s.choice_gap, s.other_gap, s.minimum_drop_gap, s.minimum_varying_gap];
  if (!gaps.every(n => Number.isFinite(n) && n > 0 && n <= 1) ||
      Math.min(s.choice_gap, s.other_gap) < 0.06) return "";
  const zh = state.lang === "zh";
  const title = zh ? "跨厂商差异 · 两组短答与分词一致" : "Both groups support the token-count warning";
  if (compact) return `<small class="sibling-brief">${title}</small>`;
  const [a, b] = gaps.map(n => n.toPrecision(3));
  const text = zh
    ? `数字与选择题的平均距离领先 ${a}，其余短答领先 ${b}。只保留回答有变化的 ${s.varying_prompts} 道题，两组仍指向同一厂商。距离差不代表概率。`
    : `Mean distance gaps were ${a} for numbers and choices and ${b} for the other prompts. Both groups still favored one provider using only the ${s.varying_prompts} prompts with varied replies. Gaps are not probabilities.`;
  return `<section class="sibling-panel cross-provider"><strong>${title}</strong>
    <p class="card-hint">${text}</p>
    <p class="card-hint">${zh ? "推理设置不同，无法比较相似度或确认实际型号。请对齐设置后独立复测。" : "Reasoning settings differ. Similarity and identity are unavailable. Retest independently with matched settings."}</p></section>`;
}

function reviewBadge(report) {
  if (report.mode !== "registry" || report.verdict !== "SUSPICIOUS_MODIFIED") return "";
  const info = report.reference_info;
  const cross = info?.family_review;
  const meter = info?.metering_review;
  const zh = state.lang === "zh";
  let label;
  if (cross?.original_verdict === "INCONCLUSIVE" && cross.same_samples === true &&
      cross.stable_prompts === 18 && report.similarity_status === "sampling_mismatch") {
    label = zh ? "跨厂商差异，优先复测" : "Retest cross-provider differences";
  } else if (meter?.original_verdict === "FAKE_SPOOFED" && meter.same_samples === true &&
             meter.stable_prompts === 18 && report.similarity_status === "measured") {
    label = zh ? "短答与分词计数有分歧" : "Answers and token counts disagree";
  }
  return label ? `<small class="sibling-brief">${label}</small>` : "";
}

function siblingPanel(report, compact = false) {
  const check = report.reference_info?.sibling_check;
  if (report.mode !== "registry" || !check?.claim || !check?.other) return "";
  const zh = state.lang === "zh";
  const {claim, other, reason} = check;
  const notes = {
    claim: [`短答更接近声明型号 ${claim}`, `Short answers favor the declared ${claim}`],
    other: [`短答更接近同族的 ${other}`, `Short answers favor the sibling ${other}`],
    both: ["两个方向都有偏移，暂不能指向单一型号", "Both directions show a shift. No single preference."],
    unclear: ["两款型号暂难区分", "No stable preference"],
    settings: ["协议、采样或推理设置不可比", "Protocol or decoding settings differ"],
    tokenizer: ["共同分词计数不足或不一致", "Token counts are missing or disagree"],
    unstable: ["本轮数据不足或不稳定", "Insufficient or unstable evidence"],
    low_information: ["有区分力的题目不足", "Too few informative prompts"],
    repeated: ["样本重复或近似重复", "Duplicate or near-duplicate samples"],
    incomplete: ["需要完整的标准档短答", "Complete standard samples required"],
  };
  if (!Object.hasOwn(notes,reason)) return "";
  const retest = report.reference_info?.sibling_retest;
  const supported = check.available && reason === "other" &&
    ["SUSPICIOUS_MODIFIED", "FAKE_SPOOFED"].includes(report.verdict) &&
    retest?.alternative === other && retest?.same_samples === true &&
    retest?.stable_prompts === 18 && Number.isFinite(retest.alternative_p) &&
    retest.alternative_p >= 0.05 && retest.alternative_p <= 1;
  const label = escapeHtml(supported
    ? (zh ? `建议优先对照 ${other} 复测` : `Retest against ${other} first`)
    : notes[reason][zh ? 0 : 1]);
  if (compact) return `<small class="sibling-brief">${label}</small>`;
  const extra = supported ? `<p class="card-hint">${zh
    ? "同一批样本与另一款基准未见明显差异。逐一移除任意一道短答题后仍支持该方向。实际型号可能未入库。"
    : "The same sample passed the alternative comparison. The direction held after dropping each short prompt. The actual model may be outside the library."}
    ${zh ? "另一款的短答检验" : "Alternative short-answer test"} p = ${retest.alternative_p.toPrecision(4)}</p>` : "";
  const details = check.available ? `
    <p class="card-hint">${zh
      ? "渠道设置也可能造成差异。请保留原有告警，核对版本和采样配置后再复测。仅比较两款型号，不能确认身份或排除少量分流。"
      : "Channel settings can shift responses. Keep existing alerts and recheck the versions and decoding settings. This comparison cannot establish identity or rule out partial routing."}</p>
    <details><summary>${zh ? "查看双向检验" : "Show directional tests"}</summary>
      <p>${zh ? "短答距离（JSD 越小越接近）" : "Short-answer distance (smaller JSD is closer)"}</p>
      <p><code>${escapeHtml(claim)}</code> ${Number(check.claim_jsd).toFixed(4)} · <code>${escapeHtml(other)}</code> ${Number(check.other_jsd).toFixed(4)}</p>
      <p>${zh ? "朝声明型号" : "Toward the claim"} p = ${Number(check.toward_claim_p).toPrecision(4)}
      · ${zh ? "朝另一型号" : "Toward the sibling"} p = ${Number(check.toward_other_p).toPrecision(4)}
      · ${zh ? "各方向阈值" : "Threshold per direction"} ${Number(check.threshold)}</p>
    </details>` : "";
  return `<section class="sibling-panel">
    <div>${zh ? "同族型号复核" : "Sibling comparison"} · <code>${escapeHtml(claim)}</code> / <code>${escapeHtml(other)}</code></div>
    <strong>${label}</strong>${extra}${details}</section>`;
}

function renderReport(report, containerId, jobId, scroll = true) {
  const el = document.getElementById(containerId);
  el.classList.remove("hidden");

  const summary = state.lang === "zh" ? report.summary_zh : report.summary_en;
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
  const demoBadge = report.mode === "demo" ? `<span class="demo-tag">模拟演示 / DEMO</span>` : "";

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
      ? `<div class="card" style="margin-bottom:0">
          <h3 class="card-title">🎯 ${state.lang === "zh" ? "家族相似度排名" : "Family similarity"}</h3>
          ${report.closest_families
            .map((f, idx) => {
              const pct = (f.best_similarity * 100).toFixed(1);
              return `
                <div class="bar-row">
                  <span>#${idx + 1} ${escapeHtml(state.lang === "zh" ? f.label_zh : f.label_en)}</span>
                  <div class="bar-track"><div class="bar-fill ${idx === 0 && decision?.family === f.family && f.family !== "unknown" ? "bar-fill-ok" : ""}" style="width:${Math.max(2, f.best_similarity * 100)}%"></div></div>
                  <strong style="text-align:right">${pct}%</strong>
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

  const modelHtml =
    report.closest_models && report.closest_models.length
      ? `<div class="card" style="margin-bottom:0">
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
                  <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, m.composite_similarity * 100)}%"></div></div>
                  <strong style="text-align:right">${pct}%</strong>
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

  const subgridHtml = famHtml || modelHtml ? `
    <div class="card">
      ${decision && report.mode !== "identify" ? `<p class="verdict-summary">${escapeHtml(zh ? decision.summary_zh : decision.summary_en)}</p>` : ""}
      <p class="card-hint">${zh ? "只比较已录入的样本。相似度不能解释为身份概率。" : "Similarity only compares enrolled samples. It does not measure identity probability."}</p>
      <div class="report-subgrid">${famHtml}${modelHtml}</div>
    </div>` : "";

  const probeJsdHtml =
    report.per_probe_jsd && report.per_probe_jsd.length
      ? `<div class="card">
          <h3 class="card-title">📊 ${state.lang === "zh" ? "分探针 JSD 散度对比（越长代表差异越大）" : "Per-Probe JSD Divergence"}</h3>
          ${report.per_probe_jsd
            .slice(0, 12)
            .map((p) => {
              const pct = Math.min(100, p.jsd * 100);
              const danger = p.jsd >= 0.25 ? "bar-fill-danger" : "bar-fill-ok";
              const label = state.lang === "zh" ? p.label_zh : p.label_en;
              return `
                <div class="bar-row-meta">
                  <span>${escapeHtml(label)}</span>
                  <div class="bar-track"><div class="bar-fill ${danger}" style="width:${Math.max(2, pct)}%"></div></div>
                  <span style="color:var(--text-muted);text-align:right">JSD ${p.jsd.toFixed(3)} (${escapeHtml(p.target_top)} vs ${escapeHtml(p.ref_top)})</span>
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

  const apiTailHtml =
    report.api_tail && report.api_tail.available
      ? (() => {
          const at = report.api_tail;
          const badge = at.partial_substitution_suspect
            ? `<span class="status-chip chip-fail">${state.lang === "zh" ? "低频回答偏多" : "Excess rare answers"}</span>`
            : `<span class="status-chip chip-pass">${state.lang === "zh" ? "尾部正常" : "NORMAL"}</span>`;
          return `<div class="card">
            <div class="layer-head">
              <h3 class="card-title" style="margin:0">📈 ${state.lang === "zh" ? "短答尾部统计（探索性）" : "Short-answer tails Audit"}</h3>
              ${badge}
            </div>
            <div class="diag-grid" style="margin-top:12px;margin-bottom:0">
              <div class="diag-card"><div class="metric-lbl">对齐温度 T̂</div><div style="font-size:1.25rem;font-weight:700">${escapeHtml(at.aligned_temperature)}</div></div>
              <div class="diag-card"><div class="metric-lbl">异常尾部 K / N</div><div style="font-size:1.25rem;font-weight:700">${escapeHtml(at.tail_count)} / ${escapeHtml(at.total_responses)}</div><div class="diag-meta">99% 阈值 τ = ${escapeHtml(at.tail_threshold_99)}</div></div>
              <div class="diag-card"><div class="metric-lbl">超额尾部指数（非换模率）</div><div style="font-size:1.25rem;font-weight:700">${(Number(at.tail_excess ?? at.estimated_substitution_rate ?? 0) * 100).toFixed(1)}%</div><div class="diag-meta">尾部 Z-score = ${escapeHtml(at.tail_z_score)}</div></div>
            </div>
          </div>`;
        })()
      : "";

  const tokHtml =
    report.tokenizer_comparison && report.tokenizer_comparison.length
      ? `<div class="card">
          <h3 class="card-title">🔤 ${state.lang === "zh" ? "Tokenizer 差分 Token 数对比（已抵消隐藏系统提示词）" : "Differential Tokenizer Deltas"}</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>测试样本</th><th>目标增量</th><th>基准增量</th><th>差值</th><th>状态</th></tr></thead>
              <tbody>
                ${report.tokenizer_comparison
                  .map(
                    (c) => `
                  <tr>
                    <td>${escapeHtml(state.lang === "zh" ? c.label_zh : c.label_en)}</td>
                    <td>${escapeHtml(c.target_delta)}</td>
                    <td>${escapeHtml(c.ref_delta)}</td>
                    <td>${c.diff > 0 ? `+${c.diff}` : c.diff}</td>
                    <td>${c.match ? '<span class="status-chip chip-pass">吻合</span>' : '<span class="status-chip chip-fail">差异</span>'}</td>
                  </tr>
                `
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>`
      : "";

  const checks = report.layers?.find((l) => l.name === "stylometry")?.details?.checks;
  const outcome = (value) => {
    const labels = {
      pass: zh ? "符合" : "Met",
      fail: zh ? "不符合" : "Unmet",
      unknown: zh ? "无法判断" : "Unclear",
      truncated: zh ? "已截断" : "Truncated",
      empty: zh ? "空回复" : "Empty",
      error: zh ? "请求失败" : "Request failed",
      service: zh ? "服务提示" : "Service message",
    };
    return escapeHtml(Object.hasOwn(labels, value) ? labels[value] : (zh ? "未记录" : "Unrecorded"));
  };
  const checksHtml = checks?.length
    ? `<div class="card">
        <h3 class="card-title">${zh ? "行为题逐项对照" : "Behavioral observations"}</h3>
        <p class="card-hint">${zh
          ? "只检查列出的回答特征。逐项结果不参与评分或模型识别。"
          : "Only the listed properties are checked. These observations do not affect scoring or identification."}</p>
        <div class="table-wrap"><table>
          <thead><tr><th>${zh ? "检查项" : "Check"}</th><th>${zh ? "目标" : "Target"}</th><th>${zh ? "基准" : "Reference"}</th></tr></thead>
          <tbody>${checks.map((row) =>
            `<tr><td>${escapeHtml(zh ? row.label_zh : row.label_en)}</td><td>${outcome(row.target)}</td><td>${outcome(row.reference)}</td></tr>`
          ).join("")}</tbody>
        </table></div>
      </div>`
    : "";

  const hardHtml =
    report.hard_probe_comparison && report.hard_probe_comparison.length
      ? `<div class="card">
          <h3 class="card-title">🧠 ${state.lang === "zh" ? "长上下文与任务得分对比" : "Hard Anti-Routing Probe Comparison"}</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>题目</th><th>中转站得分</th><th>基准得分</th><th>差值</th><th>未通过检查项</th></tr></thead>
              <tbody>
                ${report.hard_probe_comparison
                  .map((h) => {
                    const diffPct = (h.diff * 100).toFixed(0);
                    const diffLabel = h.diff > 0 ? `+${diffPct}%` : `${diffPct}%`;
                    const fails = (h.target_checks_failed || []).join(", ") || "全部通过";
                    const tokInfo =
                      h.probe_id === "long_context_multi_needle" && h.target_prompt_tokens && h.ref_prompt_tokens
                        ? `<div style="font-size:0.74rem;color:var(--text-muted)">长文本 Token: ${escapeHtml(h.target_prompt_tokens)} vs 基准 ${escapeHtml(h.ref_prompt_tokens)}</div>`
                        : "";
                    const cls = h.diff < -0.25 ? "chip-fail" : h.target_score >= 0.99 ? "chip-pass" : "chip-warn";
                    return `
                  <tr>
                    <td>${escapeHtml(state.lang === "zh" ? h.label_zh : h.label_en)}${tokInfo}</td>
                    <td><span class="status-chip ${cls}">${(h.target_score * 100).toFixed(0)}%</span></td>
                    <td>${(h.ref_score * 100).toFixed(0)}%</td>
                    <td>${escapeHtml(diffLabel)}</td>
                    <td style="font-size:0.78rem;color:var(--text-muted)">${escapeHtml(fails)}</td>
                  </tr>`;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>`
      : "";

  const ps = report.probe_stats || {};
  const diag = ps.diagnostics;
  let diagHtml = "";
  if (diag && (diag.target || diag.official)) {
    const sideDefs = [
      ["target", state.lang === "zh" ? "中转站 / 目标接口" : "Target / Relay"],
      ["official", state.lang === "zh" ? "官方对照接口" : "Official Reference"],
    ];
    const cards = sideDefs
      .filter(([k]) => diag[k])
      .map(([k, title]) => {
        const d = diag[k];
        const ok = Boolean(d.ok) && !(d.error_count > 0 && d.error_count === d.total_calls);
        const highErr = ok && d.error_count > 0 && ((d.total_calls > 0 && d.error_count / d.total_calls >= 0.15) || report.verdict === "INCONCLUSIVE");
        const invalidAnswers = d.rejected_answers > 0 && d.usable_answers === 0;
        const warning = highErr
          ? (zh ? "预检通过 · 采样大量失败" : "Preflight OK · High Errors")
          : (zh ? "预检通过 · 无有效短答" : "Preflight OK · No usable answers");
        const chip = !ok
          ? `<span class="status-chip chip-fail">${state.lang === "zh" ? "失败" : "FAIL"}</span>`
          : highErr || invalidAnswers
            ? `<span class="status-chip chip-warn">${warning}</span>`
            : `<span class="status-chip chip-pass">${state.lang === "zh" ? "正常" : "OK"}</span>`;
        const errText = d.error || (Array.isArray(d.sample_errors) && d.sample_errors.length ? d.sample_errors[0] : "");
        const errBlock = errText ? `<div class="diag-error">${escapeHtml(errText)}</div>` : "";
        const extraCounts =
          typeof d.error_count === "number" || typeof d.empty_count === "number"
            ? `<span>错误: ${escapeHtml(d.error_count ?? 0)} · 空回复: ${escapeHtml(d.empty_count ?? 0)}</span>`
            : "";
        return `
          <div class="diag-card ${ok ? "" : "diag-card-fail"}">
            <div class="layer-head" style="margin-bottom:4px">
              <strong>${escapeHtml(title)}</strong>
              ${chip}
            </div>
            <div class="diag-meta">
              <span>接口: <code>${escapeHtml(d.api_mode || "-")}</code></span>
              <span>令牌参数: <code>${escapeHtml(d.token_param || "-")}</code></span>
              <span>思考: <code>${escapeHtml(d.reasoning_effort ?? "default")}</code></span>
              ${d.latency_ms ? `<span>延迟: ${escapeHtml(d.latency_ms)}ms</span>` : ""}
              ${extraCounts}
            </div>
            ${errBlock}
          </div>
        `;
      })
      .join("");
    diagHtml = `<div class="diag-grid">${cards}</div>`;
  }

  const exportLinks = jobId
    ? `<div style="display:flex;gap:8px;">
         <a class="btn btn-secondary btn-sm" style="text-decoration:none" href="/api/jobs/${encodeURIComponent(jobId)}/export?format=markdown">导出 Markdown 报告</a>
         <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/jobs/${encodeURIComponent(jobId)}/export?format=json">导出 JSON</a>
       </div>`
    : report.report_id
      ? `<div style="display:flex;gap:8px;">
           <a class="btn btn-secondary btn-sm" style="text-decoration:none" href="/api/history/${encodeURIComponent(report.report_id)}/export?format=markdown">导出 Markdown 报告</a>
           <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/history/${encodeURIComponent(report.report_id)}/export?format=json">导出 JSON</a>
         </div>`
      : "";

  el.innerHTML = `
    <div class="verdict-banner verdict-${escapeHtml(report.verdict)}">
      <div>
        <h2 class="verdict-title">${demoBadge}${escapeHtml(title)}</h2>
        <p class="verdict-summary">${escapeHtml(summary)}</p>
        <div style="font-size:0.8rem;color:var(--text-muted);margin-top:8px;">
          ${zh ? "请求模型" : "Requested model"} <code>${escapeHtml(report.claimed_model)}</code>
          ${refId ? ` · ${zh ? "对照模型" : "Reference"} <code>${escapeHtml(refId)}</code>` : ""}
          ${report.reference_info?.library_version ? ` · ${zh ? "签名参考库" : "Signed library"} v${escapeHtml(report.reference_info.library_version)}` : ""}
          ${report.reference_info?.matched_settings && !report.reference_info?.direct_check ? ` · ${zh ? "已按签名基准设置请求" : "Signed request settings applied"}` : ""}
          · <code>${escapeHtml(report.target_base_url)}</code>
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
    ${pairCoverage(report)}
    ${reasoningPanel(report)}
    ${taskRoutingPanel(report)}
    ${claimCheckPanel(report)}
    ${crossProviderPanel(report)}
    ${retestPanel(report)}
    ${retestContrast(report)}
    ${rejectionPanel(report)}
    ${repeatPanel(report)}
    ${settingsReviewPanel(report)}
    ${localControlPanel(report)}
    ${substitutionPanel(report)}
    ${withinProviderPanel(report)}
    ${directionalPanel(report)}
    ${promptShiftPanel(report)}
    ${siblingPanel(report)}
    ${diagHtml}
    ${redFlagsHtml}
    ${layersHtml}
    ${subgridHtml}
    ${apiTailHtml}
    ${probeJsdHtml}
    ${checksHtml}
    ${hardHtml}
    ${tokHtml}
    <div class="export-bar">
      <span>探针调用: ${escapeHtml(ps.total_calls ?? "-")} 次 · 错误: ${escapeHtml(ps.error_count ?? 0)} · 空回复: ${escapeHtml(ps.empty_count ?? 0)} · 耗时: ${escapeHtml(ps.duration_s ?? "-")}s · Token: ${escapeHtml(ps.prompt_tokens ?? 0)} in / ${escapeHtml(ps.completion_tokens ?? 0)} out</span>
      ${exportLinks}
    </div>
  `;
  if (report.reference_info?.reasoning_check || report.reference_info?.pair_review || report.reference_info?.pair_coverage) {
    const panel = el.querySelector?.(".verdict-banner");
    if (panel) pairReports.set(panel, { report, containerId, jobId });
  }
  if (scroll) el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function clearReportArea(containerId, errId) {
  const c = document.getElementById(containerId);
  if (c) {
    c.innerHTML = "";
    c.classList.add("hidden");
  }
  const e = document.getElementById(errId);
  if (e) {
    e.textContent = "";
    e.classList.add("hidden");
  }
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

function startStopwatch(prefix) {
  stopStopwatch(prefix);
  const el = document.getElementById(`${prefix}Elapsed`);
  if (!el) return;
  const started = performance.now();
  el.textContent = "00:00.0";
  _stopwatchTimers[prefix] = setInterval(() => {
    el.textContent = formatElapsed(performance.now() - started);
  }, 100);
}

function stopStopwatch(prefix) {
  if (_stopwatchTimers[prefix]) {
    clearInterval(_stopwatchTimers[prefix]);
    delete _stopwatchTimers[prefix];
  }
}

function streamJob(jobId, prefix, onDone, subtitleText) {
  const box = document.getElementById(`${prefix}Progress`);
  const txt = document.getElementById(`${prefix}ProgressText`);
  const sub = document.getElementById(`${prefix}ScannerSub`);
  if (sub && subtitleText) sub.textContent = subtitleText;
  box.classList.remove("hidden");
  setGaugeProgress(prefix, 0.02, 0, 0, "preflight");
  startStopwatch(prefix);
  box.scrollIntoView({ behavior: "smooth", block: "center" });

  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  let countdown;
  es.onmessage = async (ev) => {
    if (countdown != null) clearInterval(countdown);
    const evt = JSON.parse(ev.data);
    if (evt.type === "progress") {
      const ratio = evt.total > 0 ? Math.min(0.99, evt.done / evt.total) : 0.05;
      txt.textContent = (evt.stage === "reasoning" && state.lang === "en")
        ? "Checking model usage…" : evt.message || "处理中...";
      if (evt.pause_seconds > 0) {
        const until = performance.now() + Number(evt.pause_seconds) * 1000;
        const tick = () => {
          const left = Math.max(0, Math.ceil((until - performance.now()) / 1000));
          txt.textContent = state.lang === "zh"
            ? (left ? `第一批短答已完成，约 ${left} 秒后两端继续` : "正在开始第二批短答…")
            : (left ? `First batch complete. Both endpoints resume in about ${left}s` : "Starting the second batch…");
        };
        tick();
        countdown = setInterval(tick, 1000);
      }
      setGaugeProgress(prefix, ratio, evt.done || 0, evt.total || 0, evt.stage || "preflight");
    } else if (evt.type === "completed") {
      es.close();
      stopStopwatch(prefix);
      setGaugeProgress(prefix, 1, 1, 1, "single_token");
      const stagesWrap = document.getElementById(`${prefix}Stages`);
      if (stagesWrap) {
        stagesWrap.querySelectorAll(".stage-pill").forEach((p) => {
          p.classList.remove("active");
          p.classList.add("done");
        });
      }
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
      const data = await res.json();
      setTimeout(() => box.classList.add("hidden"), 450);
      loadHistory();
      onDone(null, data.result);
    } else if (evt.type === "failed") {
      es.close();
      stopStopwatch(prefix);
      box.classList.add("hidden");
      onDone(evt.error || "任务失败", null);
    }
  };
  es.onerror = () => {
    if (countdown != null) clearInterval(countdown);
    es.close();
    stopStopwatch(prefix);
    box.classList.add("hidden");
    onDone("连接中断，请重试。", null);
  };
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
  if (state.hideDemoHistory) filtered = filtered.filter((it) => it.mode !== "demo");
  if (state.historyFilter !== "all") filtered = filtered.filter((it) => it.verdict === state.historyFilter);

  renderHistoryChart(filtered);

  if (!filtered.length) {
    wrap.innerHTML = `<div class="alert" style="background:rgba(148,163,184,0.08);border:1px solid var(--border);color:var(--text-muted)">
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
            <td style="white-space:nowrap;font-size:0.78rem;color:var(--text-muted)">${escapeHtml(formatDateTime(it.created_at))}</td>
            <td><code>${escapeHtml(it.claimed_model)}</code></td>
            <td style="max-width:190px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:0.78rem;color:var(--text-muted)" title="${escapeHtml(it.target_base_url)}">${escapeHtml(it.target_base_url)}</td>
            <td style="font-size:0.78rem">${historyModeLabel(it)}${it.reasoning_review === true
              ? `<small class="task-routing-note">${state.lang === "zh" ? "单题建议复测" : "Retest one question"}</small>` : ""}</td>
            <td>${it.mode === "identify" ? "候选分析" : verdictBadgeShort(it.verdict)}${taskRoutingBadge(it.task_status)
              ? `<small class="task-routing-note">${taskRoutingBadge(it.task_status)}</small>` : ""}</td>
            <td>${it.identification && it.identification.level !== "unknown" ? escapeHtml(it.identification.family) : "—"}</td>
            <td>${similarityLabel(it)}</td>
            <td style="white-space:nowrap">${Number(it.duration_s || 0).toFixed(1)}s</td>
            <td style="display:flex;gap:6px;">
              <button class="btn btn-secondary btn-sm" type="button" data-view-hist="${escapeHtml(it.report_id)}">查看</button>
              <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/history/${encodeURIComponent(it.report_id)}/export?format=markdown">MD</a>
              <button class="btn btn-danger btn-sm" type="button" data-del-hist="${escapeHtml(it.report_id)}">删</button>
            </td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
  `;

  wrap.querySelectorAll("[data-view-hist]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const rid = btn.getAttribute("data-view-hist");
      const res = await fetch(`/api/history/${encodeURIComponent(rid)}`);
      if (!res.ok) return;
      const data = await res.json();
      renderReport(data.report, "historyDetailContainer", null);
    });
  });

  wrap.querySelectorAll("[data-del-hist]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const rid = btn.getAttribute("data-del-hist");
      await fetch(`/api/history/${encodeURIComponent(rid)}`, { method: "DELETE" });
      loadHistory();
    });
  });
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    state.history = data.items || [];
    renderHistoryTable();
  } catch {
    // ignore transient network errors
  }
}

// Keep the preview independent of the paid form and its credentials.
const plan = {items: [], revision: 0, result: null, download: null};

function clearPlanResult() {
  plan.revision++;
  if (batchView.info?.status !== "running" && !batchView.busy) {
    batchView.info = batchView.body = null;
    renderBatch();
  }
  document.getElementById("batchReview").disabled=true;
  plan.result = plan.download = null;
  document.getElementById("planResult").hidden = true;
  document.getElementById("planDownload").disabled = true;
  document.getElementById("planPreview").disabled = false;
}

function addPlanRow() {
  if (plan.items.length >= 100) return;
  plan.items.push({provider: "openai", model: "", depth: "standard",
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
        <input type="text" data-plan-field="model" value="${escapeHtml(item.model)}" maxlength="200" required /></label>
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
      } else {
        plan.items[index][field] = e.target.value;
      }
    }
    clearPlanResult();
  });
  form.addEventListener("submit", async e => {
    e.preventDefault();
    clearPlanResult();
    const revision = plan.revision;
    const body = JSON.stringify(planPayload(), null, 2);
    const button = document.getElementById("planPreview");
    button.disabled = true;
    try {
      const res = await fetch("/api/enrollment-plan", {
        method: "POST", headers: {"Content-Type":"application/json"}, body,
      });
      const data = await res.json();
      if (revision !== plan.revision) return;
      if (!res.ok) throw new Error(data.detail);
      plan.result = data;
      renderPlanResult();
      plan.download = body;
      download.disabled = false;
      batchButtons();
    } catch (err) {
      if (revision !== plan.revision) return;
      const box = document.getElementById("planResult");
      box.hidden = false;
      box.textContent = (state.lang === "zh" ?
        "试算失败。请检查重复型号、指纹文件冲突及输入和输出单价是否成对填写。" :
        "Preview failed. Check duplicate models, conflicting files and pairs of rates. ") + err.message;
    } finally {
      if (revision === plan.revision) button.disabled = false;
    }
  });
  download.addEventListener("click", () => {
    if (!plan.download) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([plan.download], {type: "application/json"}));
    link.download = "verityprobe-plan.json";
    link.click();
    URL.revokeObjectURL(link.href);
  });
}

// Live enrollment always uses a separately reviewed snapshot. Editing a preview
// cannot change a running batch, and neither preview nor polling starts work.
const batchView = {body: null, info: null, timer: null, revision: 0, busy: false};

function batchButtons() {
  const {info, busy} = batchView;
  const running = info?.status === "running";
  document.getElementById("batchFile").disabled = running || busy;
  document.getElementById("batchReview").disabled = running || busy || !plan.download;
  document.getElementById("batchPause").disabled = !running || busy || info?.pause_requested;
  document.getElementById("batchStart").disabled = busy || !info || running ||
    batchView.reviewedRevision !== plan.revision ||
    !info.confirmation || ["changed", "complete"].includes(info.status) ||
    info.requests + (info.rows[info.completed]?.requests || 0) > info.limit;
}

function renderBatch() {
  const data = batchView.info;
  document.getElementById("batchDetails").hidden = !data;
  batchButtons();
  if (!data) return;
  const zh = state.lang === "zh";
  const labels = {
    ready: ["尚未开始", "Ready"], running: ["采集中", "Collecting"],
    paused: ["已暂停", "Paused"], complete: ["全部完成", "Complete"],
    interrupted: ["采集中断，当前型号需要重采", "Interrupted. The unfinished model will restart"],
    missing_key: ["请先配置下一项的官方密钥", "Configure the next provider key"],
    request_limit: ["上次因请求余额不足停止", "Stopped at the previous request limit"],
    cost_limit: ["上次因试算余额不足停止", "Stopped at the previous scenario budget"],
    unpriced: ["缺少单价或输出额度", "Missing rates or output limits"],
    changed: ["本地指纹已变化，请核对", "A saved fingerprint changed. Review the file"],
    failed: ["采集失败，请核对权限、服务、样本质量和本地存储", "Check provider access, sample quality and storage"],
  };
  const phase = data.pause_requested ? (zh ? "当前型号完成后将暂停" : "Pausing after this model")
    : labels[data.status][zh ? 0 : 1];
  const price = x => x == null ? (zh ? "未知" : "Unknown") : x + " " + data.currency;
  const cap = data.budget == null ? "" : " / " + price(data.budget);
  const summary = zh
    ? `${phase}。已完成 ${data.completed}/${data.total} 项，已计请求 ${data.requests}/${data.limit}，累计试算 ${price(data.cost)}${cap}。`
    : `${phase}. ${data.completed}/${data.total} complete, ${data.requests}/${data.limit} requests, scenario cost ${price(data.cost)}${cap}.`;
  const next = data.rows[data.completed];
  const short = next && data.status !== "running" && data.requests + next.requests > data.limit;
  document.getElementById("batchStatus").textContent = summary + (short ?
    (zh ? " 下一项请求余额不足。调整总请求预算后重新试算并核对。" : " Increase the total request budget and review again.") : "");
  const bar = document.getElementById("batchProgress");
  bar.max = data.total;
  bar.value = data.completed;
  const columns = zh ? ["型号","深度","预计请求","情景费用","进度"] :
    ["Model","Depth","Planned requests","Scenario cost","Status"];
  document.getElementById("batchModels").innerHTML = `<table><thead><tr>
    ${columns.map(c=>`<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>
    ${data.rows.map((r,i)=>{
      const status = i < data.completed ? (zh ? "已完成" : "Done") :
        i === data.completed && data.status === "running" ? (zh ? "采集中" : "Active") :
        r.refresh ? (zh ? "待更新" : "Will refresh") : (zh ? "待新建" : "New");
      return `<tr><td>${escapeHtml(r.provider)}${r.api_mode && r.api_mode !== "auto" ? " (" + escapeHtml(r.api_mode) + ")" : ""} / ${escapeHtml(r.model)}</td>
        <td>${escapeHtml(r.depth)}</td><td>${r.requests}</td><td>${escapeHtml(price(r.scenario_cost))}</td>
        <td>${status}</td></tr>`;
    }).join("")}</tbody></table>`;
}

async function syncBatch(action, body = batchView.body, load = false) {
  if (!body || batchView.busy) return;
  const rev = ++batchView.revision;
  const planRevision = plan.revision;
  const old = batchView.info;
  const headers = {"Content-Type":"application/json"};
  if (action === "start") {
    if (!old?.confirmation || document.getElementById("batchStart").disabled) return;
    const updates = old.rows.slice(old.completed).filter(r=>r.refresh).length;
    const remaining = old.limit - old.requests;
    const msg = state.lang === "zh"
      ? `即将使用官方密钥采集，最多再发送 ${remaining} 次请求，涉及 ${updates} 份已有指纹更新。可能产生费用，试算金额不能限制真实扣费。确认继续？`
      : `Use official keys for up to ${remaining} more requests, refreshing ${updates} existing files? Charges may exceed the estimate.`;
    if (!confirm(msg)) return;
    headers["X-VerityProbe-Execute"] = "paid";
    headers["X-VerityProbe-Confirm"] = old.confirmation;
  } else if (action === "pause") {
    headers["X-VerityProbe-Pause"] = old.batch_id;
  }
  if (batchView.timer) clearTimeout(batchView.timer);
  batchView.busy = true;
  batchButtons();
  const error = document.getElementById("batchError");
  error.hidden = true;
  try {
    const fetchData = async op => {
      const res = await fetch("/api/enrollment-batch/" + op, {method:"POST", headers:op==="review" ?
        {"Content-Type":"application/json"} : headers, body});
      const data = await res.json();
      if (!res.ok) throw Error(data.detail || "Batch unavailable");
      return data;
    };
    if (action !== "review") await fetchData(action);
    const data = await fetchData("review");
    if (rev !== batchView.revision) return;
    if (action === "review" && planRevision !== plan.revision && old?.status !== "running") {
      batchView.info = batchView.body = null;
      return;
    }
    if (load) {
      const saved = data.plan;
      plan.items = saved.models.map(r=>({...r,input_per_million:r.input_per_million??"",
        output_per_million:r.output_per_million??""}));
      document.getElementById("planBudget").value=saved.budget??"";
      document.getElementById("planRequests").value=saved.request_budget??"";
      document.getElementById("planCurrency").value=saved.currency;
      clearPlanResult();
      renderPlanRows();
      plan.download = JSON.stringify(saved,null,2);
      document.getElementById("planDownload").disabled=false;
    }
    if (load || (action === "review" && old?.status !== "running")) {
      batchView.reviewedRevision = plan.revision;
    }
    batchView.body = body;
    batchView.info = data;
    if (data.status === "running") batchView.timer = setTimeout(()=>syncBatch("review"),1200);
    if (data.completed > (old?.completed || 0)) loadProfiles();
  } catch (err) {
    if (rev !== batchView.revision) return;
    batchView.info = null;
    error.hidden = false;
    error.textContent = (state.lang === "zh" ? "操作未确认。请重新核对进度，后台任务可能仍在运行。" :
      "Check progress again. A background batch may still be running. ") + err.message;
  } finally {
    batchView.busy = false;
    renderBatch();
  }
}

function setupBatch() {
  document.getElementById("batchReview").addEventListener("click",()=>syncBatch("review",plan.download));
  document.getElementById("batchStart").addEventListener("click",()=>syncBatch("start"));
  document.getElementById("batchPause").addEventListener("click",()=>syncBatch("pause"));
  document.getElementById("batchFile").addEventListener("change",async e=>{
    const file=e.target.files[0];
    if (!file) return;
    e.target.value="";
    try {
      const content=await file.text();
      if (!content.trim()) throw Error("Empty plan");
      await syncBatch("review",content,true);
    } catch {
      batchView.info = null;
      const error=document.getElementById("batchError");
      error.hidden=false;
      error.textContent=state.lang==="zh" ? "无法读取计划文件。" : "Cannot read the plan file.";
      renderBatch();
    }
  });
  batchButtons();
}

// Event Wiring
document.addEventListener("DOMContentLoaded", () => {
  for (const id of ["vOffPreset", "ePreset"]) {
    document.getElementById(id).addEventListener("change", syncOfficialModes);
  }
  loadPresets();
  loadProfiles();
  loadHistory();

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistory);
  document.getElementById("clearHistoryBtn").addEventListener("click", async () => {
    if (!state.history.length) return;
    if (!confirm("确定清空所有本地鉴定历史记录吗？")) return;
    await fetch("/api/history", { method: "DELETE" });
    clearReportArea("historyDetailContainer", "verifyError");
    loadHistory();
  });
  document.querySelectorAll("[data-hfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hfilter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.historyFilter = btn.getAttribute("data-hfilter");
      renderHistoryTable();
    });
  });
  document.getElementById("hideDemoHistory").addEventListener("change", (e) => {
    state.hideDemoHistory = Boolean(e.target.checked);
    renderHistoryTable();
  });

  document.getElementById("langToggle").addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    applyLang();
    document.querySelectorAll(".verdict-banner").forEach((panel) => {
      const saved = pairReports.get(panel);
      if (saved) renderReport(saved.report, saved.containerId, saved.jobId, false);
    });
    if (state.history.length) renderHistoryTable();
  });

  document.querySelectorAll('input[name="vMode"]').forEach((r) => {
    r.addEventListener("change", () => {
      document.getElementById("liveAbOptions").classList.toggle("hidden", r.value !== "live_ab" || !r.checked);
    });
  });

  const depth = document.getElementById("vDepth");
  const enrollment = document.getElementById("vEnrollment");
  const focused = document.getElementById("vFocus");
  const burst = document.getElementById("vBurst");
  const split = document.getElementById("vSplitDelay");
  const contrast = document.getElementById("vContrast");
  const pool = document.getElementById("vPool");
  const syncDepthOptions = () => {
    renderContrastProfiles();
    focused.disabled = depth.value !== "standard";
    if (focused.disabled) focused.checked = false;
    document.getElementById("vFocusOption").classList.toggle("hidden", focused.disabled);
    enrollment.disabled = burst.disabled = split.disabled = depth.value === "quick";
    if (split.disabled) split.value = "0";
    document.getElementById("vSplitOption").classList.toggle("hidden", split.disabled);
    pool.disabled = enrollment.disabled || !enrollment.checked;
    if (pool.disabled) pool.checked = false;
    document.getElementById("vPoolOption").classList.toggle("hidden", pool.disabled);
    document.getElementById("vEnrollmentOption").classList.toggle("hidden", enrollment.disabled);
    document.getElementById("vBurstOption").classList.toggle("hidden", burst.disabled);
  };
  enrollment.addEventListener("change", syncDepthOptions);
  depth.addEventListener("change", syncDepthOptions);
  syncDepthOptions();

  const bench = typeof workbench !== "undefined" ? workbench : null;
  bench?.setup();

  // Demo buttons
  document.querySelectorAll("[data-demo]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const scenario = btn.getAttribute("data-demo");
      bench?.startSingle();
      const errBox = document.getElementById("verifyError");
      clearReportArea("reportContainer", "verifyError");
      btn.disabled = true;
      try {
        const res = await fetch("/api/demo", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scenario, depth: "standard" }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Demo failed");
        loadHistory();
        renderReport(data.report, "reportContainer", data.job_id);
      } catch (err) {
        errBox.textContent = err.message;
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        bench?.finishSingle();
      }
    });
  });

  // Verify form
  document.getElementById("verifyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("verifyError");
    const btn = document.getElementById("verifySubmitBtn");
    const mode = document.querySelector('input[name="vMode"]:checked').value;
    const options = {
      mode,
      depth: document.getElementById("vDepth").value,
      focused: mode === "live_ab" && !focused.disabled && focused.checked,
      contrast_profile: mode === "live_ab" && !contrast.disabled && depth.value !== "quick" && contrast.value ? contrast.value : null,
      check_bursts: mode === "live_ab" && !burst.disabled && burst.checked,
      split_delay: mode === "live_ab" && !split.disabled ? Number(split.value) : 0,
      pool_history: mode === "live_ab" && enrollment.checked && !pool.disabled && pool.checked,
      use_enrollment: mode === "live_ab" && !enrollment.disabled && enrollment.checked,
      adaptive: mode === "live_ab" && document.getElementById("vAdaptive").checked,
      repeat_check: mode === "registry" && depth.value === "standard" &&
        !!document.getElementById("vRepeatCheck")?.checked,
      review_one_missing: mode === "registry" && depth.value === "standard" &&
        !!document.getElementById("vRepeatCheck")?.checked &&
        !!document.getElementById("vReviewOneMissing")?.checked,
      direct_check: mode === "registry" && depth.value === "standard" &&
        !!document.getElementById("vDirectCheck")?.checked,
      match_settings: mode === "registry" && depth.value === "standard" &&
        !!document.getElementById("vMatchSettings")?.checked,
    };
    if (bench?.isBatch()) return bench.submit(options);
    bench?.startSingle();
    clearReportArea("reportContainer", "verifyError");
    btn.disabled = true;
    const targetUrl = document.getElementById("vBaseUrl").value;
    const targetModel = document.getElementById("vModel").value;
    const offPreset = document.getElementById("vOffPreset").value;
    try {
      const res = await fetch("/api/jobs/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_base_url: targetUrl,
          target_api_key: document.getElementById("vApiKey").value,
          target_model: targetModel,
          ...targetProtocol(document.getElementById("vProvider").value),
          official_preset: offPreset,
          official_api_mode: mode === "live_ab" ? officialMode(offPreset, "vOffApiMode") : "auto",
          official_api_key: mode === "live_ab" ? document.getElementById("vOffKey").value : "",
          official_model: document.getElementById("vOffModel").value,
          ...options,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to start job");
      const subText = mode === "live_ab" ? `${targetModel} ⇄ 官方 ${offPreset}` : `${targetModel} ⇄ ${I18N[state.lang].mode_reg_title}`;
      streamJob(
        data.job_id,
        "verify",
        (err, result) => {
          btn.disabled = false;
          bench?.finishSingle();
          if (err) {
            errBox.textContent = err;
            errBox.classList.remove("hidden");
          } else {
            renderReport(result, "reportContainer", data.job_id);
          }
        },
        subText
      );
    } catch (err) {
      btn.disabled = false;
      bench?.finishSingle();
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });

  // Fetch official models
  document.getElementById("fetchModelsBtn").addEventListener("click", async () => {
    const presetId = document.getElementById("ePreset").value;
    const resultBox = document.getElementById("enrollResult");
    resultBox.classList.add("hidden");
    try {
      const res = await fetch("/api/provider-models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset_id: presetId, api_key: state.server ? document.getElementById("eKey").value : "" }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Fetch failed");
      if (presetId !== document.getElementById("ePreset").value) return;
      const dl = document.getElementById("eModelList");
      dl.innerHTML = (data.models || []).map((m) => `<option value="${escapeHtml(m)}"></option>`).join("");
      resultBox.className = "alert alert-ok";
      resultBox.textContent = data.warning || `已拉取 ${(data.models || []).length} 个官方模型，可在输入框下拉选择。`;
      resultBox.classList.remove("hidden");
    } catch (err) {
      resultBox.className = "alert alert-error";
      resultBox.textContent = err.message;
      resultBox.classList.remove("hidden");
    }
  });

  setupEnrollmentPlan();
  setupBatch();

  // Enroll form
  document.getElementById("enrollForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("enrollSubmitBtn");
    const resultBox = document.getElementById("enrollResult");
    resultBox.classList.add("hidden");
    btn.disabled = true;
    try {
      const res = await fetch("/api/jobs/enroll", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset_id: document.getElementById("ePreset").value,
          api_key: state.server ? document.getElementById("eKey").value : "",
          api_mode: officialMode(document.getElementById("ePreset").value, "eApiMode"),
          model: document.getElementById("eModel").value,
          depth: document.getElementById("eDepth").value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Enroll failed");
      if (state.server) document.getElementById("eKey").value = "";
      streamJob(data.job_id, "enroll", (err, result) => {
        btn.disabled = false;
        if (err) {
          resultBox.className = "alert alert-error";
          resultBox.textContent = err;
        } else {
          resultBox.className = "alert alert-ok";
          resultBox.textContent = `✅ 采集成功！指纹 ID: ${result.profile_id}（已保存至 ${result.saved_path}，不含任何 API Key）`;
          loadProfiles();
        }
        resultBox.classList.remove("hidden");
      });
    } catch (err) {
      btn.disabled = false;
      resultBox.className = "alert alert-error";
      resultBox.textContent = err.message;
      resultBox.classList.remove("hidden");
    }
  });

  document.getElementById("auditLibraryBtn").addEventListener("click", runLibraryAudit);

  // Registry refresh
  document.getElementById("refreshProfilesBtn").addEventListener("click", loadProfiles);

  // Identify form
  const identifyDepth = document.getElementById("iDepth");
  const recheck = document.getElementById("iRecheck");
  const pair = document.getElementById("iPair");
  const usage = document.getElementById("iReasoning");
  const iProvider = document.getElementById("iProvider");
  const syncRecheck = () => {
    const supported = identifyDepth.value === "standard" && iProvider.value !== "chat_completions";
    pair.disabled = !supported;
    if (!supported) pair.checked = false;
    document.getElementById("iPairOption").classList.toggle("hidden", !supported);
    syncPairHint();
    recheck.disabled = identifyDepth.value === "quick" || pair.checked;
    if (recheck.disabled) recheck.checked = false;
    document.getElementById("iRecheckOption").classList.toggle("hidden", recheck.disabled);
  };
  identifyDepth.addEventListener("change", syncRecheck);
  pair.addEventListener("change", syncRecheck);
  iProvider.addEventListener("change", () => {
    if (usage) usage.checked = false;
    syncRecheck();
  });
  syncRecheck();
  document.getElementById("identifyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("identifySubmitBtn");
    const errBox = document.getElementById("identifyError");
    clearReportArea("identifyReportContainer", "identifyError");
    btn.disabled = true;
    const targetModel = document.getElementById("iModel").value;
    try {
      const res = await fetch("/api/jobs/identify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target_base_url: document.getElementById("iBaseUrl").value,
          target_api_key: document.getElementById("iApiKey").value,
          ...targetProtocol(document.getElementById("iProvider").value),
          target_model: targetModel,
          depth: identifyDepth.value,
          recheck_siblings: !pair.checked && identifyDepth.value !== "quick" && recheck.checked,
          signed_pair: !pair.disabled && pair.checked,
          ...(usage && !usage.disabled && usage.checked && pair.checked
            ? (["anthropic","gemini"].includes(iProvider.value) ? {usage_check:true} : {reasoning_check:true})
            : {}),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Identify failed");
      streamJob(
        data.job_id,
        "identify",
        (err, result) => {
          btn.disabled = false;
          if (err) {
            errBox.textContent = err;
            errBox.classList.remove("hidden");
          } else {
            renderReport(result, "identifyReportContainer", data.job_id);
          }
        },
        `溯源识别: ${targetModel}`
      );
    } catch (err) {
      btn.disabled = false;
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  });
});
