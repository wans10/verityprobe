const state = {
  lang: "zh",
  presets: [],
  profiles: [],
  history: [],
  historyFilter: "all",
  hideDemoHistory: false,
  lastJobId: null,
};

const STAGE_ORDER = ["preflight", "tokenizer", "stylometry", "hard_probes", "single_token"];
const GAUGE_ARC_LEN = 374;
const _stopwatchTimers = {};

const I18N = {
  zh: {
    subtitle: "黑盒 LLM API 真伪鉴定 · 家族识别 · 精确模型 ID 溯源",
    privacy_pill: "🔒 仅本地 127.0.0.1 运行 · 官Key绝不上传",
    tab_verify: "真伪鉴定",
    tab_enroll: "官Key指纹采集",
    tab_registry: "指纹库与溯源识别",
    tab_history: "结果历史记录",
    hist_title: "结果历史记录",
    hist_desc: "自动保存每次鉴定与溯源报告到本机（绝不含 API Key），重启服务后依然可回看与导出。",
    demo_title: "✨ 还没有填 Key？一键试跑模拟演示",
    demo_desc: "1 秒体验完整五层取证报告（清楚标注为模拟数据，绝不混入正式指纹库）",
    demo_gpt_ds: "GPT 冒充 DeepSeek",
    demo_claude_kimi: "Claude 冒充 Kimi",
    demo_partial: "25% 掺假偷换 (API-TAIL)",
    demo_genuine: "真实官方模型",
    verify_form_title: "检测中转站接口",
    verify_form_hint: "不需要懂技术：填入中转站给你的地址、Key 和它宣称的模型名称即可。",
    lbl_base_url: "中转站 API 地址 (Base URL)",
    lbl_api_key: "中转站 API Key",
    lbl_protocol: "接口协议",
    lbl_claimed_model: "宣称的模型名称",
    mode_ab_title: "官Key实时双盲对照（推荐）",
    mode_ab_desc: "同时测中转站和官方接口，无需提前建库，还能直接校验模型名是否真实存在",
    mode_reg_title: "本地指纹库比对",
    mode_reg_desc: "只调用中转站，与已采集的官方基准指纹对比（省官方额度）",
    lbl_off_provider: "官方对照厂商",
    lbl_off_model: "官方模型 ID（可选）",
    lbl_off_key: "官方 API Key（若已保存可留空）",
    lbl_depth: "检测深度",
    btn_start_verify: "开始鉴定",
    why_title: "为什么问“你是谁”没用？",
    why_p1: "不良中转站只需要在后端加一句隐藏的系统提示词（例如“你是 GPT-6.2，严禁提及 DeepSeek”），就能轻松骗过所有自我认知提问。",
    m1_title: "单 Token 概率分布指纹",
    m1_desc: "让模型回答随机数字、颜色、成语等极短问题，统计其概率偏好（JSD 散度）。成本极低且极难伪造。",
    m2_title: "差分 Tokenizer 词表探针",
    m2_desc: "用“长文本减基准文本”抵消掉中转站隐藏的系统提示词，直接戳穿底层词表差异。",
    m3_title: "风格特征与官方名单校验",
    m3_desc: "检查排版习惯、协议 ID 前缀，并直接核实宣称的模型 ID 在官方接口是否存在。",
    m4_title: "高难度防分流探针（专破偷梁换柱）",
    m4_desc: "包含 ~2800 Token 长上下文多针计算、反直觉变体逻辑陷阱、6 重严格约束与异步代码 Bug 审计，专门揭穿“短题走真模型、长题/难题偷换便宜模型”的狡猾中转站。",
    m5_title: "API-TAIL 掺假尾部审计 (arXiv:2610.36801)",
    m5_desc: "结合 Shadow API 实证审计 (arXiv:2603.01919)，先用温度对齐吸收正常调温差异，再精准捕获小比例掺假偷换与同题多后端 Token 抖动。",
    enroll_title: "官Key安全托管与官方指纹采集",
    enroll_desc: "你提供的官方 Key 只会保存在本机 ~/.modelprint/keys.json（权限 0600），绝不会上传到任何服务器，也绝不会写入开源指纹 JSON 文件。",
    enroll_action_title: "一键采集官方基准指纹",
    lbl_provider: "官方厂商",
    lbl_model_id: "官方模型 ID",
    reg_title: "本地与官方指纹库",
    reg_desc: "导出 JSON 即可提交 Pull Request，为开源社区贡献真实官方基准指纹（不含任何密钥）。",
    identify_title: "未知模型溯源识别（Stage 2 & 3）",
    identify_desc: "不知道接口背后到底是 Qwen、Kimi、GLM、Doubao 还是 DeepSeek？运行溯源识别，系统会自动匹配指纹库给出概率排名。",
  },
  en: {
    subtitle: "Black-box LLM API Verification · Family ID · Exact Model Attribution",
    privacy_pill: "🔒 Local 127.0.0.1 only · Official keys never leave this machine",
    tab_verify: "Verify Relay",
    tab_enroll: "Official Key & Enroll",
    tab_registry: "Registry & Identify",
    tab_history: "Results History",
    hist_title: "Results History",
    hist_desc: "Every verification report is saved locally (zero API keys) and remains viewable & exportable across restarts.",
    demo_title: "✨ No API key handy? Run an instant demo",
    demo_desc: "Preview the full 5-layer forensic report in 1 second (clearly marked simulated data)",
    demo_gpt_ds: "GPT spoofed as DeepSeek",
    demo_claude_kimi: "Claude spoofed as Kimi",
    demo_partial: "25% Mixed Spoof (API-TAIL)",
    demo_genuine: "Genuine Official Model",
    verify_form_title: "Audit a Relay Endpoint",
    verify_form_hint: "Enter the relay Base URL, API key, and claimed model name.",
    lbl_base_url: "Relay API Base URL",
    lbl_api_key: "Relay API Key",
    lbl_protocol: "Protocol",
    lbl_claimed_model: "Claimed Model Name",
    mode_ab_title: "Live Official Key A/B Duel (Recommended)",
    mode_ab_desc: "Probes both relay and official endpoint simultaneously and verifies model ID existence.",
    mode_reg_title: "Local Registry Verification",
    mode_reg_desc: "Probes only the relay and compares against enrolled official fingerprints.",
    lbl_off_provider: "Official Provider",
    lbl_off_model: "Official Model ID (Optional)",
    lbl_off_key: "Official API Key (Optional if saved)",
    lbl_depth: "Scan Depth",
    btn_start_verify: "Start Verification",
    why_title: "Why asking 'Who are you?' fails",
    why_p1: "Relays simply inject a hidden system prompt instructing the backend model to lie about its identity.",
    m1_title: "Single-Token Distribution (JSD)",
    m1_desc: "Measures cheap 1-token statistical preferences across numbers, colors, and idioms.",
    m2_title: "Differential Tokenizer Probing",
    m2_desc: "Subtracts a baseline prompt length to cancel hidden system prompts and expose vocab mismatches.",
    m3_title: "Stylometry & Model List Check",
    m3_desc: "Checks formatting habits, ID prefixes, and whether the claimed model ID actually exists.",
    m4_title: "Hard Anti-Routing Probes",
    m4_desc: "Runs ~2800-token multi-needle recall, adversarial logic traps, 6-constraint JSON, and async code bug audits to catch dynamic downgrading.",
    m5_title: "API-TAIL Partial Spoof Audit (arXiv:2610.36801)",
    m5_desc: "Informed by Shadow API audits (arXiv:2603.01919): aligns effective temperature to ignore honest decoding tweaks while exposing mixed-backend substitution tails.",
    enroll_title: "Official API Keys & Fingerprint Enrollment",
    enroll_desc: "Keys are stored locally at ~/.modelprint/keys.json (0600) and never written into fingerprint JSONs.",
    enroll_action_title: "Enroll an Official Reference Fingerprint",
    lbl_provider: "Official Provider",
    lbl_model_id: "Official Model ID",
    reg_title: "Local & Official Fingerprint Registry",
    reg_desc: "Export any profile JSON to open a PR and contribute genuine official baselines.",
    identify_title: "Unknown Model Identification (Stage 2 & 3)",
    identify_desc: "Rank closest families (Qwen, Kimi, GLM, Doubao, DeepSeek, etc.) and exact model IDs.",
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
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "registry") loadProfiles();
  if (tabName === "history") loadHistory();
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
}

function renderProviderCards() {
  const wrap = document.getElementById("providerCards");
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
  state.presets = data.providers || [];
  renderProviderDropdowns();
  renderProviderCards();
}

async function loadProfiles() {
  const res = await fetch("/api/profiles");
  const data = await res.json();
  state.profiles = data.profiles || [];
  const wrap = document.getElementById("profilesTableWrap");
  if (!state.profiles.length) {
    wrap.innerHTML = `<div class="alert" style="background:rgba(148,163,184,0.08);border:1px solid var(--border);color:var(--text-muted)">
      ${state.lang === "zh"
        ? "暂无真实官方基准指纹。请先在“官Key指纹采集”页录入 Claude / OpenAI / Gemini / Grok 等官方模型指纹。"
        : "No enrolled official fingerprints yet. Use the Official Key & Enroll tab to collect baselines."}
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
            <td>${p.has_tokenizer ? "✓" : "—"}</td>
            <td><span class="status-chip chip-pass">${escapeHtml(p.source)}</span></td>
            <td style="display:flex;gap:6px;">
              <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/profiles/${encodeURIComponent(p.profile_id)}/download">导出 JSON</a>
              ${p.source === "user" ? `<button class="btn btn-danger btn-sm" data-del-profile="${escapeHtml(p.profile_id)}">删除</button>` : ""}
            </td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
  `;
  wrap.querySelectorAll("[data-del-profile]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pid = btn.getAttribute("data-del-profile");
      if (!confirm(`确定删除指纹 ${pid} 吗？`)) return;
      await fetch(`/api/profiles/${encodeURIComponent(pid)}`, { method: "DELETE" });
      loadProfiles();
    });
  });
}

function verdictText(verdict) {
  const map = {
    VERIFIED_GENUINE: { zh: "✅ 通过鉴定 · 与官方一致", en: "✅ VERIFIED GENUINE" },
    SUSPICIOUS_MODIFIED: { zh: "⚠️ 疑似套壳修改 / 混用", en: "⚠️ SUSPICIOUS / MODIFIED" },
    FAKE_SPOOFED: { zh: "🚨 高度疑似假模型", en: "🚨 LIKELY SPOOFED / FAKE" },
    INCONCLUSIVE: { zh: "❓ 证据不足", en: "❓ INCONCLUSIVE" },
  };
  return (map[verdict] || { zh: verdict, en: verdict })[state.lang];
}

function renderReport(report, containerId, jobId) {
  const el = document.getElementById(containerId);
  el.classList.remove("hidden");

  const summary = state.lang === "zh" ? report.summary_zh : report.summary_en;
  const demoBadge = report.mode === "demo" ? `<span class="demo-tag">模拟演示 / DEMO</span>` : "";

  const redFlagsHtml =
    report.red_flags && report.red_flags.length
      ? `<div class="red-flag-box">
          <h4>🚨 异常告警 (Red Flags)</h4>
          <ul>${report.red_flags.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>
        </div>`
      : "";

  const layerNames = {
    single_token: state.lang === "zh" ? "单 Token 概率分布 (JSD)" : "Single-Token Distribution",
    tokenizer: state.lang === "zh" ? "差分 Tokenizer 指纹" : "Differential Tokenizer",
    hard_probes: state.lang === "zh" ? "高难度防分流探针" : "Hard Anti-Routing Probes",
    api_tail: state.lang === "zh" ? "API-TAIL 掺假尾部审计" : "API-TAIL Likelihood Tail",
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
          <h3 class="card-title">🎯 ${state.lang === "zh" ? "它真正可能是哪个家族？" : "Most Likely Model Family"}</h3>
          ${report.closest_families
            .map((f, idx) => {
              const pct = (f.probability * 100).toFixed(1);
              return `
                <div class="bar-row">
                  <span>#${idx + 1} ${escapeHtml(state.lang === "zh" ? f.label_zh : f.label_en)}</span>
                  <div class="bar-track"><div class="bar-fill ${idx === 0 ? "bar-fill-ok" : ""}" style="width:${Math.max(2, f.probability * 100)}%"></div></div>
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
          <h3 class="card-title">🔎 ${state.lang === "zh" ? "最接近的具体模型 ID" : "Closest Model IDs"}</h3>
          ${report.closest_models
            .map((m, idx) => {
              const pct = (m.posterior_prob * 100).toFixed(1);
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

  const subgridHtml = famHtml || modelHtml ? `<div class="report-subgrid">${famHtml}${modelHtml}</div>` : "";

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
            ? `<span class="status-chip chip-fail">${state.lang === "zh" ? "检出掺假尾部" : "SUBSTITUTION SUSPECT"}</span>`
            : `<span class="status-chip chip-pass">${state.lang === "zh" ? "尾部正常" : "NORMAL"}</span>`;
          return `<div class="card">
            <div class="layer-head">
              <h3 class="card-title" style="margin:0">📈 ${state.lang === "zh" ? "API-TAIL 温度对齐似然尾部审计（arXiv:2610.36801）" : "API-TAIL Likelihood Tail Audit"}</h3>
              ${badge}
            </div>
            <div class="diag-grid" style="margin-top:12px;margin-bottom:0">
              <div class="diag-card"><div class="metric-lbl">对齐温度 T̂</div><div style="font-size:1.25rem;font-weight:700">${escapeHtml(at.aligned_temperature)}</div></div>
              <div class="diag-card"><div class="metric-lbl">异常尾部 K / N</div><div style="font-size:1.25rem;font-weight:700">${escapeHtml(at.tail_count)} / ${escapeHtml(at.total_responses)}</div><div class="diag-meta">99% 阈值 τ = ${escapeHtml(at.tail_threshold_99)}</div></div>
              <div class="diag-card"><div class="metric-lbl">估算掺假比例 ρ̂</div><div style="font-size:1.25rem;font-weight:700">${(Number(at.estimated_substitution_rate || 0) * 100).toFixed(1)}%</div><div class="diag-meta">尾部 Z-score = ${escapeHtml(at.tail_z_score)}</div></div>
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
              <thead><tr><th>测试样本</th><th>目标增量</th><th>官方增量</th><th>差值</th><th>状态</th></tr></thead>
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

  const hardHtml =
    report.hard_probe_comparison && report.hard_probe_comparison.length
      ? `<div class="card">
          <h3 class="card-title">🧠 ${state.lang === "zh" ? "高难度防分流题逐题对比（专抓“短题真模型、长题/难题偷换”）" : "Hard Anti-Routing Probe Comparison"}</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>题目</th><th>中转站得分</th><th>官方得分</th><th>差值</th><th>未通过检查项</th></tr></thead>
              <tbody>
                ${report.hard_probe_comparison
                  .map((h) => {
                    const diffPct = (h.diff * 100).toFixed(0);
                    const diffLabel = h.diff > 0 ? `+${diffPct}%` : `${diffPct}%`;
                    const fails = (h.target_checks_failed || []).join(", ") || "全部通过";
                    const tokInfo =
                      h.probe_id === "long_context_multi_needle" && h.target_prompt_tokens && h.ref_prompt_tokens
                        ? `<div style="font-size:0.74rem;color:var(--text-muted)">长文本 Token: ${escapeHtml(h.target_prompt_tokens)} vs 官方 ${escapeHtml(h.ref_prompt_tokens)}</div>`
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
        const chip = ok
          ? `<span class="status-chip chip-pass">${state.lang === "zh" ? "正常" : "OK"}</span>`
          : `<span class="status-chip chip-fail">${state.lang === "zh" ? "失败" : "FAIL"}</span>`;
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
        <h2 class="verdict-title">${demoBadge}${escapeHtml(verdictText(report.verdict))}</h2>
        <p class="verdict-summary">${escapeHtml(summary)}</p>
        <div style="font-size:0.8rem;color:var(--text-muted);margin-top:8px;">
          宣称模型: <code>${escapeHtml(report.claimed_model)}</code> · 目标: <code>${escapeHtml(report.target_base_url)}</code>
        </div>
      </div>
      <div class="verdict-metrics">
        <div class="metric-pill">
          <div class="metric-val">${report.confidence.toFixed(1)}%</div>
          <div class="metric-lbl">${state.lang === "zh" ? "置信度" : "Confidence"}</div>
        </div>
        <div class="metric-pill">
          <div class="metric-val">${(report.composite_similarity * 100).toFixed(1)}%</div>
          <div class="metric-lbl">${state.lang === "zh" ? "相似度" : "Similarity"}</div>
        </div>
      </div>
    </div>
    ${diagHtml}
    ${redFlagsHtml}
    ${layersHtml}
    ${subgridHtml}
    ${apiTailHtml}
    ${probeJsdHtml}
    ${hardHtml}
    ${tokHtml}
    <div class="export-bar">
      <span>探针调用: ${escapeHtml(ps.total_calls ?? "-")} 次 · 错误: ${escapeHtml(ps.error_count ?? 0)} · 空回复: ${escapeHtml(ps.empty_count ?? 0)} · 耗时: ${escapeHtml(ps.duration_s ?? "-")}s · Token: ${escapeHtml(ps.prompt_tokens ?? 0)} in / ${escapeHtml(ps.completion_tokens ?? 0)} out</span>
      ${exportLinks}
    </div>
  `;
  el.scrollIntoView({ behavior: "smooth", block: "start" });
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
  es.onmessage = async (ev) => {
    const evt = JSON.parse(ev.data);
    if (evt.type === "progress") {
      const ratio = evt.total > 0 ? Math.min(0.99, evt.done / evt.total) : 0.05;
      txt.textContent = evt.message || "处理中...";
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
    es.close();
    stopStopwatch(prefix);
    box.classList.add("hidden");
    onDone("连接中断，请重试。", null);
  };
}

function verdictBadgeShort(verdict) {
  const m = {
    VERIFIED_GENUINE: { cls: "chip-pass", zh: "真模型", en: "GENUINE" },
    SUSPICIOUS_MODIFIED: { cls: "chip-warn", zh: "疑似修改", en: "SUSPICIOUS" },
    FAKE_SPOOFED: { cls: "chip-fail", zh: "假模型", en: "SPOOFED" },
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
  if (!items.length) {
    wrap.classList.add("hidden");
    chart.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  const ordered = [...items].reverse(); // oldest -> newest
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
    const sim = Math.max(0, Math.min(1, Number(it.composite_similarity || 0)));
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
      ? `<polyline fill="none" stroke="rgba(99,102,241,0.75)" stroke-width="2.2" points="${pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}" />`
      : "";

  const circles = pts
    .map((p) => {
      const tip = `${formatDateTime(p.it.created_at)} | ${p.it.claimed_model} | ${(p.sim * 100).toFixed(1)}%`;
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="5" fill="${colorOf(p.it.verdict)}" stroke="#0b1020" stroke-width="1.5"><title>${escapeHtml(tip)}</title></circle>`;
    })
    .join("");

  chart.innerHTML = `<svg class="history-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${gridLines}${polyline}${circles}</svg>`;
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
          <th>置信度</th>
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
            <td style="font-size:0.78rem">${it.mode === "demo" ? "模拟" : it.mode === "live_ab" ? "实时双盲" : it.mode === "identify" ? "溯源" : "指纹库"}</td>
            <td>${verdictBadgeShort(it.verdict)}</td>
            <td>${Number(it.confidence || 0).toFixed(1)}%</td>
            <td>${(Number(it.composite_similarity || 0) * 100).toFixed(1)}%</td>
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

// Event Wiring
document.addEventListener("DOMContentLoaded", () => {
  loadPresets();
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
  });

  document.querySelectorAll('input[name="vMode"]').forEach((r) => {
    r.addEventListener("change", () => {
      document.getElementById("liveAbOptions").classList.toggle("hidden", r.value !== "live_ab" || !r.checked);
    });
  });

  // Demo buttons
  document.querySelectorAll("[data-demo]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const scenario = btn.getAttribute("data-demo");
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
      }
    });
  });

  // Verify form
  document.getElementById("verifyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = document.getElementById("verifyError");
    const btn = document.getElementById("verifySubmitBtn");
    clearReportArea("reportContainer", "verifyError");
    btn.disabled = true;

    const mode = document.querySelector('input[name="vMode"]:checked').value;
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
          target_provider: document.getElementById("vProvider").value,
          mode,
          official_preset: offPreset,
          official_api_key: document.getElementById("vOffKey").value,
          official_model: document.getElementById("vOffModel").value,
          depth: document.getElementById("vDepth").value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to start job");
      const subText = mode === "live_ab" ? `${targetModel} ⇄ 官方 ${offPreset}` : `${targetModel} ⇄ 本地指纹库`;
      streamJob(
        data.job_id,
        "verify",
        (err, result) => {
          btn.disabled = false;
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
        body: JSON.stringify({ preset_id: presetId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Fetch failed");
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
          model: document.getElementById("eModel").value,
          depth: document.getElementById("eDepth").value,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Enroll failed");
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

  // Registry refresh
  document.getElementById("refreshProfilesBtn").addEventListener("click", loadProfiles);

  // Identify form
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
          target_model: targetModel,
          depth: document.getElementById("iDepth").value,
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
