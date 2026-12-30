/* A batch has one fixed axis. Only job IDs survive a refresh in the current tab. */
const workbench = (() => {
  const $ = (id) => document.getElementById(id);
  const t = (zh, en) => (state.lang === "zh" ? zh : en);
  const icon = (name) => `<svg class="ico" aria-hidden="true"><use href="#ic-${name}"/></svg>`;
  const value = (id) => $(id).value.trim();
  const layout = () => document.querySelector('input[name="layout"]:checked').value;
  const live = () => document.querySelector('input[name="vMode"]:checked').value === "live_ab";
  const isBatch = () => layout() !== "single";
  const rowsOf = (kind) => [...$(kind === "models" ? "modelRows" : "endpointRows").children];
  const field = (row, name) => row.querySelector(`[data-input="${name}"]`);
  const taskKey = "verityprobe.activeJobs";
  const limit = 20;
  let serial = 0,
    busy = false,
    ready = false,
    online = null,
    results = [],
    selected = -1;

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
    for (const input of group.querySelectorAll("input, select, button")) input.disabled = !visible;
  }

  function inputField(id, key, label, type, placeholder, extra = "") {
    const eye =
      type === "password"
        ? `<button type="button" class="reveal" aria-pressed="false">${icon("eye")}</button>`
        : "";
    return `<div class="field"><label for="${id}" data-label="${key}">${label}</label>
      <div class="control"><input type="${type}" id="${id}" data-input="${key}" autocomplete="off" spellcheck="false"
        placeholder="${placeholder}" ${extra}>${eye}</div></div>`;
  }

  function selectField(id, key, label, source) {
    return `<div class="field"><label for="${id}" data-label="${key}">${label}</label>
      <select id="${id}" data-input="${key}">${$(source).innerHTML}</select></div>`;
  }

  function add(kind) {
    const model = kind === "models";
    const id = `target${++serial}-`;
    const row = document.createElement("div");
    row.className = "target-row";
    row.innerHTML = `<div class="target-row-title"><span></span>
      <button type="button" class="quiet-btn" data-remove>${icon("trash")}</button></div>
      <div class="field-grid">
        ${
          model
            ? inputField(id + "model", "model", "", "text", "", "required")
            : inputField(id + "url", "url", "", "url", "https://", "required")
        }
        ${model ? "" : inputField(id + "key", "key", "", "password", "")}
        ${selectField(id + "protocol", "protocol", "", "vProvider")}
        ${
          model
            ? inputField(id + "ref", "ref", "", "text", "", "list=enrolledModels") +
              selectField(id + "preset", "preset", "", "vOffPreset")
            : ""
        }
      </div>`;
    $(model ? "modelRows" : "endpointRows").append(row);
    targetFields.addRow(row, model);
    return row;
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
        holder.innerHTML = inputField("official-" + id, "official", "", "password", "") + mode;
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

  function presets() {
    if (!ready) return;
    targetFields.reload();
    for (const row of rowsOf("models")) {
      const select = field(row, "preset");
      const value = select.value || "openai";
      select.innerHTML = $("vOffPreset").innerHTML;
      select.value = value;
    }
    refresh();
  }

  // Plan from the active fields each time. Never capture a key, submit a job or change a URL.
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
    reasons.push(t("可能增加用量。应用后仍需点击开始核验。", "Usage may increase. Start verification separately."));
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
      `指纹库中有 ${state.profiles.length} 份记录。只调用待测端，无需官方密钥。缺少同名基准时可能只提供候选线索。`,
      `${state.profiles.length} profiles. Only the target is called. No provider key required. Without an exact reference, only candidate evidence may be available.`,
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
        ? t(`双轮复核最多另加 ${count * 193} 次请求，可能增加费用。`, `Repeat checks may add up to ${count * 193} requests and incur fees. `)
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
        "不含预检、协商及重试。按实际用量计费。",
        "Excludes preflight, negotiation and retries. Actual usage is billed.",
      );
    $("submitLabel").textContent = busy
      ? t("核验中…", "Running…")
      : isBatch()
        ? t(`开始核验 · ${count} 项`, `Start ${count} tests`)
        : t("开始核验", "Start verification");
  }

  function refresh() {
    if (!ready) return;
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
      $("vRepeatCheck").checked = false;
    }
    $("matchDetail").hidden = $("vDirectCheck").checked || $("vRepeatCheck").checked;
    $("repeatDetail").hidden = $("vDirectCheck").checked || $("vMatchSettings").checked;
    $("oneMissingGroup").hidden = !$("vRepeatCheck").checked;
    if (!$("vRepeatCheck").checked) $("vReviewOneMissing").checked = false;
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
    targetFields.routes();
    estimate();
  }

  function payload(options) {
    const kind = layout(),
      models = kind === "models",
      seen = new Set();
    const items = rowsOf(kind).map((row, i) => {
      const read = (key) => field(row, key).value.trim();
      const target_model = models ? read("model") : value("sharedModelId");
      const target_base_url = models ? value("vBaseUrl") : read("url");
      const url = new URL(target_base_url);
      if (
        !["https:", "http:"].includes(url.protocol) ||
        url.search ||
        url.hash ||
        url.username ||
        url.password
      ) {
        throw Error(
          t(
            "请填写 HTTP 或 HTTPS 地址，密钥单独输入。",
            "Use HTTP(S) without credentials, query or fragment.",
          ),
        );
      }
      if (!target_model) throw Error(t("请填写模型 ID。", "Enter the model ID."));
      const unique = models ? target_model : url.origin + targetFields.prefix(url.pathname);
      if (seen.has(unique))
        throw Error(t(`第 ${i + 1} 项重复，请检查模型或地址。`, `Duplicate target in row ${i + 1}.`));
      seen.add(unique);
      const preset = models ? read("preset") : value("vOffPreset");
      const provider = state.presets.find((p) => p.id === preset);
      const key = live() ? $(models ? "official-" + preset : "vOffKey")?.value.trim() : "";
      if (live() && (!provider || (!key && !provider.configured))) {
        throw Error(
          t(
            `请填写第 ${i + 1} 项对应的官方密钥，或切换到指纹库。`,
            `Provide an official key for row ${i + 1} or select the registry.`,
          ),
        );
      }
      return {
        ...options,
        target_model,
        target_base_url,
        ...targetProtocol(read("protocol")),
        target_api_key: models ? value("vApiKey") : read("key"),
        official_model: models ? read("ref") : value("vOffModel"),
        official_preset: live() ? preset : "openai",
        official_api_key: key || "",
        official_api_mode: live() ? officialMode(preset, models ? "batchMode" : "vOffApiMode") : "auto",
      };
    });
    return { layout: kind, items, concurrency: Number(value("parallel")) };
  }

  function lock(on) {
    busy = on;
    $("verificationSetup").disabled = on;
    estimate();
  }

  function remember(ids) {
    try {
      if (ids.length) sessionStorage.setItem(taskKey, JSON.stringify(ids));
      else sessionStorage.removeItem(taskKey);
    } catch {
      /* Browser storage is optional. */
    }
  }

  function startSingle() {
    if ($("demoDialog").open) $("demoDialog").close();
    $("comparison").hidden = true;
    results = [];
    selected = -1;
    remember([]);
    lock(true);
  }

  function compare() {
    if (!results.length) return;
    const zh = state.lang === "zh";
    const titles = zh
      ? ["模型 / 地址", "核验结果", "相似度", "耗时", "探针调用", "报告"]
      : ["Model / endpoint", "Verdict", "Similarity", "Duration", "Probes", "Report"];
    const rows = results.map(({ status, result: r, progress: p, error, name }, i) => {
      const percent = p?.total ? Math.min(99, Math.floor((100 * p.done) / p.total)) : 0;
      const label = r?.mode === "demo" ? t("模拟演示", "Demo") + " · " + (name || "") : r?.target_base_url;
      const target = `<strong>${escapeHtml(r?.claimed_model || name || "—")}</strong><small>${escapeHtml(label || "")}</small>`;
      let verdict;
      if (r) verdict = verdictBadgeShort(r.verdict) + taskRoutingPanel(r, true) + crossProviderPanel(r, true) + substitutionPanel(r, true) + withinProviderPanel(r, true) + directionalPanel(r, true) + promptShiftPanel(r, true) + retestContrast(r, true) + repeatPanel(r, true) + settingsReviewPanel(r, true) + localControlPanel(r, true) + (retestPanel(r, true) || claimCheckPanel(r, true) || reviewBadge(r) || siblingPanel(r, true));
      else if (error) verdict = `<span class="fail">${escapeHtml(error)}</span>`;
      else if (status === "queued") verdict = t("等待执行", "Queued");
      else
        verdict = `<progress value="${Number(percent)}" max="100"></progress> ${Number(percent)}%<small>${escapeHtml(p?.message || t("预检中", "Preflight"))}</small>`;
      const elapsed = r?.probe_stats?.duration_s;
      const link = r
        ? `<button type="button" class="quiet-btn" data-detail="${i}">${t("查看详情", "View")}</button>`
        : "—";
      const cells = [
        target,
        verdict,
        r ? similarityLabel(r) : "—",
        Number.isFinite(elapsed) ? elapsed.toFixed(1) + "s" : "—",
        escapeHtml(r?.probe_stats?.total_calls ?? "—"),
        link,
      ];
      return `<tr class="${selected === i ? "selected" : ""}">${cells
        .map((v, j) => `<td${j === 0 ? "" : ` data-title="${titles[j]}"`}>${v}</td>`)
        .join("")}</tr>`;
    });
    const done = results.filter((r) => r.result || r.error).length;
    $("batchCount").textContent = t(
      `已结束 ${done} / ${results.length}`,
      `${done} / ${results.length} finished`,
    );
    $("compareTable").innerHTML =
      `<table><thead><tr>${titles.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
    $("comparison").hidden = false;
    $("exportSummary").disabled = done !== results.length;
  }

  async function poll() {
    const pending = results.filter((r) => !r.result && !r.error);
    let failed = false;
    await Promise.all(
      pending.map(async (item) => {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 12000);
        try {
          const res = await fetch("/api/jobs/" + encodeURIComponent(item.id), {
            signal: controller.signal,
            cache: "no-store",
          });
          if (res.status === 404) {
            item.error = t("任务已过期，请查看历史。", "Job expired. Check history.");
            return;
          }
          if (!res.ok) throw Error();
          const job = await res.json();
          item.status = job.status;
          item.progress = job.progress;
          item.result = job.result;
          if (job.status === "failed") item.error = job.error || t("核验失败", "Job failed");
        } catch {
          failed = true;
        } finally {
          clearTimeout(timer);
        }
      }),
    );
    const warning = $("connectionWarning");
    warning.hidden = !failed;
    if (failed)
      warning.textContent = t(
        "暂时无法获取进度，正在重新连接。不会重复提交任务。",
        "Reconnecting to the status service. No jobs will be resubmitted.",
      );
    compare();
    if (results.some((r) => !r.result && !r.error)) {
      setTimeout(poll, failed ? 3000 : 1000);
    } else {
      remember([]);
      lock(false);
      loadHistory();
    }
  }

  function showResults() {
    clearReportArea("reportContainer", "verifyError");
    selected = -1;
    compare();
    $("comparison").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function submit(options) {
    if (busy) return;
    const error = $("verifyError");
    error.classList.add("hidden");
    try {
      const plan = payload(options);
      const count = plan.items.length;
      const cost = $("probeCount").textContent;
      const vendors = [...new Set(plan.items.map((item) => item.official_preset))].join(", ");
      const type = live()
        ? t("官方实时对照", "Live comparison") + " · " + vendors
        : I18N[state.lang].mode_reg_title;
      const message = t(
        `确认启动 ${count} 项核验？\n${type}\n最多同时执行 ${plan.concurrency} 项，首轮预计 ${cost} 次探针。\n${$("costHint").textContent}\n关闭页面不会取消已提交的任务。`,
        `Start ${count} tests?\n${type}\nUp to ${plan.concurrency} at once. ${cost} initial probes.\n${$("costHint").textContent}\nClosing this page won't cancel submitted jobs.`,
      );
      if (!confirm(message)) return;
      lock(true);
      const res = await fetch("/api/jobs/verify-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(plan),
      });
      const data = await res.json();
      if (!res.ok)
        throw Error(typeof data.detail === "string" ? data.detail : t("提交失败", "Submission failed"));
      if (!Array.isArray(data.job_ids) || data.job_ids.length !== count)
        throw Error(t("请先检查历史，避免重复调用。", "Check history before retrying."));
      results = data.job_ids.map((id, i) => ({
        id,
        status: "queued",
        name:
          plan.layout === "models"
            ? plan.items[i].target_model
            : `API ${i + 1} · ${new URL(plan.items[i].target_base_url).host}`,
      }));
      remember(data.job_ids);
      showResults();
      poll();
    } catch (err) {
      lock(false);
      error.textContent =
        err instanceof TypeError
          ? t(
              "地址无效或连接中断。再次提交前请先检查历史。",
              "Invalid URL or interrupted connection. Check history before retrying.",
            )
          : err.message;
      error.classList.remove("hidden");
      error.scrollIntoView({ block: "nearest" });
    }
  }

  function restore() {
    let ids;
    try {
      ids = JSON.parse(sessionStorage.getItem(taskKey));
    } catch {
      return;
    }
    if (
      !Array.isArray(ids) ||
      !ids.length ||
      ids.length > limit ||
      !ids.every((id) => /^job_[a-f0-9]{10}$/.test(id))
    )
      return;
    results = ids.map((id, i) => ({ id, status: "queued", name: "#" + (i + 1) }));
    lock(true);
    compare();
    poll();
  }

  async function demo() {
    startSingle();
    const buttons = [...document.querySelectorAll("[data-demo]")];
    results = buttons.map((btn) => ({ name: btn.textContent, status: "running" }));
    showResults();
    await Promise.all(
      buttons.map(async (btn, i) => {
        const item = results[i];
        try {
          const res = await fetch("/api/demo", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ scenario: btn.dataset.demo, depth: "standard" }),
          });
          if (!res.ok) throw Error();
          const data = await res.json();
          item.id = data.job_id;
          item.result = data.report;
          item.status = "completed";
        } catch {
          item.error = t("模拟失败", "Demo failed");
          item.status = "failed";
        }
        compare();
      }),
    );
    loadHistory();
    lock(false);
  }

  function download() {
    const items = results.map(({ result: r, status }, i) => ({
      index: i + 1,
      status,
      mode: r?.mode,
      report_id: r?.report_id,
      model: r?.claimed_model,
      address: r?.target_base_url,
      reference: r?.reference_info?.model_id,
      library_version: r?.reference_info?.library_version,
      sibling_check: r?.reference_info?.sibling_check,
      sibling_retest: r?.reference_info?.sibling_retest,
      routing_precision: r?.reference_info?.routing_precision,
      count_conflict: r?.reference_info?.count_conflict,
      family_review: r?.reference_info?.family_review,
      cross_provider: r?.reference_info?.cross_provider,
      claim_check: r?.reference_info?.claim_check,
      sampling_mismatch: r?.reference_info?.sampling_mismatch,
      metering_review: r?.reference_info?.metering_review,
      prompt_shift: r?.reference_info?.prompt_shift,
      directional_shift: r?.reference_info?.directional_shift,
      within_provider: r?.reference_info?.within_provider,
      broad_shift: r?.reference_info?.broad_shift,
      direct_substitution: r?.reference_info?.direct_substitution,
      short_contrast: r?.reference_info?.short_contrast,
      fixed_contrast: r?.reference_info?.fixed_contrast,
      retest_contrast: r?.reference_info?.retest_contrast,
      retest_omissions: r?.reference_info?.retest_omissions,
      retest_detail: r?.reference_info?.retest_detail,
      boundary_recheck: r?.reference_info?.boundary_recheck,
      similarity_status: r?.similarity_status,
      task_routing: r?.reference_info?.task_routing,
      matched_settings: r?.reference_info?.matched_settings,
      direct_check: r?.reference_info?.direct_check,
      answer_review: r?.reference_info?.answer_review,
      settings_review: r?.reference_info?.settings_review,
      repeat_check: r?.reference_info?.repeat_check,
      short_rejections: shortRejections(r).result,
      verdict: r?.verdict,
      similarity: r && hasMeasuredSimilarity(r) ? r.composite_similarity : null,
      duration_s: r?.probe_stats?.duration_s,
      total_calls: r?.probe_stats?.total_calls,
    }));
    const url = URL.createObjectURL(new Blob([JSON.stringify(items, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "verityprobe-comparison.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function language() {
    document.documentElement.lang = t("zh-CN", "en");
    $("vApiKey").placeholder = t("输入待测接口密钥", "Enter the target API key");
    $("vModel").placeholder = t("例如 gpt-6-luna", "e.g. gpt-6-luna");
    $("sharedModelId").placeholder = t("在所有地址请求此模型", "One model for every endpoint");
    $("vOffKey").placeholder = t("已配置可留空", "Leave blank if configured");
    $("vOffModel").placeholder = t("留空则使用同名模型", "Defaults to the target ID");
    for (const btn of document.querySelectorAll("[data-close]"))
      btn.setAttribute("aria-label", t("关闭", "Close"));
    $("serviceHealth").textContent =
      online === null ? "" : online ? t("服务已连接", "Connected") : t("服务未连接", "Disconnected");
    $("serviceHealth").classList.toggle("offline", online === false);
    refresh();
    targetFields.reload();
    compare();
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

  let libraryBusy = false;
  async function library(action) {
    const panel = $("libraryPanel");
    if (libraryBusy || !panel) return;
    if (
      action === "rollback" &&
      !confirm(
        t(
          "回退到上一版并暂停自动更新？个人指纹不受影响。",
          "Roll back and pause automatic updates? Local profiles are unaffected.",
        ),
      )
    )
      return;
    if (
      panel.dataset.pinned === "true" &&
      ["enable", "update", "unpin"].includes(action) &&
      !confirm(
        t(
          "继续将结束回退并切换到最新可用版本。是否继续？",
          "This ends the rollback and selects the latest available version. Continue?",
        ),
      )
    )
      return;
    libraryBusy = true;
    const buttons = [...panel.querySelectorAll("button")];
    const message = $("libraryMessage");
    buttons.forEach((b) => (b.disabled = true));
    message.textContent = action ? t("处理中…", "Working…") : "";
    try {
      const res = await fetch(
        "/api/library" + (action ? "/" + action : ""),
        action
          ? { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }
          : { cache: "no-store" },
      );
      const data = await res.json();
      if (!res.ok) throw Error();
      panel.hidden = false;
      panel.dataset.pinned = String(!!data.pinned);
      const mode = data.offline
        ? t("离线", "Offline")
        : data.automatic
          ? t("每天自动检查", "Daily checks")
          : t("自动更新已暂停", "Auto updates paused");
      $("libraryTitle").textContent = t("官方直连参考库", "Direct reference library") + " · v" + data.version;
      $("libraryNote").textContent = t(
        `${data.count} 份签名指纹 · ${data.released}（UTC） · ${mode}。项目维护者采集，非厂商背书。`,
        `${data.count} signed profiles · ${data.released} UTC · ${mode}. Collected by maintainers, not endorsed by providers.`,
      );
      const auto = $("libraryAuto");
      auto.dataset.library = data.automatic ? "disable" : "enable";
      auto.textContent = data.automatic
        ? t("暂停自动更新", "Pause updates")
        : t("恢复自动更新", "Resume updates");
      auto.hidden = data.offline;
      const update = panel.querySelector('[data-library="update"], [data-library="unpin"]');
      update.textContent = data.pinned
        ? t("更新到最新版", "Update to latest")
        : t("检查更新", "Check for updates");
      update.dataset.library = data.offline ? "unpin" : "update";
      if (data.offline) update.textContent = t("恢复本机最新版", "Use latest local release");
      update.hidden = data.offline && !data.pinned;
      const back = panel.querySelector('[data-library="rollback"]');
      back.hidden = !data.previous;
      back.textContent = data.previous ? t("回退至 v", "Roll back to v") + data.previous : "";
      message.textContent = data.error
        ? t("上次更新未完成，已保留可用版本。", "Last update failed. Using a verified copy.")
        : action
          ? t("已完成", "Done")
          : "";
      if (action) await loadProfiles();
    } catch {
      panel.hidden = false;
      message.textContent = t(
        "操作未完成。请检查网络和签名状态。",
        "Unable to complete. Check connection and signature.",
      );
    } finally {
      libraryBusy = false;
      buttons.forEach((b) => (b.disabled = false));
    }
  }

  function setup() {
    $("libraryPanel").addEventListener("click", (e) => {
      const action = e.target.closest("[data-library]")?.dataset.library;
      if (action) library(action);
    });
    document.querySelector('[data-tab="registry"]').addEventListener("click", () => library());
    $("langToggle").addEventListener("click", () => {
      if ($("tab-registry").classList.contains("active")) library();
    });

    ready = true;
    const form = $("verifyForm");
    targetFields.setup();
    $("applyDirectSetup").onclick = () => {
      const plan = directPlan();
      if (busy || !plan || plan.conflicts.length) return;
      for (const [select, protocol] of plan.changes) select.value = protocol;
      $("vDirectCheck").checked = true;
      $("vDirectCheck").dispatchEvent(new Event("change", { bubbles: true }));
      $("vDirectCheck").focus({ preventScroll: true });
    };
    form.addEventListener("input", ({ target }) => {
      if (target.matches('#vModel, #sharedModelId, #vOffModel, [data-input="model"], [data-input="ref"], #vBaseUrl, [data-input="url"]'))
        estimate();
    });
    const updateDepth = () => {
      $("vDepth").value = form.elements.depthPick.value;
      $("vDepth").dispatchEvent(new Event("change"));
    };
    form.addEventListener("change", (e) => {
      if (e.target.name === "depthPick") updateDepth();
      const presets = ["vDirectCheck", "vMatchSettings", "vRepeatCheck"];
      if (e.target.checked && presets.includes(e.target.id)) {
        for (const id of presets) if (id !== e.target.id) $(id).checked = false;
      }
      if (e.target.id === "vOffPreset") targetFields.clearKey($("vOffKey"));
      if (e.target.name === "layout" || e.target.name === "vMode") $("verifyError").classList.add("hidden");
      refresh();
    });
    form.addEventListener("click", (e) => {
      const remove = e.target.closest("[data-remove]");
      if (remove && rowsOf(layout()).length > 2) {
        remove.closest(".target-row").remove();
        refresh();
      }
      const eye = e.target.closest(".reveal");
      if (eye) {
        const input = eye.previousElementSibling;
        input.type = input.type === "password" ? "text" : "password";
        eye.setAttribute("aria-pressed", String(input.type === "text"));
        eye.setAttribute(
          "aria-label",
          input.type === "text" ? t("隐藏密钥", "Hide key") : t("显示密钥", "Show key"),
        );
      }
    });
    $("resetTargets").onclick = () => {
      form.reset();
      for (const button of form.querySelectorAll(".reveal")) {
        button.previousElementSibling.type = "password";
        button.setAttribute("aria-pressed", "false");
      }
      for (const id of ["modelRows", "endpointRows", "providerKeys"]) $(id).replaceChildren();
      form.querySelector(".advanced").open = false;
      $("verifyError").classList.add("hidden");
      updateDepth();
      language();
    };
    $("addTarget").onclick = () => {
      if (rowsOf(layout()).length >= limit) return;
      const row = add(layout());
      refresh();
      row.querySelector("input").focus();
    };
    $("compareTable").addEventListener("click", (e) => {
      const button = e.target.closest("[data-detail]");
      if (!button) return;
      selected = Number(button.dataset.detail);
      const item = results[selected];
      compare();
      renderReport(item.result, "reportContainer", item.id);
    });
    $("exportSummary").onclick = download;
    for (const btn of document.querySelectorAll("[data-open]"))
      btn.onclick = () => $(btn.dataset.open).showModal();
    for (const dlg of document.querySelectorAll("dialog")) {
      dlg.querySelector("[data-close]").onclick = () => dlg.close();
      dlg.addEventListener("click", (e) => {
        if (e.target === dlg && !dlg.matches(":hover")) dlg.close();
      });
    }
    $("demoCompare").onclick = demo;
    $("langToggle").addEventListener("click", language);
    artwork();
    applyLang();
    language();
    restore();
    fetch("/api/health")
      .then((r) => {
        online = r.ok;
      })
      .catch(() => {
        online = false;
      })
      .finally(language);
  }
  return { setup, refresh, presets, isBatch, submit, startSingle, finishSingle: () => lock(false) };
})();
