// Public model names with simulated results. All session data resets on reload.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const icon = (name) => `<svg class="ico" aria-hidden="true"><use href="#ic-${name}"></use></svg>`;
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
  const version = "0.3.0";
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
  const activeVersion = () => `V${library}`;
  let stopSetting = 2;
  const stopCounts = [32, 18, 4];
  const stopNames = () => [
    tr("两组都完整", "Both panels complete"),
    tr("一组首题截断", "One panel truncated at the start"),
    tr("两组首题均截断", "Both panels truncated at the start"),
  ];
  const bases = ["https://api.llmhub.com.cn", "https://api.omninodetech.com"];
  const protocols = ["Responses", "Messages", "generateContent", "Chat Completions"];
  // Parse only in memory. Never attach an entered address to a navigable element.
  const escapeText = text => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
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
  const rootFor = item => normalizeBase(state.layout === 2 ? item.base : state.base);
  function requestURL(item) {
    const multi = state.layout === 2;
    const base = rootFor(item);
    if (!base) return "—";
    const model = models[multi ? state.model : item.target].id;
    const path = ["/v1/responses", "/v1/messages",
      `/v1beta/models/${model}:generateContent`, "/v1/chat/completions"][item.protocol];
    return base + path;
  }
  const levels = [71, 203, 504];
  const signals = [
    { color: "pass", sim: 96.8, seconds: 18.7, layers: [98, 100, 91, 94] },
    { color: "warn", sim: 72.3, seconds: 24.2, layers: [61, 100, 74, 66] },
    { color: "fail", sim: 31.7, seconds: 21.6, layers: [19, 38, 60, 36] },
    { color: "skipped", sim: null, seconds: 8.4, layers: [null, null, 56, null] },
  ];
  let english = false;
  const tr = (zh, en) => (english ? en : zh);
  const names = () => [
    tr("单项核验", "Single test"),
    tr("同址多模型", "Multiple models"),
    tr("多址同模型", "Multiple APIs"),
  ];
  const titles = () => [
    tr("模型核验", "Verify"),
    tr("指纹采集", "Enroll"),
    tr("指纹库", "Registry"),
    tr("检测历史", "History"),
  ];
  const outcomes = () => [
    tr("未见明显差异", "Consistent"),
    tr("建议复测", "Review"),
    tr("疑似换模", "Mismatch"),
    tr("证据不足", "Inconclusive"),
  ];
  const depths = () => [tr("快速", "Quick"), tr("标准", "Standard"), tr("深度", "Deep")];
  const initial = () => {
    const defaults = leaders();
    const rows = defaults.map(m => ({target: m.index, protocol: m.protocol, signal: 0}));
    return {
      layout: 1,
      base: bases[0],
      model: defaults[0].index,
      reference: 1,
      depth: 1,
      parallel: 2,
      sets: [
        [{...rows[0]}],
        rows,
        bases.map(base => ({base, protocol: defaults[0].protocol, signal: 0})),
      ],
    };
  };
  let state = initial(),
    tab = "verify",
    results = [],
    history = [],
    timer = 0,
    chosen = state.model;
  const records = new Set();
  const current = () => state.sets[state.layout];
  const qty = () => levels[state.depth] * (state.reference === 0 ? 2 : 1);
  const simulate = () => tr("模拟预览", "Demo");
  const opt = (list, index) =>
    list.map((v, i) => `<option value="${i}" ${index === i ? "selected" : ""}>${v}</option>`).join("");
  const pick = (id, label, values, index) => `<div class="field"><label for="${id}">${label}</label>
    <select id="${id}">${opt(values, index)}</select></div>`;
  const modelPick = (id, label, index) => `<div class="field"><label for="${id}">${label}</label>
    <select id="${id}">${byVendor(available(), (vendor, entries) =>
      `<optgroup label="${vendor}">${entries.map(m =>
        `<option value="${m.index}" ${m.index === index ? "selected" : ""}>${m.id}</option>`
      ).join("")}</optgroup>`
    )}</select></div>`;
  const tool = (action, ico, text, cls = "quiet-btn") =>
    `<button class="${cls}" data-act="${action}" type="button">${icon(ico)}${text}</button>`;
  const head = (
    title,
    desc,
  ) => `<div class="page-head"><div><h1 class="page-title">${title}</h1><p class="notice">${desc}</p></div>
    ${tool("guide", "book", tr("预览说明", "Guide"), "btn btn-secondary")}</div>`;
  const info = (text) => `<div class="center-note tip">${icon("shield")}<span>${text}</span></div>`;
  const baseLabel = () => tr("API 根地址", "API base URL");
  function addressField(id) {
    return `<div class="field address-field"><label for="${id}">${baseLabel()}</label>
      <div class="base-control">
        <input id="${id}" class="base-input" type="url" aria-describedby="${id}-error"
          inputmode="url" autocomplete="off" autocapitalize="none" spellcheck="false"
          placeholder="${tr("输入或粘贴 API 地址", "Enter or paste a URL")}" maxlength="1024" required>
        <select class="base-presets" aria-label="${tr("选择预设地址", "Choose preset URL")}" data-for="${id}">
          <option value="" disabled selected>${tr("预设", "Presets")}</option>
          ${bases.map(base => `<option value="${base}">${base}</option>`).join("")}
        </select>
      </div><small role="status" id="${id}-error" class="base-error" hidden></small></div>`;
  }

  function addressState(input) {
    return input.id === "base" ? state : current()[Number(input.id.split("-")[1])];
  }

  function refreshAddresses() {
    const inputs = [...document.querySelectorAll(".base-input")];
    const normalized = inputs.map(input => normalizeBase(input.value));
    let valid = true;
    inputs.forEach((input, i) => {
      const empty = !input.value.trim();
      const value = normalized[i];
      const duplicate = value && normalized.indexOf(value) !== i;
      const problem = empty ? tr("请填写 API 根地址。", "Enter a base URL.")
        : !value ? tr("请输入有效的 HTTP(S) 地址，不要包含密钥、账号、查询参数或片段。",
                      "Use an HTTP(S) URL without credentials, query parameters or fragments.")
        : duplicate ? tr("这个地址已添加，请使用另一个地址。", "Choose a different address for this row.") : "";
      input.setAttribute("aria-invalid", String(Boolean(problem)));
      input.setCustomValidity(problem);
      const error = $(input.id + "-error");
      error.textContent = problem;
      error.hidden = !problem;
      if (problem) valid = false;
    });
    document.querySelectorAll("#rows .route-line code").forEach((node,i) => {
      node.textContent = requestURL(current()[i]);
    });
    $("verifySubmitBtn").disabled = !valid || Boolean(timer);
    return valid;
  }

  function editBase(input, commit) {
    if (tab !== "verify" || timer) return;
    const owner = addressState(input);
    const clean = normalizeBase(input.value);
    if (commit && clean) input.value = clean;
    if (owner.base !== input.value) {
      owner.base = input.value;
      results = [];
      $("results").replaceChildren();
    }
    refreshAddresses();
  }

  const modelLabel = () => tr("模型 ID", "Model ID");

  function targetRow(item, i) {
    const byApi = state.layout === 2,
      single = state.layout === 0;
    const label = byApi ? "API" : tr("模型", "Model");
    const fields = `<div class="field-grid preview-row${byApi ? " show-api" : ""}">
      ${byApi ? addressField("target-" + i)
        : modelPick("target-" + i, modelLabel(), item.target)}
      ${pick("protocol-" + i, tr("接口协议", "Protocol"), protocols, item.protocol)}
      ${pick("scenario-" + i, tr("预设模拟结果", "Simulated outcome"), outcomes(), item.signal)}</div>`;
    return `<div class="target-row"><div class="target-row-title"><span data-index="${i + 1}">${label} ${i + 1}</span>
      <button type="button" class="quiet-btn" data-act="delete-${i}" aria-label="${tr("移除", "Remove")} ${i + 1}"
        ${single || current().length <= 2 ? "disabled" : ""}>${icon("trash")}</button></div>${fields}
        <div class="route-line" aria-label="${tr("模拟请求地址", "Simulated request URL")}">
          <span>POST</span><code>${escapeText(requestURL(item))}</code>
        </div></div>`;
  }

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

  function setup() {
    const count = current().length;
    const endpoint = state.layout === 2;
    const shared = endpoint
      ? modelPick("model", tr("共享模型 ID", "Shared model"), state.model)
      : addressField("base");
    const hint =
      state.layout === 1
        ? tr(
            "可粘贴自定义地址或选择预设。请勿填写密钥，路径按每行协议自动补全。",
            "Paste a custom URL or choose a preset. Omit credentials. Each row adds its protocol path.",
          )
        : endpoint
          ? tr("共用一个模型 ID。可替换或添加自定义地址，请勿添加密钥。", "Compare one model across endpoints. Edit or add URLs without credentials.")
          : tr(
              "可直接修改根地址，请勿添加密钥。选择型号后，下方显示完整模拟请求地址。",
              "Edit the base URL without credentials. Select a model to preview the full request URL.",
            );
    const baseline = [
      [tr("官方实时对照", "Live comparison"), tr("演示双端核验", "Simulate two sides")],
      [tr("本地指纹库", "Local registry"), tr(`${activeVersion()} · ${size()} 个型号`, `${activeVersion()} · ${size()} model IDs`)],
    ];
    const inputs = names()
      .map(
        (
          text,
          i,
        ) => `<label><input type="radio" name="layout" value="${i}" ${i === state.layout ? "checked" : ""}>
      <span>${icon(["box", "stack", "servers"][i])}${text}</span></label>`,
      )
      .join("");
    return `${head(
      tr("核验工作台", "Verification workspace"),
      tr(
        "<strong>0.3.0 交互预览</strong> · 地址和型号仅供演示。结果为模拟值，页面不接收密钥，也不访问所选服务。",
        "<strong>0.3.0 interactive demo</strong> · Real endpoint names and model IDs, simulated results. No keys or connections to the selected services.",
      ),
    )}
      <fieldset class="work-grid" id="verificationSetup" ${timer ? "disabled" : ""}>
        <div class="card config">
          <div class="section-head"><h2>${icon("target")}${tr("检测目标", "Targets")}</h2>${tool("reset", "reset", tr("重置", "Reset"))}</div>
          <div class="segments">${inputs}</div>
          <div class="shared">${shared}</div>
          <p class="tip mode-tip">${hint}</p>
          <div id="rows">${current().map(targetRow).join("")}</div>
          ${state.layout && count < (endpoint ? 20 : size()) ? tool("add", "plus", endpoint ? tr("添加自定义地址", "Add custom URL") : tr("添加模型", "Add model"), "add-row") : ""}
          <div class="section-head baseline"><h2>${icon("shield")}${tr("对照基准", "Reference")}</h2></div>
          <div class="mode-switch">${baseline.map(([name, sub], i) => `<label class="radio-card"><input type="radio" name="reference" value="${i}" ${i === state.reference ? "checked" : ""}><span><strong>${name}</strong><small>${sub}</small></span></label>`).join("")}</div>
          ${info(state.reference
            ? tr("模拟单端核验。安装版内置 12 份 V3 签名基准，使用内置库核验只需待测端密钥。", "Single-endpoint simulation. The app ships with 12 signed V3 references and needs only the tested endpoint’s key for a library check.")
            : tr("模拟实时对照。实际使用时还需另行配置独立的官方直连接口。", "Live comparison simulation. Real checks also require an independent direct provider endpoint."))}
          <div class="action-bar jump">${tool("registry","db",tr("浏览型号目录","Browse model IDs"))}
          <a class="quiet-btn" href="https://github.com/wans10/verityprobe/releases/tag/v0.3.0" target="_blank" rel="noopener noreferrer">${icon("dl")}${tr("获取正式版","Get the release")}</a></div>
        </div>
        <aside class="settings">
          <div class="card tuning">
            <div class="section-head"><h2>${icon("sliders")}${tr("检测设置", "Test settings")}</h2></div>
            <div class="field"><span class="label">${tr("检测深度", "Depth")}</span>
              <div class="depths">${depths()
                .map(
                  (
                    v,
                    i,
                  ) => `<label><input type="radio" name="depth" value="${i}" ${state.depth === i ? "checked" : ""}>
              <span class="depth-choice"><span class="ticks t${i + 1}" aria-hidden="true"><i></i><i></i><i></i></span>${v}
              <small>${levels[i]} ${tr("次 / 端", "per side")}</small><b></b></span></label>`,
                )
                .join("")}</div>
            </div>
            ${count > 1 ? `<div class="limit"><label for="parallel">${tr("并发任务数", "Parallel jobs")}</label><select id="parallel">${opt([1, 2, 3, 4], state.parallel - 1)}</select></div>` : ""}
            <div class="estimate">
              <div><span>${tr("检测任务", "Targets")}</span><strong>${count}</strong></div>
              <div><span>${tr("预计首轮探针", "Estimated initial probes")}</span><strong id="probeCount">${(qty() * count).toLocaleString("en-US")}</strong></div>
            </div>
            <p id="costHint" class="tip">${tr("仅作数量演示，实际请求 0 次，不产生模型费用。", "Estimated volume only. No requests or model charges.")}</p>
            ${tool("run", "scan", timer ? tr("模拟中…", "Simulating…") : tr("开始模拟核验", "Run simulation"), "btn btn-primary btn-lg").replace("<button", '<button id="verifySubmitBtn"')}
          </div>
          <div class="tryout"><div class="print-art" aria-hidden="true"></div>
            <h2>${tr("想看另一种对比？", "Another comparison?")}</h2>
            <p>${tr("一键载入另一组示例", "Load the other batch layout")}</p>
            ${tool("alternate", "arrow", endpoint ? names()[1] : names()[2], "btn try-btn")}
          </div>
          ${lab()}
        </aside>
      </fieldset><section id="results"></section>`;
  }

  function table(rows, archived = false) {
    const done = rows.filter((r) => r.pct === 100).length;
    const cols = english
      ? ["Model / API", "Simulated result", "Similarity", "Duration", "Probes", "Details"]
      : ["模型 / 地址", "模拟结果", "相似度", "耗时", "探针数", "报告"];
    const action = archived ? "archive" : "report";
    return `<div class="card comparison"><div class="section-head">
      <h2>${icon("chart")}${archived ? tr("本页历史", "This session") : tr("模拟结果对比", "Simulation results")}
      <small role="status">${done} / ${rows.length}</small></h2>
      ${archived ? tool("clear", "trash", tr("清空模拟历史", "Clear history")) : done === rows.length ? tool("export", "dl", tr("导出模拟汇总", "Export demo JSON")) : ""}
      </div><div class="table-wrap"><table><thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>
      ${rows
        .map((r, i) => {
          const sample = signals[r.signal],
            complete = r.pct === 100;
          const status = complete
            ? `<span class="status-chip chip-${sample.color}">${outcomes()[r.signal]}</span>`
            : r.pct === 0
              ? tr("排队中", "Queued")
              : `<small>${r.pct}%</small><progress max="100" value="${r.pct}"></progress>`;
          const cells = [
            `<strong>${r.model}</strong><small>${escapeText(r.host)}</small>`,
            complete ? `${status}<small class="sibling-brief">${reason(r)}</small>` : status,
            complete && sample.sim != null ? sample.sim + "%" : "—",
            complete ? sample.seconds + "s" : "—",
            r.calls,
            complete ? tool(action + "-" + i, "arrow", tr("查看详情", "Details")) : "—",
          ];
          return `<tr>${cells.map((s, k) => `<td class="${k === 1 ? "progress-cell" : ""}" ${k ? 'data-title="' + cols[k] + '"' : ""}>${s}</td>`).join("")}</tr>`;
        })
        .join(
          "",
        )}</tbody></table></div><p class="tip">${tr("结果、分数和耗时均来自预设的模拟场景，不能用于评价所列服务或型号。","Real model IDs. Outcomes, scores and durations are simulated and do not measure service quality.")}</p></div>`;
  }

  function reason(r) {
    return [
      tr("短答和分词接近参考", "Short answers and counts agree"),
      tr("部分题目改变复核方向", "Sensitive to individual prompts"),
      tr("多组证据偏离声明", "Multiple groups differ"),
      tr("有效样本不足", "Insufficient usable responses"),
    ][r.signal];
  }
  function evidence(r) {
    return [
      tr("模拟样本与参考接近。未检出差异仍无法排除低比例分流。", "This sample resembles its reference. Occasional rerouting can still go undetected."),
      tr("移除个别题目后，短答偏移方向发生变化。请核对接口协议与推理设置，换时段用独立样本复测。建议复测不计为检出。", "The direction changes when individual questions are removed. Check protocol and reasoning settings, then take a fresh sample. A retest suggestion does not count as a detection."),
      tr("两组短答与分词计数同时偏离参考，应核查上游路由和计量方式。该结果无法确认实际使用的型号。", "Both short-answer groups and token counts diverge. Check routing and metering. This result cannot establish a replacement ID."),
      tr("网关超时或输出截断可能减少有效样本。未完成的回答不计作错误，综合相似度暂不显示。", "Timeouts or truncation can leave too few usable samples. Missing answers are excluded and the similarity score is withheld."),
    ][r.signal];
  }
  function report(r) {
    const sample = signals[r.signal];
    const labels = english
      ? ["Short answers", "Token counts", "Style", "Hard tasks"]
      : ["短答分布", "分词计数", "回答风格", "高难度任务"];
    dialog(
      tr("模拟核验报告", "Simulated report"),
      `<strong>${r.model} · ${escapeText(r.host)}</strong>
      <div class="route-line"><span>POST</span><code>${escapeText(r.url)}</code></div>
      <p>${r.protocol} · ${depths()[r.depth]} · ${r.reference ? tr("本地指纹库", "Local registry") : tr("官方实时对照", "Live comparison")}</p>
      <span class="status-chip chip-${sample.color}">${simulate()} · ${outcomes()[r.signal]}</span>
      <div class="step"><strong>${tr("模拟相似度", "Example similarity")}</strong><span class="headline">${sample.sim == null ? "—" : sample.sim + "%"}</span></div>
      ${labels.map((v, i) => `<div class="step"><span>${v}</span><strong>${sample.layers[i] === null ? "—" : sample.layers[i] + "%"}</strong></div>`).join("")}
      <div class="reasoning-evidence" data-review="${r.signal===1?"single":""}">
        <strong>${reason(r)}</strong><p>${evidence(r)}</p>
        <small>${r.reference ? tr(`${r.library} 目录 · ${r.count} 个型号 · 模拟核验`, `${r.library} catalog · ${r.count} models · simulation`) : tr("双端模拟对照","Simulated live comparison")}</small>
      </div>
      ${info(tr("型号取自公开目录。结论和分数均由你选择的场景生成，不能评价该型号或任何服务。", "Real catalog ID. The chosen scenario supplies all scores and outcomes. No model or service was tested."))}`,
    );
  }
  function dialog(title, html) {
    $("details").innerHTML =
      `<button type="button" aria-label="${tr("关闭", "Close")}" data-close>${icon("close")}</button>
      <h2 id="detailsTitle">${title}</h2>${html}`;
    $("details").showModal();
  }
  function guide() {
    dialog(
      tr("如何体验预览", "Explore the preview"),
      `<ul>${[
        tr(
          "同址多模型可以比较一个地址上的不同模型，多址同模型可以比较同一模型在不同地址的表现。",
          "Compare models at one endpoint or one model across several endpoints.",
        ),
        tr(
          "选择模拟结果后点击「开始模拟核验」。调整并发数可查看任务排队的效果。",
          "Choose a simulated outcome and run. Adjust parallel jobs to see queueing.",
        ),
        tr(
          "本地版会比较短答分布、分词计数、行为和难题表现。即使未见异常，也不能排除少量分流。",
          "The local app checks answer distributions, token counts, style and difficult tasks. A clean result cannot rule out occasional rerouting.",
        ),
        tr(
          "地址只在本页处理。可粘贴带 /v1 或 /v1beta 的地址，演示会按协议重新拼接。导出文件含地址及模拟标记，刷新后清空页面历史。",
          "URLs stay in memory. The demo replaces a trailing /v1 or /v1beta with the selected protocol path. Exports include the URL and simulation label. Reload to clear the session.",
        ),
      ]
        .map((x) => `<li>${x}</li>`)
        .join("")}</ul>`,
    );
  }
  function otherPage() {
    const label = titles()[["verify", "enroll", "registry", "history"].indexOf(tab)];
    const intro = head(
      label,
      tr("型号来自公开指纹库。采集、报告和历史均为模拟，刷新后重置。", "Model IDs come from the public catalog. Enrollment, reports and history are simulated and reset on reload."),
    );
    if (tab === "history")
      return (
        intro +
        (history.length
          ? table(history, true)
          : `<div class="card blank"><p>${tr("还没有模拟记录。", "No simulations yet.")}</p>${tool("verify", "scan", tr("去模拟核验", "Try a simulation"), "btn btn-primary")}</div>`)
      );
    if (tab === "enroll")
      return (
        intro +
        `<div class="card form-stack"><h2 class="card-title">${tr("添加模拟指纹", "Add a sample fingerprint")}</h2>
      ${modelPick("sample", modelLabel(), chosen)}
      ${info(tr("添加一份个人模拟记录。内置的模拟基准独立保留，刷新即清空个人记录。", "Add a personal example. Built-in demo profiles are separate. Reload to clear personal examples."))}
      <div class="action-bar">${records.has(chosen) ? tool("registry", "db", tr("已添加，查看指纹库", "Already added · View library"), "btn btn-secondary") : tool("enroll", "plus", tr("添加到模拟指纹库", "Add to sample library"), "btn btn-primary")}</div></div>`
      );
    const cards = entries => `<div class="vendor-columns">${byVendor(entries, (vendor, items) =>
      `<section class="vendor-section">
        <h2>${vendor} <small>${items.length}</small></h2>
        <div class="mock-list">${items.map(m => `<div class="card">
          <div class="section-head"><h3>${icon("finger")}${m.id}</h3><span class="detected">${simulate()}</span></div>
          <p class="tip">${protocols[m.protocol]}</p>
          ${tool("inspect-" + m.index, "scan", tr("模拟核验","Simulate check"))}</div>`).join("")}</div>
      </section>`
    )}</div>`;
    return intro+`<div class="card library-head">
      <div class="section-head"><h2>${icon("db")}${tr("公开型号目录","Public model catalog")} <span class="detected">${activeVersion()}</span></h2>
      ${tool("enrollTab","plus",tr("添加个人示例","Add personal example"))}</div>
      <p class="tip" id="inventory">${tr(`${size()} 个真实型号，按供应商分组，组内按产品定位从高到低排列。具体任务表现可能不同。版本回退仅作演示。`,`${size()} public models grouped by provider, higher tiers first. Performance varies by task. Rollback is simulated.`)}</p>
      <div class="action-bar">
        ${library>1?tool("rollback","reset",tr(`回退至 V${library-1}`, `Roll back to V${library-1}`),"btn btn-secondary"):""}
        ${library<3?tool("restore","arrow",tr("恢复 V3","Restore V3"),"btn btn-primary"):""}
      </div></div>
      ${cards(available())}
      ${records.size?`<h2 class="personal-title">${tr("个人模拟指纹","Personal examples")} · ${records.size}</h2>${cards([...records].map(i => models[i]))}`:""}`;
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


  function render() {
    document.documentElement.lang = english ? "en" : "zh-CN";
    $("previewLabel").textContent = simulate();
    $("getRelease").textContent = tr("下载 0.3.0 ↗","Download 0.3.0 ↗");
    $("langToggle").textContent = english ? "中文" : "EN";
    $("notice").textContent = tr(
      "VerityProbe 0.3.0 · 真实型号目录，模拟核验结果。",
      "VerityProbe 0.3.0 · Real model IDs, simulated checks.",
    );
    document.querySelectorAll("[data-tab]").forEach((btn, i) => {
      const selected = btn.dataset.tab === tab;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-pressed", String(selected));
      btn.querySelector("[data-i18n]").textContent = titles()[i];
    });
    $("historyCountBadge").textContent = history.length;
    $("historyCountBadge").classList.toggle("hidden", !history.length);
    $("workspace").innerHTML = tab === "verify" ? setup() : otherPage();
    if (tab === "verify") {
      artwork();
      for (const input of document.querySelectorAll(".base-input")) {
        input.value = addressState(input).base;
      }
      refreshAddresses();
      if (results.length) $("results").innerHTML = table(results);
    }
  }
  function run() {
    if (timer || !refreshAddresses()) return;
    results = current().map((r) => ({
      model: models[state.layout === 2 ? state.model : r.target].id,
      url: requestURL(r),
      host: rootFor(r),
      protocol: protocols[r.protocol],
      signal: r.signal,
      depth: state.depth,
      reference: state.reference,
      library: activeVersion(),
      count: size(),
      calls: qty(),
      pct: 0,
    }));
    timer = setInterval(() => {
      const inFlight = results.filter((r) => r.pct < 100).slice(0, state.parallel);
      for (const r of inFlight) r.pct = Math.min(100, r.pct + 10);
      if (results.every((r) => r.pct === 100)) {
        clearInterval(timer);
        timer = 0;
        history = [...results, ...history].slice(0, 60);
        render();
      } else if (tab === "verify") $("results").innerHTML = table(results);
    }, 130);
    render();
    $("results").scrollIntoView({
      block: "start",
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }
  function download() {
    const data = {
      simulation: true,
      version,
      data_source: "public_model_ids_with_synthetic_outcomes",
      real_requests: 0,
      samples: results.map((r) => ({
        model: r.model,
        endpoint: r.host,
        simulated_request_url: r.url,
        protocol: r.protocol,
        simulation: true,
        verdict: outcomes()[r.signal],
        reason: reason(r),
        guidance: evidence(r),
        sample_library: r.reference ? r.library : null,
        example_similarity_percent: signals[r.signal].sim,
        estimated_probes: r.calls,
      })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "verityprobe-simulation.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  document.addEventListener("input", e => {
    if (e.target.matches(".base-input")) editBase(e.target, false);
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Enter" && e.target.matches(".base-input") && !e.isComposing) {
      e.preventDefault();
      editBase(e.target, true);
      e.target.reportValidity();
    }
  });
  document.addEventListener("change", (e) => {
    const el = e.target;
    if (el.matches(".base-input")) {
      editBase(el, true);
      return;
    }
    if (el.matches(".base-presets")) {
      if (timer || !bases.includes(el.value)) return;
      const input = $(el.dataset.for);
      const other = [...document.querySelectorAll(".base-input")].find(
        field => field !== input && normalizeBase(field.value) === el.value
      );
      if (other && normalizeBase(input.value)) {
        other.value = normalizeBase(input.value);
        addressState(other).base = other.value;
      }
      input.value = el.value;
      el.value = "";
      editBase(input, true);
      input.focus({preventScroll:true});
      return;
    }
    if (el.id === "sample") {
      chosen = Number(el.value);
      render();
      return;
    }
    if (tab !== "verify" || timer) return;
    const index = Number(el.value);
    if (el.id === "stopSetting") {
      stopSetting = index;
      el.closest(".offline-lab").outerHTML=lab();
      $("stopSetting").focus({preventScroll:true});
      return;
    }
    if (el.name) state[el.name] = index;
    else if (el.id === "parallel") state.parallel = index + 1;
    else if (el.id === "model") {
      state.model = index;
      current().forEach(r => r.protocol = models[index].protocol);
    }
    else {
      const [field, n] = el.id.split("-"),
        item = current()[Number(n)];
      if (field === "target") {
        const previous = current().find((row) => row.target === index);
        if (previous) {
          previous.target=item.target;
          if (state.layout!==2) previous.protocol = models[previous.target].protocol;
        }
        item.target = index;
        if(state.layout!==2) item.protocol = models[index].protocol;
      } else if (field === "scenario") item.signal = index;
      else if (field === "protocol") item.protocol = index;
    }
    results = [];
    const id = el.id,
      name = el.name;
    render();
    if (id) $(id)?.focus({ preventScroll: true });
    else if (name) document.querySelector(`input[name="${name}"]:checked`)?.focus({ preventScroll: true });
  });
  document.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const act = b.dataset.act || "";
    if (b.id === "langToggle") {
      english = !english;
      render();
      return;
    }
    if (b.hasAttribute("data-close")) {
      $("details").close();
      return;
    }
    if (b.dataset.tab) {
      tab = b.dataset.tab;
      render();
      return;
    }
    if (act === "guide") {
      guide();
      return;
    }
    if (act === "run") {
      run();
      return;
    }
    if (act === "export") {
      download();
      return;
    }
    const [method, param] = act.split("-");
    if (method === "archive" || method === "report") {
      report((method === "archive" ? history : results)[Number(param)]);
      return;
    }
    if (act === "rollback" || act === "restore") {
      if (timer) return;
      library=act==="restore"?3:Math.max(1,library-1);
      state=initial();
      chosen = state.model;
      results=[];
    } else if (act === "clear") history = [];
    else if (act === "verify" || act === "registry") tab = act;
    else if (act === "enrollTab") {
      const empty = available().find(m => !records.has(m.index));
      if (empty) chosen = empty.index;
      tab = "enroll";
    } else if (act === "enroll") {
      records.add(chosen);
      tab = "registry";
    } else if (timer) tab = "verify";
    else {
      if (act === "reset") state = initial();
      else if (method === "inspect") {
        tab = "verify";
        state.layout = 0;
        state.reference = 1;
        if (models[Number(param)].since > library) library = 3;
        state.sets[0][0].target = Number(param);
        state.sets[0][0].protocol = models[Number(param)].protocol;
        state.sets[0][0].signal = 0;
      } else if (act === "alternate") state.layout = state.layout === 2 ? 1 : 2;
      else if (act === "add" && state.layout === 2 && current().length < 20) {
        current().push({base: "", protocol: models[state.model].protocol, signal: 0});
      } else if (act === "add" && state.layout === 1) {
        const next = available().find(m => !current().some(x => x.target === m.index));
        if (next) current().push({target: next.index, protocol: next.protocol, signal: 0});
      } else if (method === "delete" && current().length > 2) current().splice(Number(param), 1);
      results = [];
    }
    render();
    if (act === "add" && state.layout === 2) $("target-" + (current().length - 1))?.focus();
  });
  render();
})();
