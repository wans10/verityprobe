// Static UI walkthrough. All data is fictional, stays in memory, and resets on reload.
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const icon = (name) => `<svg class="ico" aria-hidden="true"><use href="#ic-${name}"></use></svg>`;
  const models = ["demo-orion", "demo-lyra", "demo-vega", "demo-atlas", "demo-cetus", "demo-nova"];
  const bases = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"].map((id) => `${id}.example/v1`);
  const protocols = ["Responses", "Messages", "generateContent", "Chat Completions"];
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
  const explanations = () => [
    tr(
      "本组模拟回答与参考接近。一次抽样仍可能漏掉低比例替换。",
      "Responses resemble the reference. A sample can still miss infrequent substitutions.",
    ),
    tr(
      "短答偏好出现差异。采样设置或系统提示也可能影响结果，建议换时段复测。",
      "Response preferences shifted. Check settings and system prompts, then retest.",
    ),
    tr(
      "短答和分词计数都偏离参考，值得复核上游版本。这个示例无法证明实际使用的模型。",
      "Both short answers and token counts differ. Check the upstream version before drawing conclusions.",
    ),
    tr(
      "可比较的回答不足，不显示综合相似度。缺失的数据也不会按零分处理。",
      "Too few usable responses. Missing evidence is left unscored.",
    ),
  ];
  const targets = (n) => Array.from({ length: n }, (_, i) => ({ target: i, protocol: i % 3, signal: i % 4 }));
  const initial = () => ({
    layout: 1,
    base: 0,
    model: 0,
    reference: 0,
    depth: 1,
    parallel: 2,
    sets: [targets(1), targets(3), targets(3)],
  });
  let state = initial(),
    tab = "verify",
    results = [],
    history = [],
    timer = 0,
    chosen = 3;
  const records = new Set([0, 1, 2]);
  const current = () => state.sets[state.layout];
  const qty = () => levels[state.depth] * (state.reference === 0 ? 2 : 1);
  const simulate = () => tr("模拟预览", "Demo");
  const opt = (list, index) =>
    list.map((v, i) => `<option value="${i}" ${index === i ? "selected" : ""}>${v}</option>`).join("");
  const pick = (id, label, values, index) => `<div class="field"><label for="${id}">${label}</label>
    <select id="${id}">${opt(values, index)}</select></div>`;
  const tool = (action, ico, text, cls = "quiet-btn") =>
    `<button class="${cls}" data-act="${action}" type="button">${icon(ico)}${text}</button>`;
  const head = (
    title,
    desc,
  ) => `<div class="page-head"><div><h1 class="page-title">${title}</h1><p class="notice">${desc}</p></div>
    ${tool("guide", "book", tr("预览说明", "Guide"), "btn btn-secondary")}</div>`;
  const info = (text) => `<div class="center-note tip">${icon("shield")}<span>${text}</span></div>`;
  const baseLabel = () => tr("示例 API 地址", "Example endpoint");
  const modelLabel = () => tr("示例模型 ID", "Example model ID");

  function targetRow(item, i) {
    const byApi = state.layout === 2,
      single = state.layout === 0;
    const label = byApi ? "API" : tr("模型", "Model");
    const fields = `<div class="field-grid preview-row">
      ${pick("target-" + i, byApi ? baseLabel() : modelLabel(), byApi ? bases : models, item.target)}
      ${pick("protocol-" + i, tr("接口协议", "Protocol"), protocols, item.protocol)}
      ${pick("scenario-" + i, tr("预设模拟结果", "Simulated outcome"), outcomes(), item.signal)}</div>`;
    return `<div class="target-row"><div class="target-row-title"><span data-index="${i + 1}">${label} ${i + 1}</span>
      <button type="button" class="quiet-btn" data-act="delete-${i}" aria-label="${tr("移除", "Remove")} ${i + 1}"
        ${single || current().length <= 2 ? "disabled" : ""}>${icon("trash")}</button></div>${fields}</div>`;
  }

  function setup() {
    const count = current().length;
    const endpoint = state.layout === 2;
    const shared = endpoint
      ? pick("model", tr("共享模型 ID", "Shared model"), models, state.model)
      : pick("base", baseLabel(), bases, state.base);
    const hint =
      state.layout === 1
        ? tr(
            "每个模型可选择不同协议，所有示例共用上方地址。",
            "Choose protocols for multiple models at one endpoint.",
          )
        : endpoint
          ? tr("各地址使用同一个模型 ID 和对照基准。", "Compare endpoints using one model and one reference.")
          : tr(
              "选择一组虚构样本，体验完整的核验报告。",
              "Choose a fictional sample to explore a verification report.",
            );
    const baseline = [
      [tr("官方实时对照", "Live comparison"), tr("演示双端核验", "Simulate two sides")],
      [tr("本地指纹库", "Local registry"), tr("演示单端核验", "Simulate one side")],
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
        "<strong>交互预览</strong> · 所有地址、模型和结果均为虚构示例，不接收密钥，不调用真实 API。",
        "<strong>Interactive demo</strong> · Fictional data only. No keys or real API calls.",
      ),
    )}
      <fieldset class="work-grid" id="verificationSetup" ${timer ? "disabled" : ""}>
        <div class="card config">
          <div class="section-head"><h2>${icon("target")}${tr("检测目标", "Targets")}</h2>${tool("reset", "reset", tr("重置", "Reset"))}</div>
          <div class="segments">${inputs}</div>
          <div class="shared">${shared}</div>
          <p class="tip mode-tip">${hint}</p>
          <div id="rows">${current().map(targetRow).join("")}</div>
          ${state.layout && count < 6 ? tool("add", "plus", endpoint ? tr("添加 API 地址", "Add API") : tr("添加模型", "Add model"), "add-row") : ""}
          <div class="section-head baseline"><h2>${icon("shield")}${tr("对照基准", "Reference")}</h2></div>
          <div class="mode-switch">${baseline.map(([name, sub], i) => `<label class="radio-card"><input type="radio" name="reference" value="${i}" ${i === state.reference ? "checked" : ""}><span><strong>${name}</strong><small>${sub}</small></span></label>`).join("")}</div>
          ${info(tr("预览仅展示操作流程。实际核验请使用本地版，并配置可用的官方对照或同型号指纹。", "Use the local application with an official endpoint or a matching fingerprint for real checks."))}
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
            `<strong>${r.model}</strong><small>${r.host}</small>`,
            status,
            complete && sample.sim != null ? sample.sim + "%" : "—",
            complete ? sample.seconds + "s" : "—",
            r.calls,
            complete ? tool(action + "-" + i, "arrow", tr("查看详情", "Details")) : "—",
          ];
          return `<tr>${cells.map((s, k) => `<td class="${k === 1 ? "progress-cell" : ""}" ${k ? 'data-title="' + cols[k] + '"' : ""}>${s}</td>`).join("")}</tr>`;
        })
        .join(
          "",
        )}</tbody></table></div><p class="tip">${tr("分数和耗时为预设示例，不能用于评价真实服务。", "Scores and durations are examples only, not real service measurements.")}</p></div>`;
  }

  function report(r) {
    const sample = signals[r.signal];
    const labels = english
      ? ["Short answers", "Token counts", "Style", "Hard tasks"]
      : ["短答分布", "分词计数", "回答风格", "高难度任务"];
    dialog(
      tr("模拟核验报告", "Simulated report"),
      `<strong>${r.model} · ${r.host}</strong>
      <p>${r.protocol} · ${depths()[r.depth]} · ${r.reference ? tr("本地指纹库", "Local registry") : tr("官方实时对照", "Live comparison")}</p>
      <span class="status-chip chip-${sample.color}">${outcomes()[r.signal]}</span>
      <div class="step"><strong>${tr("模拟相似度", "Example similarity")}</strong><span class="headline">${sample.sim == null ? "—" : sample.sim + "%"}</span></div>
      ${labels.map((v, i) => `<div class="step"><span>${v}</span><strong>${sample.layers[i] === null ? "—" : sample.layers[i] + "%"}</strong></div>`).join("")}
      <p>${explanations()[r.signal]}</p>
      ${info(tr("预设模拟值，不是实测数据。", "Fictional values for this walkthrough."))}`,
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
          "本页没有真实模型调用。所有记录在刷新后清空，导出的示例文件只包含模拟数据。",
          "No real API calls. Refreshing clears this session. Exports contain simulated data only.",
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
      tr("本页只展示模拟数据，刷新后恢复初始状态。", "Fictional examples only. Reload to reset."),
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
      ${pick("sample", modelLabel(), models, chosen)}
      ${info(tr("本页仅模拟添加记录，无需提供密钥。真实采集需在本地版运行。", "Add a mock record without credentials. Real enrollment runs in the local app."))}
      <div class="action-bar">${records.has(chosen) ? tool("registry", "db", tr("已添加，查看指纹库", "Already added · View library"), "btn btn-secondary") : tool("enroll", "plus", tr("添加到模拟指纹库", "Add to sample library"), "btn btn-primary")}</div></div>`
      );
    return (
      intro +
      `<div class="section-head"><h2>${icon("db")}${records.size} ${tr("份示例指纹", "sample profiles")}</h2>${tool("enrollTab", "plus", tr("添加示例", "Add example"))}</div>
    <div class="mock-list">${Array.from(
      records,
      (
        i,
      ) => `<div class="card"><div class="section-head"><h2>${icon("finger")}${models[i]}</h2><span class="detected">${simulate()}</span></div>
    <p class="tip">${tr("标准档 · 18 题 × 10 次", "Standard · 18 prompts × 10 draws")}</p>
    ${tool("inspect-" + i, "scan", tr("使用此模型模拟核验", "Try this model"))}</div>`,
    ).join("")}</div>`
    );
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
    $("langToggle").textContent = english ? "中文" : "EN";
    $("notice").textContent = tr(
      "VerityProbe · 模拟预览，仅使用浏览器内的示例。",
      "VerityProbe · In-browser simulation only.",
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
      if (results.length) $("results").innerHTML = table(results);
    }
  }
  function run() {
    if (timer) return;
    results = current().map((r) => ({
      model: models[state.layout === 2 ? state.model : r.target],
      host: bases[state.layout === 2 ? r.target : state.base],
      protocol: protocols[r.protocol],
      signal: r.signal,
      depth: state.depth,
      reference: state.reference,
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
      real_requests: 0,
      samples: results.map((r) => ({
        model: r.model,
        endpoint: r.host,
        protocol: r.protocol,
        verdict: outcomes()[r.signal],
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

  document.addEventListener("change", (e) => {
    const el = e.target;
    if (el.id === "sample") {
      chosen = Number(el.value);
      render();
      return;
    }
    if (tab !== "verify" || timer) return;
    const index = Number(el.value);
    if (el.name) state[el.name] = index;
    else if (el.id === "parallel") state.parallel = index + 1;
    else if (el.id === "base" || el.id === "model") state[el.id] = index;
    else {
      const [field, n] = el.id.split("-"),
        item = current()[Number(n)];
      if (field === "target") {
        const previous = current().find((row) => row.target === index);
        if (previous) previous.target = item.target;
        item.target = index;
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
    if (act === "clear") history = [];
    else if (act === "verify" || act === "registry") tab = act;
    else if (act === "enrollTab") {
      const empty = models.findIndex((_, i) => !records.has(i));
      if (empty !== -1) chosen = empty;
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
        state.sets[0][0].target = Number(param);
      } else if (act === "alternate") state.layout = state.layout === 2 ? 1 : 2;
      else if (act === "add") {
        const n = models.findIndex((_, i) => !current().some((x) => x.target === i));
        if (n !== -1) current().push({ target: n, protocol: n % 3, signal: n % 4 });
      } else if (method === "delete" && current().length > 2) current().splice(Number(param), 1);
      results = [];
    }
    render();
  });
  render();
})();
