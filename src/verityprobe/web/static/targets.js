// Optional shortcuts for editable fields. Only offer IDs in the active signed catalog.
const targetFields = (() => {
  const $ = (id) => document.getElementById(id);
  const t = (zh, en) => state.lang === "zh" ? zh : en;
  const bases = ["https://api.llmhub.com.cn", "https://api.omninodetech.com"];
  const groups = [
    ["OpenAI", "openai", "responses", ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"]],
    ["Anthropic", "anthropic", "anthropic", ["claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"]],
    ["Google", "gemini", "gemini", ["gemini-4-carbon", "gemini-4-neon", "gemini-helium", "gemini-4-hydrogen"]],
  ];
  const ids = groups.flatMap((group) => group[3]);
  const rank = (name) => ids.includes(name) ? ids.indexOf(name) : ids.length;
  const groupFor = (id) => groups.find((group) => group[3].includes(id));
  const field = (row, name) => row.querySelector(`[data-input="${name}"]`);
  const origins = new WeakMap();

  // Match providers.api_prefix, including pasted resources. Keep the original
  // input intact so explicit Chat / Responses paths still control auto mode.
  function prefix(path) {
    const segments = path.replace(/\/+$/, "")
      .replace(/(?:\/(?:chat\/completions|completions|responses|messages|models(?:\/[^/]+:generateContent)?)\/*){1,2}$/i, "")
      .split("/");
    while (segments.length && ["v1", "v1beta", ""].includes(segments.at(-1).toLowerCase())) segments.pop();
    return segments.join("/");
  }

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

  function clearKey(key) {
    key.value = "";
    key.type = "password";
    const button = key.nextElementSibling;
    if (button?.matches(".reveal")) {
      button.setAttribute("aria-pressed", "false");
      button.setAttribute("aria-label", t("显示密钥", "Show key"));
    }
  }

  function updateAddress(input, commit) {
    const url = address(input.value);
    const key = input.id === "vBaseUrl" ? $("vApiKey") :
      input.id === "iBaseUrl" ? $("iApiKey") : field(input.closest(".target-row"), "key");
    if (key.value && (!url || origins.get(input) !== url.origin)) clearKey(key);
    origins.set(input, url?.origin);
    if (commit && url && !/^https?:\/\//i.test(input.value)) input.value = "https://" + input.value.trim();
    const message = input.value && !url
      ? t("请输入 HTTP(S) 地址，去掉账号、密钥、查询参数和片段。",
          "Use an HTTP(S) URL without credentials, query or fragment.")
      : "";
    input.setCustomValidity(message);
    $(input.id + "-error").textContent = message;
  }

  function pickerOptions(picker) {
    const input = $(picker.dataset.for);
    const isBase = input.type === "url";
    const title = isBase ? t("预设", "Presets") : t("型号", "Models");
    picker.setAttribute("aria-label", isBase ? t("选择预设地址", "Choose preset URL")
      : t("选择模型", "Choose model") + " · " + input.closest(".field").querySelector("label").textContent);
    const empty = new Option(title, "", true, true);
    empty.disabled = true;
    picker.replaceChildren(empty);
    if (isBase) {
      for (const url of bases) {
        if (state.relayHosts && (!state.server || state.relayHosts.includes(new URL(url).hostname)))
          picker.add(new Option(url, url));
      }
    } else {
      const signed = new Set(state.profiles.filter(p => p.distributed).map(p => p.model_id));
      for (const [label, provider, , names] of groups) {
        if (!state.presets.some(p => p.id === provider)) continue;
        if (input.id === "eModel" && provider !== $("ePreset").value) continue;
        const group = document.createElement("optgroup");
        group.label = label;
        for (const name of names) if (signed.has(name)) group.append(new Option(name, name));
        if (group.children.length) picker.append(group);
      }
    }
    picker.hidden = picker.options.length === 1;
  }

  function reload() {
    document.querySelectorAll(".base-presets, .model-presets").forEach(pickerOptions);
  }

  function chooseModel(input) {
    const [, vendor, protocol] = groupFor(input.value);
    if (input.id === "eModel") return;
    if (input.id === "iModel") {
      $("iProvider").value = protocol;
      $("iProvider").dispatchEvent(new Event("change"));
      return;
    }
    const row = input.closest(".target-row");
    const preset = row ? field(row, "preset") : $("vOffPreset");
    const reference = row ? field(row, "ref") : $("vOffModel");
    if (input !== reference) {
      if (row) field(row, "protocol").value = protocol;
      else if (input.id === "vModel") $("vProvider").value = protocol;
      else document.querySelectorAll('#endpointRows [data-input="protocol"]').forEach(el => el.value = protocol);
      // Respect a separately specified reference, including a manual alias.
      if (reference.value.trim()) return;
    }
    if (preset.value !== vendor) {
      preset.value = vendor;
      preset.dispatchEvent(new Event("change", { bubbles: true }));
    }
  }

  function attach(input) {
    const isBase = input.type === "url";
    const box = document.createElement("div");
    box.className = "picker-control";
    const host = input.closest(".control") || input;
    host.replaceWith(box);
    const picker = document.createElement("select");
    picker.dataset.for = input.id;
    picker.className = isBase ? "base-presets" : "model-presets";
    box.append(input, picker);
    pickerOptions(picker);
    if (isBase) {
      input.autocomplete = "off";
      input.spellcheck = false;
      const error = document.createElement("small");
      error.className = "base-error";
      error.setAttribute("role", "status");
      error.id = input.id + "-error";
      input.setAttribute("aria-describedby", error.id);
      box.after(error);
      input.addEventListener("change", () => updateAddress(input, true));
      input.addEventListener("input", () => updateAddress(input, false));
    }
    picker.addEventListener("change", () => {
      if (!picker.value) return;
      input.value = picker.value;
      picker.value = "";
      if (!isBase) chooseModel(input);
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.focus({ preventScroll: true });
    });
  }

  function routeLine(parent) {
    const line = document.createElement("div");
    line.className = "route-line";
    line.innerHTML = "<span>POST</span><code></code>";
    parent.append(line);
    return line;
  }

  function addRow(row, models) {
    if (models) {
      attach(field(row, "model"));
      attach(field(row, "ref"));
    } else {
      attach(field(row, "url"));
      const group = groupFor($("sharedModelId").value);
      if (group) field(row, "protocol").value = group[2];
    }
    routeLine(row);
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

  function preview(line, input, selection, model, reference = "") {
    const url = address(input.value);
    const name = model.trim();
    line.hidden = !url || !name;
    const code = line.querySelector("code");
    code.textContent = "";
    if (line.hidden) return;
    let mode = selection;
    if (mode === "openai_compat") {
      const path = url.pathname.replace(/\/+$/, "").toLowerCase();
      const prefer = path.endsWith("/responses") || url.hostname === "api.openai.com" ||
        aliasReference(name, reference, selection) ||
        /^(?:openai\/)?(?:gpt-|chatgpt-|o[134](?:-|$))/i.test(name);
      mode = prefer && !path.endsWith("/chat/completions") ? "responses" : "chat_completions";
    }
    const base = prefix(url.pathname);
    const native = mode === "anthropic" || mode === "gemini";
    const custom = /\/v[34]$/.test(base) || base.includes("/compatible-mode/");
    const explicit = /^\/+v1(?:beta)?(?:\/|$)/i.test(url.pathname.slice(base.length));
    const version = !native && custom && !explicit ? "" : "/v1";
    // Never mirror arbitrary URL paths or private aliases in the preview.
    const mount = !base ? "" : /^\/v[34]$/.test(base) ? base : "/…";
    const modelId = name.replace(/^models\//, "");
    const paths = {
      responses: version + "/responses", chat_completions: version + "/chat/completions",
      anthropic: "/v1/messages", gemini: "/v1beta/models/" + (ids.includes(modelId) ? modelId : "{model}") + ":generateContent",
    };
    code.textContent = url.origin + mount + paths[mode];
    if (selection === "openai_compat" && !/\/(responses|chat\/completions)\/*$/i.test(url.pathname))
      code.textContent += t("（自动，首选）", " (auto, first choice)");
  }

  function routes() {
    const layout = document.querySelector('input[name="layout"]:checked').value;
    const single = $("singleTarget").querySelector(".route-line");
    if (layout === "single") preview(single, $("vBaseUrl"), $("vProvider").value,
      $("vModel").value, $("vOffModel").value);
    else for (const row of $(layout === "models" ? "modelRows" : "endpointRows").children) {
      preview(row.querySelector(".route-line"), field(row, "url") || $("vBaseUrl"),
        field(row, "protocol").value, (field(row, "model") || $("sharedModelId")).value,
        (field(row, "ref") || $("vOffModel")).value);
    }
    preview($("identifyPath"), $("iBaseUrl"), $("iProvider").value, $("iModel").value);
  }

  function setup() {
    for (const id of ["vBaseUrl", "vModel", "sharedModelId", "vOffModel", "iBaseUrl", "iModel", "eModel"])
      attach($(id));
    routeLine($("singleTarget"));
    routeLine($("identifyForm")).id = "identifyPath";
    $("iModel").closest(".field-row").after($("identifyPath"));
    for (const form of [$("verifyForm"), $("identifyForm")]) {
      form.addEventListener("input", routes);
      form.addEventListener("change", routes);
    }
    $("verifyForm").addEventListener("reset", () => {
      origins.delete($("vBaseUrl"));
      $("vBaseUrl").setCustomValidity("");
      $("vBaseUrl-error").textContent = "";
    });
    $("ePreset").addEventListener("change", () => {
      $("eModelList").replaceChildren();
      $("eModel").value = "";
      reload();
    });
  }
  return { setup, addRow, routes, reload, rank, clearKey, prefix, aliasReference, directRoute };
})();
