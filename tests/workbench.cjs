// Run from the project root with Playwright and Chromium installed.
// Serve all pages and API fixtures in memory. No web server or provider key is used.
const { chromium } = require("playwright");
const fs = require("node:fs"),
  assert = require("node:assert/strict");
const fixtures = {
  providers: ["openai", "anthropic", "gemini"].map((id) => ({
    id,
    label_zh: id,
    label_en: id,
    configured: false,
  })),
};
const errors = [],
  posts = [],
  calls = [];
const read = (id) => ({
  mode: "demo",
  report_id: "demo_" + id,
  target_base_url: "mock://test",
  claimed_model: id,
  verdict: "VERIFIED_GENUINE",
  composite_similarity: 0.97,
  similarity_status: "measured",
  summary_zh: "模拟",
  summary_en: "Simulation",
  layers: [],
  red_flags: [],
  reference_info: {},
  closest_models: [],
  closest_families: [],
  probe_stats: { total_calls: 203, duration_s: 1 },
});
const names = ["genuine_gpt", "gpt_as_deepseek", "claude_as_kimi", "partial_spoof_25pct"];
let jobs = new Map(),
  yes = true;
async function visit(browser, width = 1440, server = false) {
  const p = await browser.newPage({ viewport: { width, height: 970 }, serviceWorkers: "block" });
  const library = { version: 1, count: 6, released: "2026-12-24", automatic: !server, offline: server };
  if (server) Object.assign(library, { version: 2, previous: 1 });
  p.setDefaultTimeout(10000);
  p.on("pageerror", (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.on("dialog", (d) => (yes ? d.accept() : d.dismiss()));
  await p.route("**/*", async (r) => {
    const req = r.request(),
      url = new URL(req.url()),
      path = url.pathname;
    if (url.origin !== "http://ui.test") {
      calls.push("unexpected host");
      return r.abort();
    }
    if (path === "/" || /^\/static\/[a-z.]+$/.test(path))
      return r.fulfill({ path: "src/verityprobe/web" + (path === "/" ? "/static/index.html" : path) });
    const json = (obj) => r.fulfill({ json: obj });
    if (path === "/api/presets")
      return json({ ...fixtures, server, relay_hosts: server ? ["relay.example"] : [] });
    if (server && path === "/api/provider-models") {
      assert.deepEqual(req.postDataJSON(), { preset_id: "openai", api_key: "temp-example" });
      return json({ models: ["sim-model"] });
    }
    if (path === "/api/library") return json(library);
    if (path.startsWith("/api/library/")) {
      assert.equal(req.method(), "POST");
      assert.deepEqual(req.postDataJSON(), {});
      const op = path.split("/").at(-1);
      assert.ok(["update", "enable", "disable", "rollback", "unpin"].includes(op));
      if (op === "update" || op === "enable" || op === "unpin")
        Object.assign(library, { version: 2, previous: 1, pinned: false });
      if (op === "rollback") Object.assign(library, { version: 1, previous: null, pinned: true });
      if (op !== "update") library.automatic = op === "enable";
      return json(library);
    }
    if (path === "/api/history") return json({ items: [] });
    if (path === "/api/profiles") return json({
      profiles: [{
        profile_id: "dist_test_opus", model_id: "claude-opus-5-6", family: "anthropic",
        depth: "standard", source: "official", distributed: true, probe_count: 18, has_tokenizer: true,
        health: { usable: true, valid: 180, planned: 180, age_days: 1, zh: "短答可用", en: "Usable",
          tasks: { behavior_completed: 2, behavior_total: 6, hard_completed: 4, hard_total: 4, limited: true } },
      }],
    });
    if (path === "/api/health") return json({ status: "ok" });
    if (path === "/api/demo") {
      const { scenario } = req.postDataJSON();
      assert.ok(names.includes(scenario));
      return json({ report: read(scenario), job_id: "job_demo_" + scenario });
    }
    if (path === "/api/jobs/verify-batch") {
      const plan = req.postDataJSON();
      posts.push(plan);
      const ids = plan.items.map((item, i) => {
        const id = "job_" + String(posts.length * 100 + i).padStart(10, "0");
        jobs.set(id, { item, i, n: 0 });
        return id;
      });
      return json({ job_ids: ids });
    }
    const id = path.split("/").at(-1);
    if (jobs.has(id)) {
      const j = jobs.get(id);
      j.n++;
      if (j.n < 2)
        return json({
          status: j.i < 2 ? "running" : "queued",
          progress: { done: 2, total: 10, message: "短答采样" },
        });
      if (j.i === 1) return json({ status: "failed", error: "模拟超时 <no-inject>" });
      let result = read(names[j.i % 4]);
      result.claimed_model = j.item.target_model;
      result.target_base_url = j.item.target_base_url;
      result.mode = j.item.mode;
      if (result.mode === "registry") {
        result.reference_info = {
          model_id: "canonical",
          library_version: 1,
          sibling_check: { reason: "settings", available: false, claim: "canonical", other: "alternative" },
        };
      }
      if (j.i === 2) {
        result.verdict = "INCONCLUSIVE";
        result.similarity_status = "insufficient_data";
        result.composite_similarity = 1;
      }
      return json({ status: "completed", result });
    }
    calls.push(path);
    return r.abort();
  });
  await p.goto("http://ui.test/");
  await p.waitForSelector("#serviceHealth:not(:empty)");
  return p;
}
(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const p = await visit(browser);

    await p.getByText("同址多模型", { exact: true }).click();

    await p.getByText("多址同模型", { exact: true }).click();

    const mobile = await visit(browser, 390);

    await coverageHints(p);
    await tests(p, mobile);
    for (const page of [p, mobile]) {
      await page.evaluate((report) => {
        report.mode = "registry";
        report.verdict = "SUSPICIOUS_MODIFIED";
        report.reference_info = {
          model_id: "declared",
          library_version: 1,
          sibling_check: {
            reason: "other",
            available: true,
            claim: "declared",
            other: "alternative<no-inject>",
            claim_jsd: 0.42,
            other_jsd: 0.09,
            toward_claim_p: 0.8,
            toward_other_p: 0.0001,
            threshold: 0.0025,
          },
        };
        document.querySelector("#reportContainer").hidden = false;
        renderReport(report, "reportContainer");
      }, read("demo-sibling"));
      const panel = page.locator("#reportContainer .sibling-panel");
      assert.match(await panel.innerText(), /更接近同族/);
      assert.equal(await panel.locator("no-inject").count(), 0);
      await panel.locator("summary").click();
      assert.match(await panel.innerText(), /0.0025/);
      assert.match(await panel.innerText(), /0.0900/);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const english = await page.evaluate(() => {
        state.lang = "en";
        return siblingPanel({
          mode: "registry",
          reference_info: { sibling_check: { claim: "c", other: "b", reason: "both" } },
        });
      });
      assert.match(english, /Both directions/);
    }
    console.log("Passed desktop and mobile sibling comparison and batch export checks");
    const remote = await visit(browser, 390, true);
    await remote.waitForSelector("body.server-mode");
    assert.match(await remote.innerText(".page-head p"), /relay.example/);
    await remote.click('[data-tab="registry"]');
    await remote.click('[data-library="rollback"]');
    await remote.waitForSelector('[data-library="unpin"]:enabled');
    assert.match(await remote.innerText("#libraryTitle"), /v1/);
    await remote.click('[data-library="unpin"]');
    await remote.waitForSelector('#libraryPanel[data-pinned="false"]');
    assert.match(await remote.innerText("#libraryTitle"), /v2/);
    assert.ok(await remote.isHidden("#libraryAuto"));
    await remote.click('[data-tab="enroll"]');
    assert.equal(await remote.locator("[data-save-key]").count(), 0);
    await remote.fill("#eKey", "temp-example");
    await remote.click("#fetchModelsBtn");
    await remote.waitForFunction(() => document.querySelector("#eModelList option") !== null);
    await remote.selectOption("#ePreset", "gemini");
    assert.equal(await remote.inputValue("#eKey"), "");
    await remote.click("#langToggle");
    assert.match(await remote.innerText('[data-i18n="enroll_desc"]'), /disabled/);
    assert.equal(await remote.locator("[data-save-key]").count(), 0);
    assert.ok(await remote.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    console.log("Passed server credential and language checks");
    assert.deepEqual(errors, []);
    assert.deepEqual(calls, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e.stack);
  process.exitCode = 1;
});

async function tests(p, mobile) {
  const eq = async (sel, v) => assert.equal(await p.locator(sel).textContent(), v);
  const fill = async (sel, v) => p.locator(sel).fill(v);
  const modelrow = (i, key) =>
    p
      .locator("#modelRows .target-row")
      .nth(i)
      .locator('[data-input="' + key + '"]');
  const endpoint = (i, key) =>
    p
      .locator("#endpointRows .target-row")
      .nth(i)
      .locator('[data-input="' + key + '"]');
  await p.getByText("同址多模型", { exact: true }).click();
  await eq("#probeCount", "812");
  await p.click("#addTarget");
  await eq("#targetCount", "3");
  await fill("#vBaseUrl", "https://relay.example/v1");
  await fill("#vApiKey", "temp-shared-key");
  const vendors = ["openai", "anthropic", "gemini"],
    protocols = ["responses", "anthropic", "gemini"];
  const models = ["gpt-6-luna", "claude-haiku-5-5", "gemini-4-hydrogen"];
  for (let i = 0; i < 3; i++) {
    await modelrow(i, "model").fill(models[i]);
    await modelrow(i, "protocol").selectOption(protocols[i]);
    await modelrow(i, "preset").selectOption(vendors[i]);
    await fill("#official-" + vendors[i], "secret-" + i);
  }
  await modelrow(0, "ref").fill("gpt-6-luna");
  await p.selectOption("#batchMode", "responses");
  await p.click("#langToggle");
  await p.click("#langToggle");
  await eq("#probeCount", "1,218");
  await p.selectOption("#parallel", "3");

  yes = false;
  await p.click("#verifySubmitBtn");
  assert.equal(posts.length, 0);
  yes = true;
  await p.click("#verifySubmitBtn");
  await p.waitForSelector("#comparison:not([hidden])");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].concurrency, 3);
  assert.deepEqual(
    posts[0].items.map((x) => x.target_api_key),
    Array(3).fill("temp-shared-key"),
  );
  assert.deepEqual(
    posts[0].items.map((x) => x.official_api_key),
    ["secret-0", "secret-1", "secret-2"],
  );
  assert.deepEqual(
    posts[0].items.map((x) => x.official_preset),
    vendors,
  );
  assert.equal(posts[0].items[0].target_api_mode, "responses");
  assert.equal(posts[0].items[0].official_api_mode, "responses");
  assert.equal(posts[0].items[0].official_model, "gpt-6-luna");
  assert.equal(posts[0].items[2].target_provider, "gemini");
  assert.equal(posts[0].items[2].official_api_mode, "auto");
  assert.ok(
    !(await p.evaluate(() => JSON.stringify(sessionStorage) + JSON.stringify(localStorage))).includes(
      "secret-",
    ),
  );
  await p.waitForFunction(() => !document.querySelector("#verificationSetup").disabled);
  await eq("#batchCount", "已结束 3 / 3");
  assert.equal(await p.locator("#comparison tbody tr").count(), 3);
  assert.equal(await p.locator("#comparison no-inject").count(), 0);
  assert.equal(await p.locator("#comparison tbody tr").nth(2).locator("td").nth(2).innerText(), "—");
  await p.click("[data-detail='0']");
  assert.ok(await p.locator("#reportContainer .verdict-title").isVisible());
  const saving = p.waitForEvent("download");
  await p.click("#exportSummary");
  const download = await saving;
  const raw = fs.readFileSync(await download.path(), "utf8"),
    out = JSON.parse(raw);
  assert.equal(out.length, 3);
  assert.equal(out[2].similarity, null);
  assert.equal(out[1].status, "failed");
  assert.ok(!/secret-|temp-shared-key/.test(raw));
  await p.getByText("多址同模型", { exact: true }).click();
  await p.click('input[name="vMode"][value="registry"]');
  await p.waitForSelector("#vMatchSettings");
  assert.equal(await p.isChecked("#vMatchSettings"), false);
  await p.check("#vMatchSettings");
  assert.match(await p.innerText("#costHint"), /可能增加用量/);
  await p.click("#langToggle");
  assert.match(await p.innerText("#matchDetail"), /256/);
  await p.click("#langToggle");
  await fill("#sharedModelId", "gpt-6-luna");
  await fill("#vOffModel", "canonical");
  await endpoint(0, "url").fill("https://a.example/v1");
  await endpoint(1, "url").fill("https://a.example/v1/");
  await p.click("#verifySubmitBtn");
  assert.equal(posts.length, 1);
  assert.match(await p.locator("#verifyError").innerText(), /重复/);
  await endpoint(1, "url").fill("https://b.example/v1");
  for (let i = 0; i < 2; i++) {
    await endpoint(i, "key").fill("temp-unique-" + i);
    await endpoint(i, "protocol").selectOption(["responses", "chat_completions"][i]);
  }
  await endpoint(0, "url").fill("https://c.example/v1");
  assert.equal(await endpoint(0, "key").inputValue(), "");
  assert.equal(await endpoint(1, "key").inputValue(), "temp-unique-1");
  await endpoint(0, "key").fill("temp-unique-0");

  await p.locator("[data-i18n=depth_quick]").click();
  await eq("#probeCount", "142");
  assert.equal(await p.isVisible("#vMatchSettings"), false);
  assert.equal(await p.isChecked("#vMatchSettings"), false);
  await p.click("#verifySubmitBtn");
  await p.waitForSelector("#comparison progress");
  assert.equal(posts.length, 2);
  assert.deepEqual(
    posts[1].items.map((x) => x.target_api_key),
    ["temp-unique-0", "temp-unique-1"],
  );
  assert.deepEqual(
    posts[1].items.map((x) => x.target_model),
    ["gpt-6-luna", "gpt-6-luna"],
  );
  assert.deepEqual(
    posts[1].items.map((x) => x.target_api_mode),
    ["responses", "chat_completions"],
  );
  assert.ok(posts[1].items.every((x) => x.official_api_key === "" && x.official_model === "canonical"));
  assert.ok(posts[1].items.every((x) => x.match_settings === false));
  await p.reload();
  await p.waitForFunction(() => document.querySelector("#batchCount").textContent.includes("2 / 2"));
  assert.equal(posts.length, 2);
  assert.match(await p.innerText("#comparison tbody"), /设置不可比/);
  await p.click("[data-detail='0']");
  await p.waitForSelector(".sibling-panel");
  assert.match(await p.innerText(".sibling-panel"), /设置不可比/);
  assert.equal(await p.locator(".sibling-panel details").count(), 0);
  const batchSaving = p.waitForEvent("download");
  await p.click("#exportSummary");
  const batch = JSON.parse(fs.readFileSync(await (await batchSaving).path(), "utf8"));
  assert.equal(batch[0].sibling_check.reason, "settings");
  assert.equal(batch[0].library_version, 1);
  assert.ok(!JSON.stringify(batch).includes("temp-unique"));
  await p.click("[data-open=demoDialog]");
  await p.click("#demoCompare");
  await p.waitForFunction(() => document.querySelector("#batchCount").textContent.includes("4 / 4"));

  await p.click("#resetTargets");
  await p.getByText("同址多模型", { exact: true }).click();
  await p.click("#addTarget");
  await p.locator("#modelRows [data-remove]").first().click();
  await eq("#targetCount", "2");
  await p.click("[data-open=guideDialog]");
  await p.keyboard.press("Escape");
  for (const x of [p, mobile]) {
    for (const tab of ["enroll", "registry", "history", "verify"]) {
      await x.click('[data-tab="' + tab + '"]');
      await x.waitForTimeout(100);
      if (tab === "registry") {
        await x.waitForSelector("#libraryPanel:not([hidden])");
        assert.match(await x.innerText("#libraryTitle"), /v1/);
        await x.click("#libraryAuto");
        await x.waitForSelector('[data-library="enable"]:enabled');
        await x.click('[data-library="update"]');
        await x.waitForSelector('[data-library="rollback"]:enabled');
        assert.match(await x.innerText("#libraryTitle"), /v2/);
        await x.click('[data-library="rollback"]');
        await x.waitForSelector('#libraryPanel[data-pinned="true"]');
        assert.match(await x.innerText("#libraryTitle"), /v1/);
        yes = false;
        await x.click("#libraryAuto");
        assert.equal(await x.getAttribute("#libraryPanel", "data-pinned"), "true");
        yes = true;
        await x.click("#libraryAuto");
        await x.waitForSelector('[data-library="disable"]:enabled');
        assert.match(await x.innerText("#libraryTitle"), /v2/);
      }
      assert.equal(
        await x.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        true,
        tab + " overflows " + x.viewportSize().width,
      );
    }
  }
  await mobile.getByText("多址同模型", { exact: true }).click();
  await mobile.click("#addTarget");
  await mobile.click("[data-open=demoDialog]");
  await mobile.click("#demoCompare");
  await mobile.waitForSelector("#comparison tbody");

  assert.equal(await mobile.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  console.log(
    "Passed model/endpoint configuration, credential boundaries, refresh, estimate, report and export checks",
  );
}

async function coverageHints(p) {
  const id = "claude-opus-5-6";
  const check = async (limited, cap) => {
    assert.equal(/仅可筛查差异|only screen for drift/.test(await p.innerText("#registryNote")), limited);
    assert.equal((await p.innerText("#costHint")).includes("1,024"), cap);
  };
  await p.click('input[name="layout"][value="single"]');
  await p.click('input[name="vMode"][value="registry"]');
  await p.waitForSelector('#enrolledModels option', { state: "attached" });
  await check(false, false);
  await p.fill("#vApiKey", "test-only");
  await p.fill("#vModel", id.toUpperCase());
  await check(true, false);
  await p.selectOption("#vProvider", "anthropic");
  await check(true, true);
  await p.fill("#vModel", "alias");
  await check(false, false);
  await p.fill("#vOffModel", id);
  await check(true, true);
  await p.click("#langToggle");
  assert.match(await p.innerText("#registryNote"), /only screen for drift/);
  await p.click("#langToggle");
  assert.equal(await p.inputValue("#vApiKey"), "test-only");
  await p.click('input[name="layout"][value="models"]');
  await check(false, false);
  const row = p.locator("#modelRows .target-row").nth(1);
  await row.locator('[data-input="protocol"]').selectOption("anthropic");
  await row.locator('[data-input="ref"]').fill(id);
  await check(true, true);
  await row.locator('[data-input="ref"]').fill("");
  await check(false, false);
  await p.click('input[name="layout"][value="endpoints"]');
  await check(true, false);
  await p.locator('#endpointRows [data-input="protocol"]').last().selectOption("anthropic");
  await check(true, true);
  await p.fill("#vOffModel", "");
  await p.fill("#sharedModelId", "claude-haiku-5-5");
  await check(false, false);
  await p.fill("#sharedModelId", id);
  await check(true, true);
  await p.click("#resetTargets");
  await p.selectOption("#vOffPreset", "anthropic");
  await p.fill("#vOffModel", "claude-opus-5.6");
  assert.ok(await p.isHidden("#registryNote"));
  assert.match(await p.innerText("#costHint"), /1,024/);
  await p.click("#resetTargets");
  assert.doesNotMatch(await p.innerText("#costHint"), /1,024/);
  assert.match(await p.textContent("#profilesTableWrap"), /行为题 2\/6.*仅可筛查差异/);
  console.log("Passed screening warnings, model aliases, protocol budgets and resets across three layouts");
}
