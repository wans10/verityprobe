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
async function visit(browser, width = 1440, server = false, expanded = false) {
  const p = await browser.newPage({ viewport: { width, height: 970 }, serviceWorkers: "block", offline: true });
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
    if (path === "/api/profiles" && expanded) {
      const entries = JSON.parse(fs.readFileSync("examples/p0-models.json")).models;
      return json({ profiles: entries.reverse().map(({ model, provider }) => ({
        profile_id: "test_" + model, model_id: model, provider, distributed: true, library_version:3,
        family: provider === "gemini" ? "google" : provider, depth: "standard", source: "official",
        health: { usable: true, valid: 180, planned: 180, age_days: 1, zh: "短答可用", en: "Usable" },
      })) });
    }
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
      const report = read(scenario);
      report.mode = "registry";
      if (scenario === names[1]) {
        report.verdict = "FAKE_SPOOFED";
        report.reference_info = {
          directional_shift: {
            original_verdict:"SUSPICIOUS_MODIFIED", same_samples:true, rivals:1, varying_prompts:10,
            toward_p:0.0001, choice_p:0.01, other_p:0.02, varying_p:0.03, reverse_p:0.7, alternative_p:0.35,
          },
          sibling_check: {available: true, reason: "other", claim: "original", other: "alternative"},
          sibling_retest: {alternative: "alternative", alternative_p: 0.35, same_samples: true, stable_prompts: 18},
        };
      } else if (scenario === names[2]) {
        report.verdict = "SUSPICIOUS_MODIFIED";
        report.similarity_status = "sampling_mismatch";
        report.composite_similarity = null;
        report.reference_info.family_review = {
          original_verdict: "INCONCLUSIVE", stable_prompts: 18, same_samples: true,
        };
        report.reference_info.count_conflict = {matched_family: "google", common: 12, claim_exact: 0};
        report.reference_info.claim_check = {original_verdict:"SUSPICIOUS_MODIFIED",reason:"insufficient_support",same_samples:true};
      } else if (scenario === names[3]) {
        report.verdict = "FAKE_SPOOFED";
        report.reference_info.prompt_shift = {
          original_verdict: "SUSPICIOUS_MODIFIED", same_samples: true, triggered: true,
          choice_bound: 0.002, other_bound: 0.003, six_bound: 0.009, varying_bound: 0.021,
        };
        report.reference_info.routing_precision = {n_permutations: 49999, alert_repeated: false};
      }
      if (scenario === names[0]) {
        report.verdict = "SUSPICIOUS_MODIFIED";
        report.reference_info.metering_review = {
          original_verdict: "FAKE_SPOOFED", stable_prompts: 18, same_samples: true,
        };
      }
      return json({ report, job_id: "job_demo_" + scenario });
    }
    if (path === "/api/jobs/identify") {
      const body = req.postDataJSON();
      assert.equal(body.signed_pair, true);
      assert.equal(body.recheck_siblings, false);
      if (body.usage_check === true) {
        assert.ok(["anthropic","gemini"].includes(body.target_provider));
        assert.equal(body.target_api_mode ?? "auto", "auto");
        assert.ok(!body.reasoning_check);
        return json({job_id:"job_native_"+body.target_provider});
      }
      if (body.target_provider === "openai_compat") {
        assert.equal(body.reasoning_check, true);
        assert.equal(body.target_api_mode, "responses");
        return json({job_id:"job_reasoning_pair"});
      }
      assert.ok(!body.reasoning_check);
      assert.equal(body.target_provider, "gemini");
      assert.equal(body.target_model, "unlabeled");
      return json({ job_id: "job_profile_pair" });
    }
    if (path.startsWith("/api/jobs/job_native_")) {
      if (path.endsWith("/events")) return r.fulfill({
        contentType:"text/event-stream",body:'data: {"type":"completed"}\n\n'
      });
      const gemini=path.endsWith("_gemini");
      return json({result:{
        ...read("opaque"),mode:"identify",verdict:"INCONCLUSIVE",
        reference_info:{
          signed_pair:{candidate:gemini?"gemini-4-carbon":"claude-haiku-5-5"},
          reasoning_check:{status:gemini?"limited":"consistent",metric:"total_output",
            summary_zh:gemini?"输出计数完全相同，无法判断。":"按总输出用量比较。",
            summary_en:gemini?"Identical output counts. Inconclusive.":"Compared total output.",
            by_task:{[gemini?"ledger":"queue"]:{matching:4,opposite:0}}}
        }
      }});
    }
    if (path === "/api/jobs/job_reasoning_pair") {
      return json({result: {
        ...read("unlabeled"), mode: "identify", verdict:"INCONCLUSIVE",
        identification:{level:"family",family:"openai",model_id:null},
        reference_info:{library_version:2, matched_settings:true,
          signed_pair:{candidate:"gpt-6-luna",references:["gpt-6-luna","gpt-6.3-astra"]},
          reasoning_check:{status:"limited",summary_zh:"证据矛盾，无法判断<no-inject>",
            summary_en:"Insufficient <no-inject>",by_task:{grid:{matching:2,opposite:1},ledger:{opposite:2}}}}
      }});
    }
    if (["/api/jobs/job_profile_pair/events", "/api/jobs/job_reasoning_pair/events"].includes(path)) {
      return r.fulfill({ contentType: "text/event-stream", body: 'data: {"type":"completed"}\n\n' });
    }
    if (path === "/api/jobs/job_profile_pair") {
      return json({ result: {
        ...read("unlabeled"), mode: "identify", verdict: "INCONCLUSIVE",
        identification: {level:"family", family:"google", model_id:null},
        closest_models:[{model_id:"gemini-4-carbon", composite_similarity:0.98}],
        reference_info:{library_version:2, matched_settings:true,
          task_routing:{status:"clue",reference:"gemini-4-carbon",alternative:"other<no-inject>",
            behavior:{panel:{shared:5,scored:1}},
            summary_zh:"仅一道题偏向另一款<no-inject>",summary_en:"A single task favors the alternative."},
          signed_pair:{
          candidate:"gemini-4-carbon<no-inject>", references:["gemini-4-hydrogen","gemini-4-carbon"]
        }}
      }});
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
          task_routing:{status:"review",reference:"canonical",summary_zh:"输入计数偏移",summary_en:"Input counts shifted"},
          model_id: "canonical",
          library_version: 1,
          sibling_check: { reason: "settings", available: false, claim: "canonical", other: "alternative" },
        };
      }
      if (result.mode === "live_ab" && j.i === 0) {
        result.probe_stats.target = {short_rejections: {animal_en: {multiple_words: 1, "private-input": 1}}};
        result.probe_stats.official = {short_rejections: {city_world_en: {empty: 1}}};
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

    for (const width of [390, 1440]) {
      await checkTargetFields(browser, width);
      const pairPage = await visit(browser, width);
      await checkSignedPair(pairPage);
      const meterPage = await visit(browser, width);
      await checkReasoning(meterPage);
      await meterPage.close();
      const nativePage=await visit(browser,width);
      await checkNativeUsage(nativePage);
      await nativePage.close();
      await pairPage.close();
    }
    for (const width of [390, 1440]) {
      await checkDirectSetup(browser, width);
      const q = await visit(browser, width, false, true);
      await q.click('input[name="vMode"][value="registry"]');
      await q.waitForSelector('#enrolledModels option', { state: "attached" });
      await q.fill("#vBaseUrl","https://relay.example");
      await q.fill("#vModel","gateway-opaque");
      await q.fill("#vOffModel","gpt-6-luna");
      await q.selectOption("#vProvider","openai_compat");
      assert.match(await q.innerText("#registryNote"), /网关别名/);
      assert.match(await q.innerText("#singleTarget .route-line code"), /v1\/responses/);
      await q.fill("#vBaseUrl","https://relay.example/v1/chat/completions");
      assert.match(await q.innerText("#singleTarget .route-line code"), /v1\/chat\/completions/);
      await q.fill("#vBaseUrl","https://relay.example");
      await q.fill("#vOffModel","");
      assert.match(await q.innerText("#singleTarget .route-line code"), /v1\/chat\/completions/);
      await q.fill("#vModel","gpt-6-luna");
      await q.fill("#vApiKey","sample-key");
      await q.selectOption("#vProvider","responses");
      assert.match(await q.innerText("#directSetupText"), /Luna.*low/);
      assert.equal(await q.isChecked("#vDirectCheck"), false);
      assert.ok(!await q.isChecked("#vRepeatCheck"));
      await q.check("#vRepeatCheck");
      assert.match(await q.innerText("#costHint"), /193/);
      assert.ok(await q.isVisible("#oneMissingGroup"));
      assert.ok(!await q.isChecked("#vReviewOneMissing"));
      await q.check("#vReviewOneMissing");
      assert.match(await q.innerText("#oneMissingDetail"), /193/);
      let limited;
      await q.route("**/api/jobs/verify", (r) => {
        limited = r.request().postDataJSON();
        return r.fulfill({status:400,json:{detail:"mock validation"}});
      }, {times:1});
      await q.click("#verifySubmitBtn");
      await q.waitForSelector("#verifyError:not(.hidden)");
      assert.ok(limited.review_one_missing && limited.repeat_check && !limited.match_settings);
      assert.ok(await q.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      assert.equal(await q.innerText("#probeCount"), "203");
      await q.check("#vMatchSettings");
      assert.ok(!await q.isChecked("#vRepeatCheck"));
      assert.ok(!await q.isChecked("#vReviewOneMissing"));
      assert.ok(!await q.isVisible("#oneMissingGroup"));
      await q.check("#vRepeatCheck");
      assert.ok(!await q.isChecked("#vReviewOneMissing"));
      assert.ok(!await q.isChecked("#vMatchSettings"));
      await q.check("#vDirectCheck");
      assert.ok(!await q.isChecked("#vRepeatCheck"));
      assert.doesNotMatch(await q.innerText("#registryNote"), /Luna/);
      assert.match(await q.innerText("#costHint"), /1,024/);
      assert.equal(await q.innerText("#probeCount"), "203");
      await q.click("#langToggle");
      assert.match(await q.innerText("#directDetail"), /Costs may increase/);
      assert.ok(await q.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      let sent;
      await q.route("**/api/jobs/verify", (r) => {
        sent = r.request().postDataJSON();
        return r.fulfill({status:400,json:{detail:"mock validation"}});
      });
      await q.click("#verifySubmitBtn");
      await q.waitForSelector("#verifyError:not(.hidden)");
      assert.ok(sent.direct_check && !sent.match_settings && sent.mode === "registry");
      assert.equal(sent.official_api_key,"");
      await q.click('input[name="vMode"][value="live_ab"]');
      assert.equal(await q.isChecked("#vDirectCheck"),false);
      await q.close();
      console.log("Verified optional direct check and billing disclosure at",width);
    }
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
      const lead = await page.evaluate(() => {
        const alternative = "candidate<no-inject>";
        const report = {mode: "registry", verdict:"SUSPICIOUS_MODIFIED", reference_info:{
          sibling_check: {claim:"declared",other:alternative,available:true,reason:"other"},
          sibling_retest: {alternative,alternative_p:0.35,same_samples:true,stable_prompts:18}
        }};
        return [siblingPanel(report), siblingPanel(report,true)];
      });
      assert.match(lead[0],/0.3500/);
      const crossProvider = await page.evaluate(() => {
        const s = {original_verdict:"SUSPICIOUS_MODIFIED", same_samples:true, varying_prompts:8,
          matched_family:"google",choice_gap:0.14,other_gap:0.07,minimum_drop_gap:0.03,minimum_varying_gap:0.01};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"sampling_mismatch",
          reference_info:{library_version:3, sampling_mismatch:true,cross_provider:s,
            count_conflict:{matched_family:"google",common:12,matching_references:4},
            family_review:{original_verdict:"INCONCLUSIVE",matched_family:"google",stable_prompts:18}}};
        const en = crossProviderPanel(r);
        state.lang="zh";
        const zh = crossProviderPanel(r,true);
        state.lang="en";
        const failures = [0.059,NaN,"<unsafe>",Infinity].map(value => {
          s.choice_gap=value;
          return crossProviderPanel(r);
        });
        s.choice_gap=0.14;
        r.reference_info.count_conflict.matched_family="openai";
        return [en,zh,...failures,crossProviderPanel(r,true)];
      });
      assert.match(crossProvider[0], /8 prompts/);
      assert.match(crossProvider[1], /两组短答与分词一致/);
      assert.equal(crossProvider.slice(2).join(""),"");
      const checked = await page.evaluate(() => {
        const s = {reason:"claim_conflict", original_verdict:"INCONCLUSIVE", same_samples:true,
          choice_js_gap:0.08,other_js_gap:0.25,choice_tv_gap:0.1,other_tv_gap:0.16,
          minimum_js_lead:0.001,minimum_tv_lead:0.04,varying_prompts:8};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"sampling_mismatch",
          reference_info:{library_version:3,sampling_mismatch:true,claim_check:s,
            count_conflict:{library_version:3,common:12,matching_references:4}}};
        const en=claimCheckPanel(r);
        state.lang="zh";
        const zh=claimCheckPanel(r,true);
        state.lang="en";
        const fail=[0.059,NaN,"<unsafe>",Infinity].map(x=>{s.other_tv_gap=x;return claimCheckPanel(r,true)});
        r.verdict="INCONCLUSIVE";
        s.reason="tasks";
        const incomplete=claimCheckPanel(r,true);
        s.reason="__proto__";
        return [en,zh,incomplete,claimCheckPanel(r,true),...fail];
      });
      assert.match(checked[0],/total variation/);
      assert.match(checked[1],/两组短答均偏离声明厂商/);
      assert.match(checked[2],/Incomplete long tasks/);
      assert.equal(checked.slice(3).join(""),"");
      const within = await page.evaluate(() => {
        const check = {original_verdict:"SUSPICIOUS_MODIFIED",same_samples:true,triggered:true,
          overall_p:0.001,choice_p:0.01,other_p:0.01,worst_deletion_p:0.05,varying_p:0.01,varying_prompts:10};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"measured",reference_info:{
          library_version:3,prompt_shift:{triggered:false},sampling_mismatch:false,within_provider:check}};
        const en=withinProviderPanel(r);
        state.lang="zh";
        const zh=withinProviderPanel(r,true);
        state.lang="en";
        const fails=[Infinity,NaN,"<unsafe>",0,0.051].map(x=>{
          check.worst_deletion_p=x; return withinProviderPanel(r,true);
        });
        check.worst_deletion_p=0.02;
        r.reference_info.sampling_mismatch=true;
        return [en,zh,withinProviderPanel(r),...fails];
      });
      assert.match(within[0],/10 prompts/);
      assert.match(within[1],/同厂商复核/);
      assert.equal(within.slice(2).join(""),"");
      const excluded = await page.evaluate(() => {
        const report = {probe_stats: {
          short_rejections: {animal_en:{multiple_words:1, bad:2, script:true}, "<bad>":{empty:3}},
          repeat_usage: {short_rejections: {animal_en:{request_error:1}, num_1_100_en:{number:31}}}
        }};
        const saved = state.lang;
        state.lang = "zh";
        const zh = rejectionPanel(report);
        state.lang = "en";
        const en = rejectionPanel(report);
        state.lang = saved;
        return [zh, en, shortRejections(report).result, rejectionPanel({})];
      });
      assert.match(excluded[0], /收到多个词/);
      assert.match(excluded[0], /第二轮/);
      assert.match(excluded[1], /Multiple words/);
      assert.match(excluded[1], /Request failed/);
      assert.doesNotMatch(JSON.stringify(excluded), /bad|script|num_1_100_en/);
      assert.deepEqual(excluded[2], [
        {scope:"target",probe:"animal_en",code:"multiple_words",count:1},
        {scope:"repeat",probe:"animal_en",code:"request_error",count:1}
      ]);
      assert.equal(excluded[3], "");
      const repeated = await page.evaluate(() => {
        const v = {reason:"replicated", triggered:true, extra_calls:193, limit:193, original_verdict:"INCONCLUSIVE"};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"sampling_mismatch",
          reference_info:{repeat_check:v}};
        const en=repeatPanel(r);
        state.lang="zh";
        const zh=repeatPanel(r,true);
        const invalid=[0,192,194,"193",NaN].map(n=>{v.extra_calls=n;return repeatPanel(r);});
        r.verdict="INCONCLUSIVE";
        Object.assign(v,{extra_calls:2,reason:"meter",triggered:false});
        const fail=repeatPanel(r);
        v.reason="<bad>";
        invalid.push(repeatPanel(r));
        state.lang="en";
        return [en,zh,fail,...invalid];
      });
      assert.match(repeated[0],/193 additional/);
      assert.match(repeated[1],/两轮均偏离/);
      assert.match(repeated[2],/追加 2 次/);
      assert.equal(repeated.slice(3).join(""),"");
      const partial = await page.evaluate(() => {
        const item = {reason:"partial_retest",review_one_missing:true,original_verdict:"INCONCLUSIVE",
          triggered:false,extra_calls:193,limit:193,retained_prompts:17,paired_answers:170,
          omitted_probe:"animal_en",missing_round:1};
        const report = {mode:"registry",verdict:"INCONCLUSIVE",similarity_status:"sampling_mismatch",
          composite_similarity:null,confidence:0,reference_info:{library_version:3,repeat_check:item},
          probe_stats:{short_rejections:{animal_en:{multiple_words:1}},repeat_usage:{total_calls:193}}};
        const en = repeatPanel(report);
        state.lang="zh";
        const zh = repeatPanel(report,true);
        const vetoes=[{omitted_probe:"<bad>"},{paired_answers:179},{triggered:true},
          {extra_calls:183},{missing_round:2},{review_one_missing:1}].map(change=>
            repeatPanel({...report,reference_info:{library_version:3,repeat_check:{...item,...change}}}));
        item.missing_round=2;
        report.probe_stats.repeat_usage.short_rejections=report.probe_stats.short_rejections;
        delete report.probe_stats.short_rejections;
        const second=repeatPanel(report);
        state.lang="en";
        return [en,zh,second,...vetoes];
      });
      assert.match(partial[0], /170 answers/);
      assert.match(partial[1], /17 题仍有偏移，证据不足/);
      assert.match(partial[2], /第 2 轮/);
      assert.equal(partial.slice(3).join(""),"");
      const diagnostics = await page.evaluate(() => {
        const v = {reason:"margin",triggered:false,extra_calls:193,limit:193,original_verdict:"INCONCLUSIVE"};
        const r = {mode:"registry",verdict:"INCONCLUSIVE",reference_info:{repeat_check:v}};
        const phrases = [];
        for (const lang of ["zh","en"]) {
          state.lang = lang;
          for (const detail of [undefined,"round_distance","reference_gap","choices_omission","other_omission","<bad>"]) {
            Object.assign(v,{reason:"margin",extra_calls:193,detail});
            phrases.push(repeatPanel(r,true));
          }
          Object.assign(v,{reason:"quality",extra_calls:193,detail:"invalid_answer"});
          phrases.push(repeatPanel(r));
          Object.assign(v,{reason:"not_needed",extra_calls:0,detail:"first_incomplete"});
          phrases.push(repeatPanel(r,true));
        }
        return phrases;
      });
      assert.doesNotMatch(diagnostics.join(""), /<bad>/);
      assert.equal(diagnostics[0],diagnostics[5]);
      assert.equal(diagnostics[8],diagnostics[13]);
      assert.doesNotMatch(diagnostics[0]+diagnostics[1]+diagnostics[2], /删题|去掉两题/);
      assert.match(diagnostics[1], /距离超出/);
      assert.match(diagnostics[2], /相对签名参考/);
      assert.match(diagnostics[3], /数字与选择题/);
      assert.match(diagnostics[4], /其他短答/);
      assert.match(diagnostics[6], /短答无效/);
      assert.match(diagnostics[7], /不足 180/);
      assert.match(diagnostics[9], /Distance between rounds/);
      assert.match(diagnostics[10], /signed reference/);
      assert.match(diagnostics[11], /number or choice/);
      assert.match(diagnostics[12], /other short/);
      assert.match(diagnostics[14], /invalid short answer/);
      assert.match(diagnostics[15], /Fewer than 180/);
      const repeatLead = await page.evaluate(() => {
        const v = {reason:"margin",triggered:false,extra_calls:193,limit:193,original_verdict:"INCONCLUSIVE",
          detail:"other_omission",review:"aligned_retest"};
        const r = {mode:"registry",verdict:"INCONCLUSIVE",similarity_status:"sampling_mismatch",
          composite_similarity:null,reference_info:{repeat_check:v}};
        const en=repeatPanel(r);
        state.lang="zh";
        const zh=repeatPanel(r), compact=repeatPanel(r,true);
        const bad=[{detail:"reference_gap"},{review:true},{extra_calls:192},{triggered:true}].map(changes=>
          repeatPanel({...r,reference_info:{repeat_check:{...v,...changes}}}));
        bad.push(repeatPanel({...r,composite_similarity:0.5}));
        state.lang="en";
        return [en,zh,compact,...bad];
      });
      assert.match(repeatLead[0], /aligned settings/);
      assert.match(repeatLead[1], /证据仍不足/);
      assert.match(repeatLead[2], /建议对齐设置复测/);
      assert.doesNotMatch(repeatLead.slice(3).join(""), /建议对齐/);
      const paired = await page.evaluate(() => {
        const v = {reason:"margin",triggered:false,extra_calls:193,limit:193,original_verdict:"INCONCLUSIVE",
          detail:"other_omission",review:"aligned_retest",control_check:"supported"};
        const r = {mode:"registry",verdict:"INCONCLUSIVE",similarity_status:"sampling_mismatch",
          composite_similarity:null,confidence:0,reference_info:{repeat_check:v,library_version:3,
            settings_review:{reason:"priority",corroboration:"supported"}}};
        const en=repeatPanel(r);
        state.lang="zh";
        const zh=repeatPanel(r,true);
        v.control_check="unconfirmed";
        const no=repeatPanel(r);
        v.control_check="supported";
        r.reference_info.settings_review.corroboration="unavailable";
        const bad=repeatPanel(r);
        Object.assign(v,{reason:"quality",extra_calls:0,detail:"first_missing_id"});
        const early=repeatPanel(r,true);
        Object.assign(v,{extra_calls:4,detail:"missing_id"});
        const late=repeatPanel(r);
        state.lang="en";
        return [en,zh,no,bad,early,late];
      });
      assert.match(paired[0], /same independent local control/);
      assert.match(paired[1], /同一份独立本地对照/);
      assert.match(paired[2], /未能同时印证/);
      assert.doesNotMatch(paired[3], /独立本地对照/);
      assert.match(paired[4], /首轮缺少有效回执/);
      assert.match(paired[5], /第二轮缺少有效回执/);
      const settings = await page.evaluate(() => {
        const data = {changes_verdict:false,same_samples:true,reason:"priority",
          corroboration:"supported",protocol:"generateContent"};
        const r = {mode:"registry",verdict:"INCONCLUSIVE",similarity_status:"sampling_mismatch",
          reference_info:{sampling_mismatch:true,library_version:3,settings_review:data}};
        const en = settingsReviewPanel(r);
        state.lang="zh";
        const priority = settingsReviewPanel(r,true);
        data.reason="unconfirmed"; data.corroboration="unmetered";
        const missing = settingsReviewPanel(r);
        const invalid = ["__proto__", "<img>", ["disabled"],null].map(v=>{
          data.corroboration=v; return settingsReviewPanel(r,true);
        });
        data.reason="meter"; data.corroboration="not_checked"; data.protocol="responses";
        const align=settingsReviewPanel(r);
        data.protocol="<bad>"; invalid.push(settingsReviewPanel(r));
        data.protocol="responses";r.verdict="FAKE_SPOOFED";invalid.push(settingsReviewPanel(r));
        state.lang="en";
        return [en,priority,missing,align,...invalid];
      });
      assert.match(settings[0],/generateContent · low/);
      assert.match(settings[1],/优先复测/);
      assert.match(settings[2],/缺少分词增量/);
      assert.match(settings[2],/短答与计数均偏离，来源未确认/);
      assert.doesNotMatch(settings[3],/短答与计数均偏离/);
      assert.match(settings[3],/Responses · low/);
      assert.equal(settings.slice(4).join(""),"");
      const local = await page.evaluate(() => {
        const review = {status:"retest", reason:"outside_reference_group", same_samples:true,
          changes_verdict:false, uses_billing_counts:false, corroboration:"supported"};
        const r = {mode:"registry", reference_info:{library_version:3, direct_check:{long_limit:1024},
          sampling_mismatch:false, matched_settings:true, answer_review:review}};
        const en = localControlPanel(r);
        state.lang="zh";
        const zh = localControlPanel(r,true);
        const notes = ["disabled","unavailable","no_support"].map(v=>{
          review.corroboration=v; return localControlPanel(r);
        });
        const invalid = ["__proto__", "<img>", ["supported"], null].map(v=>{
          review.corroboration=v; return localControlPanel(r);
        });
        review.corroboration="supported";
        review.changes_verdict=true;
        invalid.push(localControlPanel(r,true));
        review.changes_verdict=false;
        r.reference_info.sampling_mismatch=true;
        invalid.push(localControlPanel(r));
        state.lang="en";
        return [en,zh,...notes,...invalid];
      });
      assert.match(local[0],/cannot identify/);
      assert.match(local[1],/本地参考支持复测/);
      assert.match(local[2],/未配置/);
      assert.match(local[3],/未通过校验/);
      assert.match(local[4],/未能印证/);
      assert.equal(local.slice(5).join(""), "");
      const hints = await page.evaluate(() => {
        const point = {reference:"other<no-inject>", claim_nearest:false, same_samples:true,
          overall_p:0.001, varying_p:0.002, nearest_p:0.35, claim_distance:0.17,
          nearest_distance:0.1, min_two_omission_gap:0.013};
        const r = {mode:"registry",verdict:"SUSPICIOUS_MODIFIED",similarity_status:"measured",
          reference_info:{model_id:"claimed",library_version:3,matched_settings:true,direct_check:{},
            sampling_mismatch:false,retest_contrast:point}};
        state.lang="en";
        const en = retestContrast(r);
        state.lang="zh";
        const zh = retestContrast(r,true);
        const invalid = [0,NaN,Infinity,"0.01",-1].map(v => {
          point.min_two_omission_gap=v;return retestContrast(r);
        });
        point.min_two_omission_gap=0.01;
        point.claim_nearest=true;
        invalid.push(retestContrast(r));
        Object.assign(point,{reference:"claimed",nearest_p:point.overall_p,nearest_distance:point.claim_distance});
        const same=retestContrast(r,true);
        r.verdict="FAKE_SPOOFED";
        invalid.push(retestContrast(r,true));
        state.lang="en";
        return [en,zh,same,...invalid];
      });
      assert.match(hints[0],/any two of 18/);
      assert.match(hints[1],/复测参考/);
      assert.doesNotMatch(hints.join(""),/<no-inject>/);
      assert.match(hints[2],/声明型号仍最接近/);
      assert.equal(hints.slice(3).join(""),"");
      const omissions = await page.evaluate(() => {
        const item = {checks:153,lead_changes:17,claim_comparison_changes:0,
          claim_nearest:false,same_samples:true};
        const r = {mode:"registry",verdict:"SUSPICIOUS_MODIFIED",similarity_status:"measured",
          reference_info:{library_version:3,matched_settings:true,direct_check:{},sampling_mismatch:false,
            retest_omissions:item}};
        const en = retestContrast(r);
        state.lang="zh";
        const zh= retestContrast(r,true);
        const invalid=[{lead_changes:0},{checks:152},{lead_changes:"<tag>"},{lead_changes:154},
          {claim_comparison_changes:18},{lead_changes:true},{claim_nearest:true},{same_samples:1}].map(changes =>
            retestContrast({...r,reference_info:{...r.reference_info,retest_omissions:{...item,...changes}}}));
        invalid.push(retestContrast({...r,verdict:"FAKE_SPOOFED"}));
        invalid.push(retestContrast({...r,reference_info:{...r.reference_info,retest_contrast:{}}}));
        state.lang="en";
        return [en,zh,...invalid];
      });
      assert.match(omissions[0], /ties and reversals/);
      assert.match(omissions[1], /最近参考不稳定 · 17\/153/);
      assert.equal(omissions.slice(2).join(""),"");
      const retest = await page.evaluate(() => {
        const s = {original_verdict:"SUSPICIOUS_MODIFIED",same_samples:true,tokenizer_items:11,hard_counts:4,
          overall_p:0.0001,choice_p:0.001,other_p:0.001,varying_p:0.001,worst_deletion_p:0.05,two_deletion_p:0.01,varying_prompts:9};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"measured",reference_info:{
          library_version:3,prompt_shift:{triggered:false,six_bound:0.001},sampling_mismatch:false,broad_shift:s}};
        const en=retestPanel(r);
        state.lang="zh";
        const zh=retestPanel(r);
        const invalid=[0.01001,NaN,Infinity,"<no-inject>"].map(v=>{s.two_deletion_p=v;return retestPanel(r)});
        delete r.reference_info.broad_shift;
        r.verdict="SUSPICIOUS_MODIFIED";
        const detail={same_samples:true,reasons:["tasks","routing"]};
        r.reference_info.retest_detail=detail;
        const notice=retestPanel(r,true);
        detail.reasons=["peer_direction","counts"];
        const direction=retestPanel(r,true);
        state.lang="en";
        detail.reasons=["__proto__","<unsafe>"];
        return [en,zh,notice,direction,retestPanel(r,true),...invalid];
      });
      assert.match(retest[0],/11\/12 tokenizer deltas/);
      assert.match(retest[1],/72 次复算/);
      assert.match(retest[2],/长题证据不足.*请分时复测/);
      assert.match(retest[3],/参考方向不稳定.*核对分词计数/);
      assert.equal(retest.slice(4).join(""),"");
      const rejected = await page.evaluate(() => {
        const s = {original_verdict:"SUSPICIOUS_MODIFIED", same_samples:true, rivals:2, varying_prompts:12,
          toward_p:0.0001, choice_p:0.01, other_p:0.01, varying_p:0.01, reverse_p:0.2, alternative_p:0.36};
        const r = {mode:"registry",verdict:"FAKE_SPOOFED",similarity_status:"measured",reference_info:{directional_shift:s}};
        const initial = directionalPanel(r);
        s.varying_p = "<unsafe>";
        return [initial, directionalPanel(r), directionalPanel(r,true)];
      });
      assert.match(rejected[0],/12 prompts/);
      assert.equal(rejected[1] + rejected[2], "");
      for(const html of lead){
        assert.match(html,/Retest against/);
        assert.ok(!html.includes("<no-inject>"));
      }
    }
    console.log("Passed desktop and mobile sibling comparison and batch export checks");
    const remote = await visit(browser, 390, true);
    await remote.waitForSelector("body.server-mode");
    assert.match(await remote.innerText(".page-head p"), /relay.example/);
    assert.equal(await remote.locator(".base-presets:visible").count(), 0);
    assert.equal(await remote.locator(".base-presets option:not(:disabled)").count(), 0);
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

async function checkTargetFields(browser, width) {
  const p = await visit(browser, width, false, true);
  const picker = (id) => p.locator('select[data-for="' + id + '"]');
  const choose = (id, value) => picker(id).selectOption(value);
  const bases = ["https://api.llmhub.com.cn", "https://api.omninodetech.com"];
  await p.waitForSelector('#singleTarget .model-presets');
  assert.equal(await p.inputValue("#vBaseUrl"), "");
  await p.fill("#vApiKey", "pre-address-key");
  await choose("vBaseUrl", bases[0]);
  assert.equal(await p.inputValue("#vApiKey"), "pre-address-key");
  await p.fill("#vApiKey", "fake-key");
  assert.deepEqual(await picker("vBaseUrl").locator("option").evaluateAll(
    list => list.map(o => o.value).filter(Boolean)), bases);
  const entries = JSON.parse(fs.readFileSync("examples/p0-models.json")).models;
  assert.deepEqual(await picker("vModel").locator("optgroup").evaluateAll(
    list => list.map(g => [g.label, [...g.children].map(o => o.value)])),
    [["OpenAI", "openai"], ["Anthropic", "anthropic"], ["Google", "gemini"]].map(
      ([title, vendor]) => [title, entries.filter(e => e.provider === vendor).map(e => e.model)]));
  await choose("vBaseUrl", bases[0]);
  await p.fill("#vBaseUrl", bases[0] + "/v1");
  assert.equal(await p.inputValue("#vApiKey"), "fake-key");
  await p.fill("#vOffKey", "fake-official");
  await p.click("#officialCredentials .reveal");
  await choose("vModel", "gemini-4-neon");
  assert.equal(await p.inputValue("#vOffKey"), "");
  assert.equal(await p.getAttribute("#vOffKey", "type"), "password");
  for (const {provider, model} of entries) {
    await choose("vModel", model);
    const suffix = provider === "openai" ? "/v1/responses" : provider === "anthropic"
      ? "/v1/messages" : "/v1beta/models/" + model + ":generateContent";
    assert.equal(await p.inputValue("#vOffPreset"), provider);
    assert.equal(await p.innerText("#singleTarget .route-line code"), bases[0] + suffix);
  }
  await p.fill("#vModel", "custom-alias");
  await p.selectOption("#vProvider", "chat_completions");
  await choose("vOffModel", "gpt-6-luna");
  await p.click("#langToggle");
  assert.equal(await p.inputValue("#vProvider"), "chat_completions");
  assert.equal(await p.inputValue("#vModel"), "custom-alias");
  assert.equal(await p.inputValue("#vApiKey"), "fake-key");
  await choose("vBaseUrl", bases[1]);
  assert.equal(await p.inputValue("#vApiKey"), "");
  await p.fill("#vApiKey", "fake-key");
  await p.fill("#vBaseUrl", "");
  assert.equal(await p.inputValue("#vApiKey"), "");
  await p.fill("#vBaseUrl", "other.example/tenant/v1beta");
  await p.press("#vBaseUrl", "Tab");
  assert.equal(await p.inputValue("#vBaseUrl"), "https://other.example/tenant/v1beta");
  assert.doesNotMatch(await p.innerText("#singleTarget .route-line"), /tenant/);
  await p.fill("#vBaseUrl", "https://bad.example/?key=never-echo");
  assert.equal(await p.evaluate(() => document.querySelector("#vBaseUrl").checkValidity()), false);
  assert.doesNotMatch(await p.innerText("#verifyForm"), /never-echo/);
  await p.click("#resetTargets");
  await p.click('input[name="layout"][value="models"]');
  await p.click("#addTarget");
  await p.fill("#vBaseUrl", "https://custom.example/v1beta");
  const models = ["gpt-6.3-astra", "claude-opus-5-6", "gemini-4-carbon"];
  const row = (kind, index) => p.locator("#" + kind + "Rows .target-row").nth(index);
  for (const [i, name] of models.entries()) {
    await row("model", i).locator(".model-presets").first().selectOption(name);
    assert.equal(await row("model", i).locator('[data-input="protocol"]').inputValue(),
      ["responses", "anthropic", "gemini"][i]);
  }
  assert.equal(await p.locator('#providerKeys input:visible').count(), 3);
  assert.deepEqual(await p.locator("#modelRows .route-line code").allTextContents(),
    ["/v1/responses", "/v1/messages", "/v1beta/models/gemini-4-carbon:generateContent"]
      .map(suffix => "https://custom.example" + suffix));
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await p.click('input[name="layout"][value="endpoints"]');
  await choose("sharedModelId", "gemini-4-carbon");
  await p.click("#addTarget");
  const endpoint = i => row("endpoint", i);
  for (const [i, url] of bases.entries()) {
    await endpoint(i).locator(".base-presets").selectOption(url);
    await endpoint(i).locator('[data-input="key"]').fill("test-" + i);
  }
  await endpoint(2).locator('[data-input="url"]').fill("https://third.example/v1");
  assert.equal(await endpoint(2).locator('[data-input="protocol"]').inputValue(), "gemini");
  assert.match(await endpoint(2).innerText(".route-line"), /third.example\/v1beta\/models/);
  await endpoint(0).locator(".base-presets").selectOption(bases[1]);
  assert.equal(await endpoint(0).locator('[data-input="key"]').inputValue(), "");
  assert.equal(await endpoint(1).locator('[data-input="key"]').inputValue(), "test-1");
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await p.click('[data-tab="registry"]');
  await choose("iBaseUrl", bases[0]);
  await choose("iModel", "claude-opus-5-6");
  await p.fill("#iApiKey", "fake");
  await choose("iBaseUrl", bases[1]);
  assert.equal(await p.inputValue("#iApiKey"), "");
  assert.equal(await p.innerText("#identifyPath code"), bases[1] + "/v1/messages");
  await p.click('[data-tab="enroll"]');
  await p.selectOption("#ePreset", "gemini");
  assert.equal(await picker("eModel").locator("optgroup option").count(), 4);
  await p.close();
  console.log("Verified twelve models, native routes, aliases, presets and key isolation at", width);
}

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
  assert.deepEqual(out[0].short_rejections, [
    {scope:"relay",probe:"animal_en",code:"multiple_words",count:1},
    {scope:"official",probe:"city_world_en",code:"empty",count:1}
  ]);
  assert.equal(out[1].short_rejections.length, 0);
  assert.doesNotMatch(raw, /private-input/);
  assert.match(await p.innerText("#reportContainer"), /收到多个词/);
  assert.match(await p.innerText("#reportContainer"), /空回复/);
  assert.equal(out[1].status, "failed");
  assert.ok(!/secret-|temp-shared-key/.test(raw));
  await p.getByText("多址同模型", { exact: true }).click();
  await p.click('input[name="vMode"][value="registry"]');
  await p.waitForSelector("#vMatchSettings");
  assert.equal(await p.isChecked("#vMatchSettings"), false);
  assert.equal(await p.isChecked("#vDirectCheck"), false);
  await p.check("#vDirectCheck");
  assert.match(await p.innerText("#costHint"), /1,024/);
  assert.match(await p.innerText("#directDetail"), /截断/);
  await p.check("#vMatchSettings");
  assert.equal(await p.isChecked("#vDirectCheck"), false);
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

  await p.check("#vDirectCheck");
  assert.equal(await p.isChecked("#vMatchSettings"), false);
  await p.locator("[data-i18n=depth_quick]").click();
  assert.equal(await p.isVisible("#vDirectCheck"), false);
  assert.equal(await p.isChecked("#vDirectCheck"), false);
  await eq("#probeCount", "142");
  assert.equal(await p.isVisible("#vMatchSettings"), false);
  assert.equal(await p.isChecked("#vMatchSettings"), false);
  await p.locator("[data-i18n=depth_standard]").click();
  await p.check("#vRepeatCheck");
  await p.check("#vReviewOneMissing");
  assert.match(await p.innerText("#costHint"), /386/);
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
  assert.ok(posts[1].items.every((x) => x.match_settings === false && x.direct_check === false));
  assert.ok(posts[1].items.every((x) => x.repeat_check && x.review_one_missing));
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
  assert.equal(batch[0].task_routing.status,"review");
  assert.match(await p.innerText("#comparison tbody"),/长题建议复测/);
  assert.equal(batch[0].library_version, 1);
  assert.ok(!JSON.stringify(batch).includes("temp-unique"));
  await p.click("[data-open=demoDialog]");
  await p.click("#demoCompare");
  await p.waitForFunction(() => document.querySelector("#batchCount").textContent.includes("4 / 4"));

  const exported = p.waitForEvent("download");
  await p.click("#exportSummary");
  const rows = JSON.parse(fs.readFileSync(await (await exported).path(), "utf8"));
  const row = (i) => rows.find((v) => v.report_id === "demo_" + names[i]);
  assert.equal(rows.length, 4);
  assert.ok(!("sibling_retest" in row(0)));
  assert.equal(row(1).sibling_retest.alternative, "alternative");
  assert.equal(row(1).sibling_retest.same_samples, true);
  assert.equal(row(1).directional_shift.varying_prompts, 10);
  assert.match(await p.innerText("#comparison tbody"), /两组短答偏向同一份参考/);
  await p.click(`[data-detail='${row(1).index - 1}']`);
  await p.waitForSelector("#reportContainer .directional-shift");
  assert.match(await p.innerText("#reportContainer .directional-shift"), /有变化的 10 道题/);
  assert.equal(row(2).count_conflict.claim_exact, 0);
  assert.equal(row(2).similarity_status, "sampling_mismatch");
  assert.equal(row(2).similarity, null);
  assert.equal(row(2).claim_check.reason,"insufficient_support");
  assert.equal(row(2).family_review.original_verdict, "INCONCLUSIVE");
  assert.equal(row(0).metering_review.original_verdict, "FAKE_SPOOFED");
  assert.match(await p.innerText("#comparison tbody"), /跨厂商差异，优先复测/);
  assert.match(await p.innerText("#comparison tbody"), /短答与分词计数有分歧/);
  await p.click("#langToggle");
  assert.match(await p.innerText("#comparison tbody"), /Both groups favor one alternative/);
  assert.match(await p.innerText("#comparison tbody"), /Retest cross-provider differences/);
  assert.match(await p.innerText("#comparison tbody"), /Answers and token counts disagree/);
  await p.click("#langToggle");
  assert.equal(row(3).routing_precision.alert_repeated, false);
  assert.equal(row(3).prompt_shift.six_bound, 0.009);
  assert.equal(row(3).prompt_shift.varying_bound, 0.021);
  assert.match(await p.innerText("#comparison tbody"), /两组短答均明显偏移/);
  await p.click(`[data-detail='${row(3).index - 1}']`);
  await p.waitForSelector("#reportContainer .prompt-shift");
  assert.match(await p.innerText("#reportContainer .prompt-shift"), /180 对短答/);
  await p.click("#langToggle");
  assert.match(await p.innerText("#comparison tbody"), /Both prompt groups shifted/);
  await p.click("#langToggle");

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

async function checkSignedPair(p) {
  await p.click('[data-tab="registry"]');
  await p.waitForSelector("#libraryPanel:not([hidden])");
  await p.waitForSelector("#profilesTableWrap tbody");
  await p.evaluate(() => {
    state.profiles = ["gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-neon", "gemini-helium"].map((name, i) => ({
      family: "google", model_id: name, distributed: true, pair_reference: i < 2,
      health: {tasks: {limited: false}},
    }));
  });
  await p.fill("#iBaseUrl","https://relay.example/v1");
  await p.fill("#iModel","unlabeled");
  await p.fill("#iApiKey","dummy-credential");
  assert.equal(await p.isChecked("#iPair"), false);
  await p.selectOption("#iProvider","gemini");
  await p.check("#iRecheck");
  await p.check("#iPair");
  assert.equal(await p.isChecked("#iRecheck"), false);
  assert.ok(await p.isDisabled("#iRecheck"));
  assert.match(await p.innerText("#iPairHint"),/gemini-4-carbon.*gemini-4-hydrogen.*V2.*203.*256/);
  assert.doesNotMatch(await p.innerText("#iPairHint"),/helium|neon/);
  await p.selectOption("#iDepth","quick");
  assert.ok(await p.isHidden("#iPair"));
  await p.selectOption("#iDepth","standard");
  assert.ok(!(await p.isChecked("#iPair")));
  await p.check("#iPair");
  await p.selectOption("#iProvider","chat_completions");
  assert.ok(await p.isHidden("#iPair"));
  await p.selectOption("#iProvider","gemini");
  await p.check("#iPair");
  await p.click("#identifySubmitBtn");
  await p.waitForSelector("#identifyReportContainer .verdict-title");
  assert.match(await p.innerText("#identifyReportContainer .verdict-title"),/限定两款.*gemini-4-carbon/);
  assert.equal(await p.locator("#identifyReportContainer no-inject").count(),0);
  const details = p.locator("#identifyReportContainer .task-routing");
  assert.match(await details.innerText(),/弱线索/);
  assert.match(await details.innerText(),/仅一道题/);
  assert.match(await details.innerText(),/重复采样基准/);
  const english = await p.evaluate(() => {
    const old = state.lang;
    state.lang = "en";
    const html = taskRoutingPanel({reference_info:{task_routing:{status:"limited",
      reference:"<no-inject>", summary_en:"Missing evidence."}}});
    state.lang = old;
    return html;
  });
  assert.match(english,/Origin unconfirmed/);
  assert.doesNotMatch(english,/<no-inject>/);
  assert.doesNotMatch(await p.innerText("#identifyReportContainer"),/本次未给出具体型号|dummy-credential/);
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  // The old table stays mounted while the translated profile list reloads.
  const refreshed = p.waitForResponse(r => new URL(r.url()).pathname === "/api/profiles" && r.ok());
  await p.click("#langToggle");
  await refreshed;
  await p.waitForFunction(() => state.profiles.length === 1 && state.profiles[0].profile_id === "dist_test_opus");
  assert.match(await p.innerText("#iPairHint"),/Two eligible/);
  assert.equal(await p.inputValue("#iApiKey"),"dummy-credential");
  console.log("Passed signed pair form, simulated job, labels, escaping and responsive layout at",p.viewportSize().width);
}


async function checkReasoning(p) {
  await p.click('[data-tab="registry"]');
  await p.waitForSelector("#profilesTableWrap tbody");
  await p.fill("#iBaseUrl","https://relay.example/v1");
  await p.fill("#iModel","unlabeled");
  await p.fill("#iApiKey","dummy-credential");
  await p.selectOption("#iProvider","responses");
  assert.ok(await p.isHidden("#iReasoning"));
  await p.check("#iPair");
  assert.ok(await p.isDisabled("#iReasoning"));
  assert.match(await p.innerText("#iReasoningHint"), /私有/);
  await p.evaluate(() => {
    state.profiles = ["gpt-6-luna","gpt-6.3-astra"].map(model_id=>({
      family:"openai", model_id, distributed:true, health:{tasks:{limited:false}},
    }));
    state.reasoningAvailable=true;
    syncPairHint();
  });
  assert.ok(!(await p.isChecked("#iReasoning")));
  await p.check("#iReasoning");
  assert.match(await p.innerText("#iReasoningHint"),/12.*2,048.*20,000/);
  await p.selectOption("#iProvider","gemini");
  assert.ok(await p.isHidden("#iReasoning"));
  assert.ok(!(await p.isChecked("#iReasoning")));
  await p.selectOption("#iProvider","responses");
  await p.check("#iReasoning");
  await p.uncheck("#iPair");
  assert.ok(!(await p.isChecked("#iReasoning")));
  await p.check("#iPair");
  await p.check("#iReasoning");
  await p.click("#identifySubmitBtn");
  const box=p.locator("#identifyReportContainer .reasoning-evidence");
  await box.waitFor();
  assert.match(await box.innerText(),/无法判断/);
  assert.match(await box.innerText(),/2 \/ 3/);
  assert.equal(await box.locator("li").count(),2);
  assert.equal(await box.locator("no-inject").count(),0);
  assert.equal(await p.locator("#identifyReportContainer .verdict-title").count(),1);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.equal(await box.locator(".reasoning-review").count(),0);
  const fixture = {
    ...read("unlabeled"), mode: "identify", verdict: "INCONCLUSIVE",
    identification: {level:"family",family:"openai",model_id:null},
    reference_info: {
      signed_pair: {candidate:"gpt-6-luna",references:["gpt-6-luna","gpt-6.3-astra"]},
      library_version: 2,
      pair_coverage: {summary_zh:"最相似的 9 道题 <no-inject>",summary_en:"Most similar prompts <no-inject>"},
      pair_consistency: {status:"review",summary_zh:"分词一致，需复测 <no-inject>",summary_en:"One contrary vote <no-inject>"},
      reasoning_check: {
        status:"consistent", matching:11, opposite:1,
        review:{reason:"single_opposite",task:"grid",question:2},
        summary_zh:"网格路径第 2 题的用量偏向另一款。正常波动也可能造成这种差异。",
        summary_en:"Grid paths question 2 favored the other model. Normal variation can cause this.",
        by_task:{grid:{matching:2,opposite:1},ledger:{matching:3},queue:{matching:3},schedule:{matching:3}}
      }
    }
  };
  await p.evaluate(r => {
    renderReport(r, "identifyReportContainer", null);
    state.history=[{...r,reasoning_check:true,reasoning_review:true,created_at:"2026-12-26T05:00:00Z"}];
    renderHistoryTable();
  },fixture);
  const bounds=p.locator("#identifyReportContainer .pair-coverage");
  await bounds.locator("summary").click();
  assert.match(await bounds.innerText(),/短答分流盲区.*最相似的 9 道题/s);
  assert.equal(await bounds.locator("no-inject").count(),0);
  assert.equal(await box.locator(".reasoning-review").count(),1);
  assert.match(await box.locator(".pair-consistency").innerText(),/联合复核.*分词一致/s);
  assert.equal(await box.locator("no-inject").count(),0);
  assert.match(await box.locator("li:has(.reasoning-review)").innerText(),/网格路径.*建议复测第 2 题/s);
  assert.match(await p.textContent("#historyTableWrap"),/单题建议复测/);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click("#langToggle");
  assert.match(await box.innerText(),/Normal variation/);
  assert.match(await bounds.textContent(),/Short-answer routing limits.*Most similar prompts/s);
  assert.equal(await p.evaluate(()=>pairCoverage({mode:"identify",reference_info:{signed_pair:{},library_version:1,pair_coverage:{summary_en:"x"}}})),"");
  assert.match(await p.evaluate(()=>historyModeLabel({mode:"identify",task_usage_review:true})),/Retest tasks and usage/);
  assert.match(await box.locator(".pair-consistency").innerText(),/Combined check.*One contrary vote/s);
  assert.match(await box.locator("li:has(.reasoning-review)").innerText(),/Grid.*Retest question 2/s);
  assert.match(await p.textContent("#historyTableWrap"),/Retest one question/);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.evaluate((r) => {
    delete r.reference_info.pair_coverage;
    delete r.reference_info.pair_consistency;
    r.reference_info.reasoning_check={
      status:"limited", reason:"request", requests:7, metered:6,
      failure:{category:"read_timeout",attempt:7,task:"grid",question:2,http_status:null},
      summary_zh:"网格路径第 2 题失败（读取响应超时），未重试。有 1 次请求用量未知，可能计费。",
      summary_en:"Grid paths question 2 failed (Read timed out). No retry. Charges may apply."
    };
    renderReport(r,"identifyReportContainer",null);
  },fixture);
  assert.match(await box.innerText(),/Read timed out.*Charges may apply/);
  assert.equal(await bounds.count(),0);
  assert.equal(await box.locator(".pair-consistency").count(),0);
  assert.equal(await box.locator(".reasoning-review").count(),0);
  await p.click("#langToggle");
  assert.match(await box.innerText(),/网格路径第 2 题.*读取响应超时.*可能计费/);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click("#langToggle");
  const invalid = await p.evaluate((r) => {
    const info=r.reference_info.reasoning_check;
    const render=(review)=>reasoningPanel({reference_info:{reasoning_check:{...info,review}}});
    return [render(null),render({...info.review,task:"<bad-task>"}),
      render({...info.review,question:"<bad-task>"}),render({...info.review,question:4}),
      render({...info.review,task:"schedule"})].join("");
  },fixture);
  assert.doesNotMatch(invalid,/reasoning-review|<bad-task>/);
  await p.evaluate((r) => {
    delete r.reference_info.reasoning_check;
    r.reference_info.pair_review = { reason:"mixed_tasks" };
    r.summary_zh = "可区分的长题中，1 道支持短答候选，1 道偏向另一款。<no-inject>";
    r.summary_en = "Longer tasks disagree. <no-inject>";
    renderReport(r, "identifyReportContainer", null);
    state.history = [{...r, pair_review:true, created_at:"2026-12-26T05:00:00Z"}];
    renderHistoryTable();
  },fixture);
  const main = p.locator("#identifyReportContainer .verdict-banner");
  assert.match(await main.innerText(),/Longer tasks disagree/);
  assert.match(await p.textContent("#historyTableWrap"),/Evidence differs/);
  await p.click("#langToggle");
  assert.match(await main.innerText(),/可区分的长题/);
  assert.match(await p.textContent("#historyTableWrap"),/证据有分歧/);
  assert.equal(await main.locator("no-inject").count(),0);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.click("#langToggle");
  assert.match(await p.innerText("#iReasoningHint"),/private ranges|12 additional requests/);
  console.log("Passed opt-in reasoning controls, safe results and layout at",p.viewportSize().width);
}


async function checkNativeUsage(p) {
  await p.click('[data-tab="registry"]');
  await p.waitForSelector("#profilesTableWrap tbody");
  await p.fill("#iBaseUrl","https://relay.example");
  await p.fill("#iModel","opaque");
  await p.fill("#iApiKey","dummy-credential");
  await p.selectOption("#iProvider","anthropic");
  await p.check("#iPair");
  await p.evaluate(() => {
    state.nativeUsage={anthropic:false,gemini:false};
    syncPairHint();
  });
  assert.ok(await p.isDisabled("#iReasoning"));
  assert.match(await p.innerText("#iReasoningHint"),/私有/);
  await p.evaluate(() => {
    state.profiles = ["claude-haiku-5-5","claude-opus-5-6","gemini-4-hydrogen","gemini-4-carbon"].map(model_id=>({
      family:model_id.startsWith("gemini")?"google":"anthropic",
      model_id,distributed:true,health:{tasks:{limited:false}}
    }));
    state.nativeUsage={anthropic:true,gemini:true};
    syncPairHint();
  });
  const box=p.locator("#identifyReportContainer .reasoning-evidence");
  for (const provider of ["anthropic","gemini"]) {
    await p.selectOption("#iProvider",provider);
    assert.ok(!(await p.isChecked("#iReasoning")));
    assert.match(await p.innerText("#iReasoningHint"),/4 次.*2,048.*10,000/);
    await p.check("#iReasoning");
    await p.click("#identifySubmitBtn");
    await box.waitFor();
    assert.match(await box.innerText(),/输出用量复核/);
    if(provider==="gemini"){
      assert.match(await box.innerText(),/证据不足/);
      assert.doesNotMatch(await box.innerText(),/4 \/ 4/);
    }else{
      assert.match(await box.innerText(),/优先队列.*4 \/ 4/s);
    }
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  await p.click("#langToggle");
  assert.match(await box.innerText(),/Total output usage.*Inconclusive/s);
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  console.log("Passed both native usage protocols and abstention at",p.viewportSize().width);
}

async function checkDirectSetup(browser, width) {
  const p = await visit(browser, width, false, true);
  const outbound = [];
  p.on("request", r => { if (r.method() === "POST") outbound.push(r.url()); });
  const click = () => p.click("#applyDirectSetup");
  const option = "#vDirectCheck";
  const active = () => p.isVisible("#applyDirectSetup");
  const row = (container, i, key) => p.locator("#" + container + "Rows .target-row").nth(i).locator('[data-input="' + key + '"]');
  await p.waitForSelector('#enrolledModels option', {state: "attached"});
  await p.click('input[name="vMode"][value="registry"]');
  await p.fill("#vBaseUrl", "https://relay.example");
  await p.fill("#vApiKey", "sample-never-echo");
  await p.fill("#vModel", "private-alias");
  assert.ok(!await active());
  await p.fill("#vOffModel", "GPT-6-LUNA");
  await p.selectOption("#vProvider", "chat_completions");
  assert.ok(await active());
  assert.match(await p.innerText("#directSetupText"), /low.*Responses/);
  assert.doesNotMatch(await p.innerText("#directSetup"), /sample-never-echo|private-alias/);
  await p.fill("#vBaseUrl", "https://relay.example/v1/chat/completions/");
  assert.ok(!await active());
  assert.match(await p.innerText("#directSetupText"), /原生接口/);
  await p.fill("#vBaseUrl", "https://relay.example");
  await click();
  assert.ok(await p.isChecked(option));
  assert.equal(await p.inputValue("#vProvider"), "responses");
  assert.equal(await p.inputValue("#vBaseUrl"),"https://relay.example");
  assert.equal(await p.inputValue("#vModel"), "private-alias");
  assert.equal(await p.inputValue("#vApiKey"), "sample-never-echo");
  assert.ok(!await active());
  await p.uncheck(option);
  await p.check("#vRepeatCheck");
  assert.ok(!await active());
  await p.uncheck("#vRepeatCheck");
  await p.check("#vMatchSettings");
  assert.ok(!await active());
  await p.uncheck("#vMatchSettings");
  await p.fill("#vOffModel", "");
  await p.click('input[name="layout"][value="models"]');
  await p.click("#addTarget");
  const entries=["gpt-6.1-terra","claude-haiku-5-5","gemini-4-carbon"];
  for (const [i, id] of entries.entries()) {
    await row("model",i,"model").fill("alias-"+i);
    await row("model",i,"ref").fill(id);
    await row("model",i,"protocol").selectOption("chat_completions");
  }
  assert.match(await p.innerText("#directSetupText"), /low.*1,024.*3 项协议/);
  await p.click("#langToggle");
  assert.match(await p.innerText("#directSetupText"), /low.*1,024.*3 protocol.*Usage may increase/);
  assert.ok(await p.evaluate(() => document.documentElement.scrollWidth<=innerWidth));
  await row("model",2,"ref").fill("unknown-private-name");
  assert.ok(!await active());
  await row("model",2,"ref").fill(entries[2]);
  await click();
  assert.ok(await p.isChecked(option));
  for (const [i,protocol] of ["responses","anthropic","gemini"].entries()) {
    assert.equal(await row("model",i,"protocol").inputValue(),protocol);
    assert.equal(await row("model",i,"model").inputValue(),"alias-"+i);
  }
  assert.equal(await p.innerText("#probeCount"),"609");
  await p.uncheck(option);
  await p.click('input[name="layout"][value="endpoints"]');
  await p.fill("#sharedModelId","gemini-helium");
  for (let i=0;i<2;i++) {
    await row("endpoint",i,"protocol").selectOption("responses");
    await row("endpoint",i,"url").fill("https://api"+i+".example");
    await row("endpoint",i,"key").fill("fake-"+i);
  }
  await row("endpoint",1,"url").fill("https://api1.example/v1/messages");
  assert.ok(!await active());
  assert.match(await p.innerText("#directSetupText"), /row.*2/);
  await row("endpoint",1,"url").fill("https://api1.example");
  await click();
  for (let i=0;i<2;i++) {
    assert.equal(await row("endpoint",i,"key").inputValue(),"fake-"+i);
    assert.equal(await row("endpoint",i,"protocol").inputValue(),"gemini");
  }
  await p.uncheck(option);
  await p.evaluate(()=>{state.profiles.pop();workbench.refresh();});
  assert.ok(!await active());
  assert.deepEqual(outbound,[]);
  await p.close();
  console.log("Verified opt-in V3 setup in all layouts with zero submissions at",width);
}
