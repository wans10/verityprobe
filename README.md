# VerityProbe

Compare an LLM relay with a direct provider endpoint, then look for candidate families and versions in an enrolled reference library.

**[Live demo · 在线预览](https://wans10.github.io/verityprobe/)** · Try batch verification with simulated data. No API key required.

[中文说明](README_ZH.md) · [Reproducible benchmark](benchmarks/README.md) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/wans10/verityprobe/issues)

We thank [LLM Hub](https://www.llmhub.com.cn/) for providing access to language models.

## What an audit can tell you

A relay can rewrite self-descriptions, model IDs and usage fields. VerityProbe repeatedly submits the same prompts to two endpoints and measures differences in their replies. **A black-box comparison cannot prove which weights served a request.** A relay can recognize public probes or route other traffic differently.

| Stage | Capability | Limits |
|---|---|---|
| Verification | Live A/B against a direct provider or comparison with an exact enrolled ID | Reports consistency, differences, suspected substitution or insufficient evidence. A missing catalog entry, ID prefix or alias alone cannot establish substitution. |
| Family | Compares enrolled Qwen, Kimi, GLM, Doubao, DeepSeek, OpenAI, Anthropic and other references | Requires at least two comparable families. Sparse samples, unstable counts or close alternatives can yield unknown. |
| Model ID | Compares distinct enrolled versions within the leading family | Returns a candidate only with enough observations and separation. A missing version, rolling alias or deployment name can still lead to a wrong ID. |

## Check a relay with its key alone

Select **Local registry** or **Server registry** in the verification workspace. Enter the target URL, protocol and model ID. If the target has an alias, enter a reference ID below. A standard check plans 203 probes plus preflight, negotiation and retries. Target calls may incur charges. Live A/B also requires direct provider credentials.

| Direct source in release 2 | Reference IDs |
|---|---|
| OpenAI | `gpt-6-luna`, `gpt-6.3-astra` |
| Anthropic | `claude-haiku-5-5`, `claude-opus-5-6` |
| Google | `gemini-4-hydrogen`, `gemini-4-carbon` |

The client bundles a [signed snapshot](https://github.com/wans10/verityprobe/tree/fingerprints). Maintainers sampled 18 prompts ten times per model. The signature authenticates the maintainer's data. Providers do not certify these results. The snapshot excludes reply text, keys, proxy samples and private archives. Common answers may be guessed from the per-prompt codes. Personal profiles remain separate. For the same family and ID, references with known task shortfalls take lower priority. Prompt coverage, usable counts and recency break ties. Reports identify the release when used for verification.

**VerityProbe 0.2.0 includes signed library release 2.** The new Opus 5.6 reference has 6 complete behavior replies out of 6. The previous release had 2 and remains available for drift screening after rollback. With native Claude Messages, each Opus 5.6 behavior task now allows up to 1,024 output tokens, up from 220. Actual usage may increase.

Standard and deep enrollment requires an inventory of outcomes and at least 3 complete behavior replies and 2 complete hard replies. Incorrect answers still provide evidence. Truncation, service notices, failed requests and empty replies are excluded. The client skips aggregate writing style when the two sides completed different tasks. A perfect score on the remaining layers cannot prove identity.

**Updates** run in the background with `verityprobe web` and Compose. On first launch and after 24 hours the service checks the fixed HTTPS source at `raw.githubusercontent.com`. GitHub receives ordinary network metadata. No keys, model endpoints, reports or personal profiles are submitted. The last usable copy survives failed downloads, invalid signatures and older updates. The registry tab supports manual update, pause, resume and rollback. Rollback pauses automatic checks. Resume or a successful manual update clears the pin. Set `VERITYPROBE_OFFLINE=1` to block library downloads. Explicit model tests still call the target. CLI verification uses the local snapshot.

```bash
uv run verityprobe library status
uv run verityprobe verify --base-url https://relay.example/v1 --model gpt-6-luna --api-mode responses --depth standard
```

Replace the URL and supply the target key via `VERITYPROBE_RELAY_KEY`. Other library commands are `update`, `disable`, `enable`, `rollback` and `unpin`. Only `update` downloads data. Use `unpin` to restore the newest local version while keeping automatic updates paused. The updater leaves code, personal profiles and history untouched.

A first-place ranking measures relative similarity. When a rival family's decoding settings prevent comparison, a compatible leader can receive an auxiliary family hint only after tokenizer, leave-one-prompt-out and settings-masked checks. Formal attribution remains unknown. Channel differences, system prompts and caching can also shift responses.

### Match signed request settings

For a standard registry check, select **Use signed request settings** or add `--match-settings` to the verification command. This is off by default. Supply the exact reference ID for aliases. Use Responses or auto mode for OpenAI, Messages for Claude, and native Gemini for Google.

This option uses signed references only. It matches reasoning effort, temperature handling, and a 256-token output limit for short answers and tokenizer probes. **Token usage can increase.** A batch validates all IDs and protocols before scheduling work and shares one snapshot. Failed preflight stops the check without switching protocols or dropping reasoning settings. Target URL, credentials and requested model name stay unchanged. The client cannot enforce upstream behavior or reconstruct historical long-task budgets.

Release 2 uses Responses with low reasoning effort for both Luna and Astra. For a same-family comparison, enable signed settings and select the native protocol. The two OpenAI references in release 1 used different reasoning settings.

### Comparing two models in the same family

Select a **standard** registry check with an exact reference ID. When one signed sibling from the same release is available, the report compares both models using the same 180 short answers. It adds no calls and keeps the original verdict and identity decision.

- A preference for the declared ID can coexist with an alert or partial routing. Check version, channel and system prompts. A preference for the other ID warrants an independent retest. Two directional shifts or an unclear result leave the comparison unresolved.
- Release 2 supports Luna and Astra, Haiku and Opus, and Hydrogen and Carbon. The diagnostic requires complete short-answer panels, matching protocol and decoding settings, at least ten common matching token deltas, and stability and duplicate checks.

Expand the report for the statistics. JSON reports include `reference_info.sibling_check` and batch exports include `sibling_check`. This compares the two references only. See the [split experiments and limitations](benchmarks/sibling_direction.md).

## Quick start

Use Python 3.11+ from the repository root. On macOS you can also open `start_mac.command`.

```bash
uv sync --extra dev
uv run verityprobe web
```

The default address is `http://127.0.0.1:8765`. Run an offline demo without credentials in the UI or CLI.

```bash
uv run verityprobe demo --scenario gpt_as_deepseek
uv run verityprobe demo --scenario claude_as_kimi
uv run verityprobe demo --scenario partial_spoof_25pct
uv run verityprobe demo --scenario genuine_gpt
```

### Single-user Docker deployment

From the repository root, run `docker compose up -d --build --wait`. Open `http://127.0.0.1:8765` and sign in as `admin`. In a private terminal, use `docker compose exec verityprobe cat /home/verityprobe/.verityprobe/web-password` to read the generated password. On a remote machine, keep the loopback binding and use `ssh -N -L 127.0.0.1:18765:127.0.0.1:8765 user@server` from your computer, then browse to `http://127.0.0.1:18765`. Basic authentication needs a trusted connection. Do not publish this service directly to the internet.

Set `VERITYPROBE_RELAY_HOSTS` in the project `.env` to a comma-separated list of exact relay DNS names and recreate the container. Only preset official hosts and approved public HTTPS destinations on port 443 are allowed. Server mode disables saving keys in the UI and ignores local provider keys in `.env` and `keys.json`. Enter one-time keys or mount provider secrets, e.g. `OPENAI_API_KEY_FILE`. History, fingerprints, enrollment checkpoints and the generated password persist in the private named volume. In-flight verification jobs do not survive restarts. Avoid deleting the volume. See [deployment notes in Chinese](DEPLOYMENT_ZH.md).

### Compare several targets

In the verification workspace choose **Multiple models** to share a target URL and key while setting each model's protocol, reference ID, and live provider independently. Official credentials are grouped by provider. Choose **Multiple APIs** to use one model ID and reference across URLs with separate keys and protocols. Enter credentials in the key fields. Batch URLs cannot contain user info, a query or a fragment.

A batch contains 2–20 independent verifications with 1–4 parallel jobs (default 2). Each live job calls its own official reference. Two standard live jobs plan 812 initial probes, compared with 406 for registry checks. Check the estimate before confirming. Preflight, negotiation, retries and optional retests are extra.

The table preserves input order. Inspect each report, or export the JSON summary after all jobs finish. One failure does not stop other jobs. Closing the page does not cancel submitted work. Only pending batch job IDs are saved in tab session storage for refresh recovery. Jobs live in one server process. Saved reports remain in history. Use this UI in a trusted single-user environment.

### Compare two endpoints

Set `VERITYPROBE_RELAY_KEY` and `OPENAI_API_KEY` separately in your environment. Supply the relay's routing alias as `--model` and the direct provider's model ID as `--official-model`.

```bash
uv run verityprobe verify \
  --base-url https://relay.example/v1 --model relay-alias \
  --official-provider openai --official-model gpt-6.2-sol \
  --depth quick --md-out report.md --json-out report.json
```

For Claude, set `ANTHROPIC_API_KEY` and use `--official-provider anthropic --official-model claude-opus-5-5`. Add `--provider anthropic` when the **relay** uses native Messages. Confirm that your account can call the chosen model. A failed preflight on either side stops the scan.

| Depth | Short answers | Probe calls per side | Live A/B total |
|---|---:|---:|---:|
| quick | 10 × 5 | 71 | 142 |
| standard | 18 × 10 | 203 | 406 |
| deep | 24 × 20 | 504 | 1,008 |

These totals exclude preflight, model listing, retries and parameter negotiation. Both endpoints may charge for input, output and reasoning. Start with a quick scan. Retest anomalies at other times and lengths with a pinned revision and matched decoding settings before drawing conclusions about a provider.

### OpenAI Responses and Chat Completions

Choose **OpenAI Responses** in the web protocol selector to send preflight and all generation requests directly to `/v1/responses`. The relay and direct OpenAI reference have independent selectors. Single and batch enrollment also support this choice. Model listing still uses `/v1/models`.

- Use `--api-mode responses` with `verify`, `identify` or `enroll`. In a live comparison, use `--official-api-mode responses` for the direct OpenAI endpoint.
- Choose `chat_completions` to pin `/v1/chat/completions`. Neither explicit mode switches to the other generation endpoint.
- The default `auto` prefers Responses for OpenAI and recognizable GPT or o-series models on compatible endpoints. Other compatible models start with Chat Completions. A full generation URL takes precedence. Only automatically inferred routes can switch once on a route error, before negotiation completes.
- OpenAI plan entries accept `"api_mode": "responses"`. Omitting the field preserves earlier batch checkpoints. Changing mode creates a separate batch and can refresh the same model and depth.

### Screen for mixed routing

Live A/B and exact-ID registry checks test whether the relay produces more unusual short answers, even when `usage` is missing. Compatible enrollments from other families provide additional directions to test. Standard and deep scans also compare the first and second halves of a scan. These checks reuse the original responses.

**If you already suspect a particular substitute**, select an alternative fingerprint in standard or deep live A/B, or add `--contrast-profile PROFILE_ID` to `verify`. Find the ID with `verityprobe list`. The experiment defaults to off. Use a trusted, independent enrollment from a different family. Initial probe counts stay fixed. If you separately enable adaptive retesting, the number of follow-up calls can change.

In a public short-answer replay with a multi-family library, alerts at 10% independent routing rose from 555/3,456 to 605/3,456 when the exact substitute was preselected. With a wrong family they fell to 551/3,456. False alarms on clean controls rose from 2/368 to 3/368 or 4/368. **Even a correct choice misses most low-rate cases. Alerts cannot identify the substitute.** See [methods and counterexamples](benchmarks/contrast.md).

**If substitution may occur during specific periods**, select spaced sampling in a standard or deep live A/B scan, or pass `--split-delay 60` to `verify`. This option is off by default. Both sides finish their first short-answer batch, wait together, then resume without extra initial probes. The 60-second gap is an example. Spacing produced no additional alerts on independently routed requests in our replay. Insufficient responses in either window or a shifting reference can make the result inconclusive. See [assumptions, false alarms and counterexamples](benchmarks/spaced_sampling.md).

**Standard and deep scans automatically check directional drift and rare answers together** when there is enough data. A joint warning can appear even when neither check flagged on its own. It reuses the same answers and only recommends retesting. Quick scans skip it.

Across 6,720 public short-answer comparisons per rate on new splits without a registry, alerts rose from 324 to 355 at 5% random substitution and from 991 to 1,078 at 10%. **Most comparisons still raised no alert at either rate.** In 4,000 unmodified full-flow simulations, false alerts rose from 46 to 47. See [joint screening, misses and false alerts](benchmarks/joint_screen.md).

**To screen for scattered substitutions without prior enrollments**, select experimental focused sampling in a standard live A/B scan or use `verify --focused`. It changes the first batch from 18 prompts × 10 attempts to 12 prompts × 15 per endpoint. The total stays at 406 probes. Usage and retries can change the cost.

This option defaults to off. Before joint screening, full-flow simulations at 10% random substitution produced 76/400 alerts with the regular panel and 218/400 with focused sampling. Across two batches of unmodified simulations, false alerts rose from 34/4,000 to 40/4,000. Public task results varied. Narrower coverage can miss differences on other prompts. See the [paired comparisons and missed cases](benchmarks/focused_sampling.md).

**For suspected runs of consecutive substitutions**, use `verify --check-bursts` or the matching checkbox in a standard or deep live A/B scan. This experimental option defaults to off. It looks for clusters of rare answers in the scheduled order of the first batch, without extra requests or prior enrollments. A relay flag alone prompts a retest. A reference flag makes the result inconclusive. Concurrency, caching and configuration changes can affect the result.

In English/Chinese replays with 9 consecutive substitutions among 180 short requests, alerts rose from 55/864 to 139/864. After shuffling those same answers within each prompt, both settings raised 55/864 alerts. **Scattered substitutions remain difficult to detect.** See the [burst and false-alarm comparisons](benchmarks/README.md#短时集中检查).

For live A/B, the experimental `verify --use-enrollment` option and matching checkbox **default to off**. The check places more weight on unexpected answers to prompts that previously elicited consistent replies. The report counts how often each endpoint produced an answer missing from the same prior enrollment for that prompt. Ordinary variation can produce unseen answers, so these counts cannot estimate the routing share.

Use trusted enrollments with matching revisions and sampling settings. Older revisions and caching can increase false alarms. If no compatible profile exists, the scan uses the ordinary rare-answer check. The option does not enroll a model or enable paid follow-up.

At 10% random substitution in 400 standard-depth, full-flow simulations with usage hidden, the default check raised 97 alerts and history weighting raised 179. The weighted check raised 167 alerts in 864 English/Chinese short-answer replays on public data. Results varied across settings, and controls also produced false alarms. See the [paired comparisons](benchmarks/joint_screen.md).

**If you have a trusted, independently collected enrollment of the same revision**, enable the pooling checkbox under history weighting or pass `verify --pool-history` (includes weighting). This option defaults to off and requires a standard or deep live A/B scan. For borderline results that pass the control checks, it combines earlier and current direct answers in one separate rare-answer test. It adds no requests and can only suggest a retest on its own. Leave it off if the source, revision or caching policy is uncertain.

On the same English/Chinese public replay, alerts rose from 167/864 to 170/864 at 10% random substitution and from 63/864 to 64/864 at 5%. In a separate set of 2,000 unmodified full-flow simulations before joint screening, false alerts rose from 14 to 16. See the [pooled controls and stress tests](benchmarks/pooled_history.md).

For live A/B only, enable the optional retest in the UI or pass `--adaptive` to `verify`. It defaults to off. When the initial scan has no alert and the routing p-value falls in (0.005, 0.10], each endpoint receives ten fresh repeats of up to ten selected prompts. **This may cost up to 100 extra probes per endpoint**, excluding retries and negotiation. Answers common in the initial direct-provider sample receive lower weights. The confirmation permutation test compares only fresh responses. Unusable follow-up data give an inconclusive result.

The pilot sets the confirmation cutoff before the fresh batch. An initial alert skips the optional retest. Live detection rates remain unknown. See the [historical retest comparison](benchmarks/README.md#分档复测与替代家族排查).

A routing warning warrants a repeat with matched settings. Temperature changes, caching or system prompts can cause drift. The screen cannot identify a substitute or measure its routing share. Quick scans missed most partial replacements in the simulation. See the [offline experiments](benchmarks/README.md#混合路由筛查).

### Start with three reference models

Run `uv run verityprobe plan-enrollment examples/starter.json` for an offline preview of GPT-6 Luna, Claude Haiku 5.5 and Gemini 4 Hydrogen. Standard depth uses about 205 requests per model, 615 in total before retries. Configure direct access separately before collection. One version per family allows preliminary family comparisons. Verifying a different version still requires an independent reference for that version.

### Preview an enrollment batch

In the enrollment tab, add models in priority order, choose depths and optionally set budgets. Select **Preview only** for per-model requests, local refresh warnings and the number of consecutive entries covered from the start. The preview uses no keys, checks no account permissions and never starts an enrollment. Download the JSON plan for reuse on the command line.

```bash
uv run verityprobe plan-enrollment examples/enrollment-plan.json
uv run verityprobe plan-enrollment verityprobe-plan.json --json
```

The first command uses [five placeholder model IDs](examples/enrollment-plan.json). The second reads a downloaded plan. Quick, standard and deep make 71, 203 and 504 probes per model. A successful enrollment also makes one preflight and one catalog request. Five standard entries therefore plan 1,025 requests. A 1,000-request budget covers the first four. Plans accept up to 100 entries. Keep keys out of the file. The planner flags duplicate destinations, conflicting IDs and corrupt existing files.

**Use the price scenario for planning only.** Supply both `input_per_million` and `output_per_million` per model in one currency (`CNY` or `USD`). Missing rates leave the total unknown. Optional `request_budget` and `budget` compare requests and spending respectively. This scenario assumes one input token per UTF-8 prompt byte and full initial output limits, including preflight. Catalog requests contribute no tokens. Protocol overhead, additional reasoning, tiered pricing, negotiation and retries are excluded. Actual bills may be higher or lower. The preview cannot cap spending.

### Run or resume a batch

1. Use real model IDs available to your account, preview the plan and keep the downloaded JSON. The example IDs are placeholders. Configure provider keys separately. **Never put credentials in the plan.**
2. Review the preview or load the downloaded file in **Batch enrollment and resume**. Check the pending updates and limits. Only a confirmed start or resume calls the providers. Models run in order, with one active batch per local data directory.
3. A pause takes effect after the current model finishes. Closing the page leaves the worker running. Reload the same plan after a restart. Missing keys, failed enrollments, quality checks or insufficient budgets can stop the batch. Completed files are retained. An unfinished model restarts from its first request, with earlier charges still counted.
4. To raise the cumulative limits, edit just the request or spending budget, preview again and keep the updated file. **Changing model IDs, providers, API modes, order, depth, currency or rates creates a different batch that can repeat charges and refresh files.**

The first command only checks status. The second authorizes paid execution or resume. Run the third from another terminal to request a pause.

```bash
uv run verityprobe enroll-batch verityprobe-plan.json
uv run verityprobe enroll-batch verityprobe-plan.json --execute
uv run verityprobe enroll-batch verityprobe-plan.json --pause
```

**Request limits** count HTTP attempts before dispatch, including preflights, catalog queries, negotiation and retries. The default cap is the preview total, leaving no extra room for retries. A model starts only if its expected requests fit. Retries can exhaust the cap mid-model. A crash may count reserved requests that were never sent. In the five-family simulation, a 1,000-request cap stopped after four models and 820 attempts. Raising the cap to 1,025 completed the fifth. Running the same plan again added no calls.

**Spending limits apply to the planning scenario only.** Each attempt, including retries, uses prompt bytes, requested output limits and supplied rates. Missing rates or unknown output limits stop a money-limited run. Real billing can differ due to metering, extra reasoning and protocol overhead. For a hard monetary cap, also use provider-side controls.

Keep the plan, fingerprints and local checkpoints in `~/.verityprobe/batches/` together for recovery. Checkpoints contain progress and checksums, without keys, plan text or replies. Missing or modified completed fingerprints must be reviewed and restored. Deleting a checkpoint may repeat charges. Completed batches do not run again. Use individual enrollment below to refresh one model.

### Build a library

Use direct provider keys for enrollment. Set each model variable to an ID available to your account. The Web UI can query the provider's catalog.

```bash
uv run verityprobe enroll --provider qwen --model "$QWEN_MODEL" --depth standard
uv run verityprobe enroll --provider kimi --model "$KIMI_MODEL" --depth standard
uv run verityprobe enroll --provider glm --model "$GLM_MODEL" --depth standard
uv run verityprobe enroll --provider doubao --model "$DOUBAO_MODEL" --depth standard
uv run verityprobe enroll --provider deepseek --model "$DEEPSEEK_MODEL" --depth standard
uv run verityprobe list

uv run verityprobe identify --base-url https://relay.example/v1 \
  --model relay-alias --depth standard --json-out identity.json
```

To distinguish versions, enroll more than one ID from the same family. The default directory is `~/.verityprobe/fingerprints/`. Repeating the same family, ID and depth updates a file. Use a separate `--save-dir` for independent replication. Duplicate profiles for one ID do not add extra family votes.

### Fingerprint quality and local versions

The registry reports valid short answers against the full planned depth, including missing prompts. Six complete standard prompts give 60/180. Usable samples need six prompts with three valid replies each, at least 30 such replies covering 60% of the plan, diversity and a constrained prompt. Format, pack and stability checks also apply. Ineligible real profiles remain visible but are excluded from verification. Passing these checks cannot establish provenance or model identity.

Choose **Versions** to see older local files, compare the latest change and restore a previous version. Each update or restore backs up the current file first. Archives never enter the candidate list. A reminder after 30 days or with an invalid date neither disables the reference nor launches enrollment.

```bash
uv run verityprobe fingerprint-versions "$PROFILE_ID" --json
uv run verityprobe restore-fingerprint "$PROFILE_ID" --version "$VERSION" --current "$CURRENT"
```

Use the full archived `version` and `current` identifiers from the first command. The second command changes the active file. Review again if it has changed. Restoring a file tracked by a completed batch can block resume until reviewed. Private archives under `~/.verityprobe/fingerprints/.versions/` include sample excerpts. Keep them out of public contributions. Custom save directories hold their own archives. The UI and CLI manage the default local registry only. Deleting a local profile also deletes its archived versions.

**Revision drift checks compare two samples only.** In 100 simulations per rate, the check flagged no cases at 5% or 10% random substitution and only seven at 25%. A quiet result cannot rule out routing changes. See [the replay and its limits](benchmarks/README.md#指纹版本偏移).

### Share a reference safely

Select **Public export** in the registry or run `verityprobe export-public PROFILE_ID --output-dir public-review`. The regular download may include answer excerpts and notes. Review the public copy locally before sharing. It retains model IDs, normalized short answers and task statistics. No command here uploads anything.

Run `verityprobe audit-public public-review --json` to check the staged copy. The public library, CI and package checks also guard against conflicting labels, invalid counts, accidental duplicates and private fields. Follow the [review checklist](CONTRIBUTING.md). Automated checks cannot prove a provider served a particular model.

In a [masked five-family replay](benchmarks/README.md#五家族盲测), one reference per family yielded 39 correct family calls across 248 queries and no model ID calls. With three per family, 33 of 43 ID calls matched and 10 were wrong. With all 62 labels present, all 86 ID calls matched. Removing the requested ID still yielded 18 wrong ID calls in 248 queries. The replay reuses public request labels and cannot estimate live relay accuracy.

### Which prompts distinguish models?

Open the registry and expand **Probe quality**, or run `uv run verityprobe probe-quality`. Add `--json` for aggregate data. The analysis uses local fingerprints and makes no model calls or changes to scan panels.

Given seven answers from one model, how often is the next answer new? Compare a held-out response from that model with one from a different family. If these rates are 10% and 60%, the gap is 50 percentage points. A prompt that almost always produces new answers from both sources has little value by this measure.

Each prompt needs at least two families and each included model needs at least eight valid answers with 80% coverage. A quick scan alone is too small. The gap describes the current library. It did not consistently predict higher detection rates than fixed focused sampling. See the [method and held-out comparisons](benchmarks/probe_quality.md).

**Long-form style experiment.** On six fixed prompts from EQ-Bench, the current style distance ranked the matching label first in 34 of 55 comparisons. An experimental measure reached 49, falling to 33 when the query used six different topics. The analysis used 4,437 public English writing samples across both cohorts. The new measure stays offline. See [topic changes, absent IDs and mixed routing](benchmarks/writing_style.md).

**Combining short answers and writing style.** In four offline splits of 46 matching request labels, a joint check recovered 78 of 184 IDs, compared with 65 using the current weights and 86 using short answers alone. With the true ID removed, the counts of wrong IDs were 0, 6 and 9 respectively. Requiring a writing record alone eliminated seven of those nine errors. Different writing topics reduced joint recoveries to 38. This method remains offline. See [coverage, mixed requests and Chinese, math and code controls](benchmarks/joint_identity.md).

**Task-specific style weights** ranked the correct label first in 979 of 2,674 cross-prompt queries, up from 484 with the existing style distance. After abstention the weighted method gave 135 IDs, 33 of them wrong. On the third evaluation shard, removing the correct ID increased false calls from 32 to 41 compared with the original distance. This stays offline. See [results and limits](benchmarks/task_style.md) or open [the local comparison](benchmarks/task_style.html) in a browser.

## Evidence and interpretation

1. Compare normalized short answers using mean Jensen–Shannon divergence. Shuffle labels within each prompt while preserving sample sizes. Real registry checks and rankings sharing at least 18 built-in prompts use 9,999 permutations. Other ordinary comparisons use 999. The Monte Carlo p-value counts ties and adds one to both the extreme count and the draw count before division. This assumes exchangeable responses under the null. Caching, wrappers and decoding changes can violate that assumption.
2. Subtract baseline input-token counts to reduce constant template overhead. Dynamic prompts, shared tokenizers or rewritten usage can obscure the result.
3. Inspect style, echoed IDs, protocol prefixes and the account's visible catalog as supporting context.
4. Compare long-context counts and task scores. Check for truncation and differing settings before inferring routing changes.
5. Inspect the short-answer tail for unusual responses. This exploratory diagnostic has zero additional weight because it reuses the short answers. It lacks white-box reference logits and cannot measure a substitution rate.

**Behavioral observations** reuse six existing replies to check for Han characters, three punctuated Chinese sentences, an explicit sum, a Python function docstring, four list lines and a structured database comparison. The checks are descriptive and have no scoring or attribution weight. Generated code is never executed. Older fingerprints show missing observations as unrecorded.

Behavioral and hard tasks exclude provider-reported truncation, errors, empty replies and recognized service notices. Style requires the same set of at least three completed tasks. Hard scores require matching scoring versions and at least two shared completed tasks. When exclusions leave too few shared tasks and no other evidence raises an alert, the result is inconclusive (`insufficient_tasks`). Older fingerprints remain readable and incompatible hard scores are skipped. See the [offline truncation and routing controls](benchmarks/behavior_checks.md).

Short answers are checked against the format of each prompt. For the built-in pack, at least one shared integer or fixed-choice prompt must have three or more valid answers on each side. Re-enroll any old reference that might contain queue messages or other service notices.

Use `composite_similarity` only when `similarity_status` is `measured`. A measured zero is valid. With no comparison, insufficient evidence or incompatible settings, the score is `null`. History retains the record without plotting a point. The status distinguishes mismatched settings (`sampling_mismatch`) from missing references (`no_reference`).

The `verdict` field keeps legacy codes. `VERIFIED_GENUINE` means no substantial difference was detected in this sample. `FAKE_SPOOFED` indicates corroborated discrepancies consistent with possible substitution. `SUSPICIOUS_MODIFIED` calls for a repeat. `INCONCLUSIVE` means there was insufficient evidence or no claim was tested. For `identify`, use `identification.level`, `family` and `model_id`. Legacy fields `confidence`, `posterior_prob`, `probability` and `estimated_substitution_rate` are uncalibrated scores.

Use `identification` for the decision. Candidates need enough shared prompts, and the leading reference must have at least 50% mean overlap with the target’s answer distributions. By default, a similarity gap below 0.30 to the closest sibling limits the result to a family at most. Even a 100% similarity score at the top of the ranking cannot rule out a missing revision. See [abstention rules and remaining errors](benchmarks/open_set.md).

**Identification with signed references** requires complete sampling settings for a model ID. The protocol and short-answer limit must match the leading signed reference. Both profiles need valid tokenizer baselines, at least ten shared counts with all shared counts matching, and complete task inventories meeting the minimums. When evidence is missing, the result can stay at family level or unknown. Some standard runs also report `reference_info.family_comparison`. This describes which of two eligible signed siblings has closer short answers. It reuses existing responses, leaves `identification.model_id` unchanged and cannot rule out a missing model.

**Experimental prompt recheck is off by default.** If the actual revision is known to be enrolled, enable the checkbox under Identify or add `--recheck-siblings` to `identify` at standard or deep depth. It reuses the same answers without extra requests. Correct IDs rose from 47/98 to 49/98 on the full English/Chinese panel and from 46/98 to 47/98 on Arabic/Russian. In deep simulations with only similar revisions enrolled, wrong IDs rose from 69/315 to 82/315. Leave it off if the real revision may be missing. See [paired results and failure cases](benchmarks/sibling_recheck.md).

**Offline benchmark at default settings** used 98 OpenRouter request labels. The full English/Chinese and Arabic/Russian panels each produced 91 correct family calls, with 47 and 46 correct IDs respectively. With the correct ID removed, the two panels still produced 7 and 5 incorrect IDs. See [data and denominators](benchmarks/README.md).

**When the target might be missing**, the decision also considers unequal response availability and shifts in short answers. Wrong family calls fell from 18 to 6 across 628 queries outside the registry. With just the correct ID removed, the new rules also yielded 41 fewer correct family calls across 2,612 queries. If the report flags a gap in valid answer rates, investigate failed requests and refusals before repeating the test. These splits reuse data and cannot estimate live relay accuracy. Small samples or missing usage can hide low-rate substitution. See [open-set errors and missing-answer controls](benchmarks/family_evidence.md).

## Privacy and research

The Web UI binds to localhost by default. Keys explicitly saved through the UI are plaintext in `~/.verityprobe/keys.json` with mode `0600`. Reports persist in local history. Review URLs, diagnostics and sample outputs before sharing. A checksum detects changes to data and cannot authenticate the contributor. Only query endpoints you are authorized to use.

- [One Token Is Enough, Bruckner](https://arxiv.org/abs/2607.10252) and [public data](https://doi.org/10.5281/zenodo.21278557)
- [Real Money, Fake Models, Zhang et al.](https://arxiv.org/abs/2603.01919)
- [API-TAIL, Mei et al.](https://arxiv.org/abs/2610.36801), related research on partial substitution
- [OpenAI GPT-6.2 Sol](https://developers.openai.com/api/docs/models/gpt-6.2-sol) and [Claude model overview](https://platform.claude.com/docs/en/about-claude/models/overview)

[MIT License](LICENSE)
