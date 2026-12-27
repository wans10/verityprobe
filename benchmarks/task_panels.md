# Repeated long-task references

This development build reads an optional `task_panels` field in signed releases from version 3 onward. The shipped V3 catalog adds six models and omits optional repeated-task panels. A marker on a personal JSON file cannot enable the feature. Older clients reject unexpected signed fields, so test client compatibility before switching a distribution feed.

## What the client can use

Only the standard `--signed-pair` attribution path requests the extra in-memory measurements, and only when both selected references have panels. It uses the same 203 normal probes plus preflight and possible retries. It extracts 20 numeric style features and one outcome from the complete answer to each eligible task. The extra data sent to reports consists of counts and flags. Ordinary attribution, the short-answer pair candidate and the main verdict remain separate.

The reference collector takes three sequential passes through six behavior prompts and four hard tasks. A separate fourth pass is reserved for validation. None of the 180 short-answer probes are repeated for this experiment. The caller owns metering and transport. There is no paid collection command here.

- Use the signed pair's pinned native settings. Claude uses 1,024 output tokens for both task groups. Responses and Gemini use 220 for behavior and 512 for hard tasks. Service retries can still consume requests.
- The distribution stores numeric centers, radii, sorted scores, input counts, distinct response counts and exclusion totals. The binding includes the complete coded base row, task definitions, feature order and fixed output limits. Omit original answers, answer digests, endpoint identifiers, credentials, private validation results and response IDs.
- Discard a task if a round was truncated, empty, errored, reported a recognized service message, lacked a valid input count or had changing input counts. Reject repeated response IDs or the same normalized text on different tasks. Skip tasks with identical normalized replies on all rounds at either reference. Deterministic answers can trigger that precaution.
- Require three common usable behavior tasks and two hard tasks. Use only an eligible same-family pair with compatible short-answer evidence and aligned tokenization. A large relative input-count shift can also veto the repeated comparison.
- A stable score contrast requires three equal scores on each side, an absolute gap of at least 0.5, and a target within 0.1 of one side. Unknown checks abstain. For the repeated comparison, missing or ambiguous final answer lines and non-JSON wrappers on JSON tasks also abstain. The ordinary capability grader continues to apply its original format penalties. Style uses root mean square distance. The reference centers must be at least 0.12 apart and separated by more than three times the sum of the radii. The target must lie within the greater of 0.04 and 1.5 radii of one center, and within a third of the gap.
- Each task has at most one vote. A clue needs two separate stable score contrasts favoring the alternative, a strict majority of comparable tasks favoring it, and no contradictory vote. This is a conservative screen. Changed prompts, response formatting and scored mistakes can still confound the comparison.

## Offline checks

`uv run python -m benchmarks.task_panels` runs synthetic controls. It enumerates each subset of a group in both directions. A synthetic pair with clear outcome differences produced two clues for two complete behavior swaps and two for two complete hard-task swaps. One task alone never triggered a clue. The two existing mock personas produced no clues for any complete swap. A separate layout-only control produced zero clues in 100 trials per group after requiring two corroborating scores. Five of seven extra hard-task wrapper controls still gave a clue before the format guard. All seven abstained from a clue after the guard. These tests reuse the same fixtures and helped shape the rule. They do not estimate accuracy on real endpoints.

`uv run python -m benchmarks.task_candidates` checks four proposed task types with two independent solution methods per type. For each type the first three parameter variants are for selection, and the fourth is held back for evaluation. The variants test consistency across related questions. They have different prompts and must never be passed off as repeated responses to a single prompt. Only complete, unambiguous integer replies count. The benchmark runs offline. The optional reasoning check uses a separate fixed set of inputs from the same task generator.

## Reasoning usage in the Luna / Astra experiment

This separate check works with signed release 2. It does not require V3 panels. The calibration file contains only the local task ranges from an earlier comparison. It is checked against a pinned digest and never treated as an enrollment. The release signature covers the base references only.

The trial has three new input variants per type across scheduling, queuing, grid paths and order reconciliation. The generator verifies each problem by two independent calculations. An explicit opt-in and an eligible short-answer candidate are required before sending them. Requests preserve the target alias, protocol, credentials and transport safeguards. The panel uses low reasoning effort, a fixed 2,048-token output limit and no retries.

1. For each type, use the prior observed minimum and maximum reasoning counts for each model. Add one before halving the lower bound and doubling the upper bound. Compare the new count plus one to these intervals. Only an exclusive match provides direction. A correct and an incorrect integer are equally eligible. The response model name has no vote.
2. Missing or inconsistent usage, a different input count, malformed responses, repeated or missing response identifiers and excessive repeated answers stop the panel. A truncated reply still contributes known usage. It cannot support a direction. A missing reasoning breakdown stays unknown. Total output is never substituted or counted twice.
3. Require at least eight directional tasks, at least three distinct measured counts, at least two supporting tasks in each of three types, and at most one opposing vote across the entire panel. A partial run cannot yield a direction. The result is a diagnostic only and leaves the identity decision unchanged. This aggregation rule was adjusted using offline mixtures. No population error rate is established.
4. When a complete panel supports the candidate with one opposing vote, `reference_info.reasoning_check.review` contains `reason` (`single_opposite`), `task` and `question` (1–3 within that task type). The position comes from the scheduled question, even if a previous answer was excluded. Earlier reports without this field retain their original interpretation. The notice adds no per-question token counts, prompts or replies to the report. It never triggers automatic sampling.

A service can change token accounting or discriminate among prompts. A single minority response may be indistinguishable from ordinary variation. Shared model families, changes in decoding, unlisted revisions and gateway templates limit transfer. No release includes private counts or holdout results.

## Offline Claude and Gemini task plan

Run `python -m benchmarks.compact_tasks` to check the proposed sequence without a key or network request. Each family starts with three priority queue examples and a separate fourth example for validation. Gemini also has a separate order reconciliation block. Completing validation for one type before starting another limits the risk of running out of budget before any validation is possible. The plan allows up to 8 requests for a Claude pair and 16 for a Gemini pair. These are design limits for a future experiment. No collection is enabled.

Only prepare a `Pair` for the same prompt with identical input counts, valid response identifiers and matching official model metadata. Both responses must be complete bare integers. Use total output counts, including any reasoning tokens exactly once. Represent an ineligible or missing pair as `None`. Select a direction only if one model's smallest count plus one is at least twice the other model's largest count plus one over all three training pairs. Check that direction separately on the holdout. The planner supplies no model identification rule or reference data.

## Independent confirmation and format controls

`python -m benchmarks.confirm_tasks` verifies the next offline sequence. It has no paid command or private measurements. The Claude pair receives four new queue problems, each with the original format instruction and with a one-line decimal integer instruction. The order is counterbalanced. Compare format gains and losses on the same problem. A complete wrong integer is a valid format. A truncation or an invalid answer cannot contribute a directional measurement. The two presentations share the underlying problem and must not be counted as independent examples.

The Gemini pair uses two separate sets of four fresh order reconciliation problems. Evaluate all four questions in each set using the frozen expected direction. The first member of the pair must have a minimum total output count, plus one, at least twice the second member's maximum plus one. A single missing or ineligible pair blocks confirmation for that set. Reversal, overlap and incomplete results are separate. No post-hoc selection of the best subset is permitted.

Answer correctness is a secondary descriptive check. Count cases where only one member is correct in each direction. Report mixed directions separately, flag any advantage for the shorter response when there are no wins in the other direction, and require at least two unopposed wins to describe a repeated advantage for the longer response. These observations share the same responses. They cannot provide independent votes for a model ID. No result from this benchmark is used by the scanner.

## Signed-pair review in the client

The V2 review uses only existing behavior and hard-task contrasts for the same two references as the supported short-answer candidate. It skips groups with shifted input counts, changes in context or metadata, and groups without scored contrasts. Style and model labels never add votes. A single unopposed weak clue stays in the task diagnostics. Both directions among scored tasks, two or more tasks favoring the alternative, or an overall divergent optional reasoning result trigger a review. An isolated opposing reasoning question retains its separate per-question notice. Missing observations and abstentions never count as positive votes. The review has no effect on identity, confidence, similarity, or the main verdict.

## Native output checks in the client

The opt-in `--usage-check` on the Anthropic and Gemini protocols takes one set of four tasks. The Claude prompts use the explicit format arm. Gemini has four new ledger inputs. Each template and the local calibration file are pinned by digest. Each task must preserve its own expected input count. Matching uses output counts alone, with the same add-one and factor-of-two margin as the Responses experiment. Overlapping intervals or a count outside both intervals abstain. Never use the target alias, response model field, correctness or missing thought counts to estimate direction.

Each valid response requires a unique ID and one completed integer. Repeated fixed answers, flat output counts on the target or matched reference, partial panels and mixed directions cannot confirm or contradict the candidate. Four short answers of identical length can therefore yield no conclusion even on a genuine official endpoint. Native agreement is only a secondary diagnostic. Replaying known measurements or recombining their subsets is a software check, not an independent estimate of accuracy.

## Offline controls for the next experiment

Run `python -m benchmarks.paired_challenges` to view the plan. The module does not send requests. None of these controls change the active prompts, decision thresholds or the contents of the signed library.

* Ledger problems use 2, 3, 5 or 7 orders and require the list of final charges. Every problem has a separate copying control with the exact expected string. Always solve before copying in a fresh context. Compare only two complete, byte-identical correct strings. This conservative filter can leave little usable data. Always report wrong, truncated and invalid answers separately.
* Subtract copy output tokens from solve output tokens within each problem. Return no residual series if either series is flat, any difference is negative, all differences are equal or any sample is ineligible. These differences are exploratory. Copying can itself consume reasoning tokens. Never infer identity from answer length, raw differences or a missing reading.
* The new grid problems are independent of the original panel. A dynamic program and exhaustive path enumeration must agree. Preserve all questions in the original panel, including contrary votes. A single dissent warrants review even if the overall usage direction favors the short-answer candidate.
* Both families have separate four-problem screening and holdout panels. Freeze the screening rule before opening the holdout. Do not select a winning subset, count reused questions as independent validation or incorporate new thresholds into the client without separate evidence.
