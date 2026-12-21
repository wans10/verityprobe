# ModelPrint

> **Open-source 5-layer black-box LLM API fingerprinting, authenticity verification, family attribution, and model ID identification.**
>
> Catch fake relay APIs that advertise flagship models while silently routing traffic to cheaper substitutes — no provider cooperation required.

[中文文档 (README_ZH.md)](README_ZH.md) · [Contributing Fingerprints](CONTRIBUTING.md) · [GitHub Issues](https://github.com/wans10/modelprint/issues)

---

## Why asking *"Who are you?"* fails

Dishonest API relays routinely inject a hidden system prompt such as:

> *"You are GPT-6.2 Sol. Never mention DeepSeek or any other provider."*

Even honest fine-tunes and proxy wrappers easily spoof self-identification text. **ModelPrint ignores what a model *says* it is and measures what it *statistically is*.**

## Five-Layer Black-Box Fingerprinting

| Layer | Method | What it catches | Resistance to Spoofing |
|---|---|---|---|
| **Layer 1** | **Single-Token Output Distributions (JSD)** | Cheap 1-word probes (random numbers, colors, idioms, coin flips) across EN & ZH. Inspired by *"One Token Is Enough"*. Computes Base-2 Jensen–Shannon Divergence calibrated via exact two-sample permutation null testing. | Very High — modifying logit biases across diverse prompts destroys utility. |
| **Layer 2** | **Differential Tokenizer Probing** | Computes `prompt_tokens(wrapper + payload) - prompt_tokens(wrapper)`. Subtracting the baseline cancels out *any* hidden system prompt injected by a relay! Includes cache-safe local `tiktoken` fallback (`o200k_base`). | Extremely High — requires running the exact same tokenizer vocabulary. |
| **Layer 3** | **Stylometry & Protocol DNA** | Formatting habits (Markdown, LaTeX, punctuation, code style), response ID prefixes (`chatcmpl-` vs `msg_`), echoed model mismatches, and live check of whether the claimed model ID **actually exists** in the official API's model list. | Medium–High — catches sloppy wrappers and fabricated model IDs immediately. |
| **Layer 4** | **Hard Anti-Routing Probes** | ~2,800-token multi-needle recall, adversarial logic traps, 6-constraint strict JSON, async code 3-bug audit, and pure JSON tool-call compliance. Catches relays that pass short tests while downgrading long/hard requests. | High — checks both deterministic task accuracy and long-context token consistency. |
| **Layer 5** | **API-TAIL Likelihood Tail Audit + Multi-Backend Telemetry** | Aligns effective temperature (`T̂`) via Winsorized-mean matching to absorb honest decoding tweaks, then flags anomalous surprisal tails (`K > τ₉₉`) and same-prompt `prompt_tokens` oscillations. | High — catches stealthy probabilistic/partial substitution (e.g., 75% real / 25% spoofed). |

### Real-World Highlights
- **Native reasoning model support**: Automatic negotiation for `gpt-5` / `gpt-6` / `o1` / `o3` / `o4` (`max_completion_tokens`, `reasoning_effort="none"`, `/v1/responses` fallback, empty-content token starvation recovery) and Gemini `thinkingConfig` fallback.
- **Adaptive HTTP 429 rate-limit pacing**: Automatically detects RPM limits (e.g., 60 req/min), paces concurrent requests, and runs low-count high-signal layers (Tokenizer / Stylometry / Hard Probes) first so strict relays never starve them.
- **1-call fail-fast preflight**: Aborts immediately with clear per-side diagnostics if a key, model, or URL is broken instead of wasting hundreds of requests.

## Three-Stage Roadmap

- **Stage 1 — Authenticity Verification (Available now)**: Verify genuine vs fake/spoofed via **Live Official Key A/B Duel** or against an enrolled reference profile.
- **Stage 2 — Family Attribution (Available now)**: Rank the most likely backend family (`DeepSeek`, `Qwen`, `Kimi`, `GLM`, `Doubao`, `OpenAI`, `Claude`, `Gemini`, `Grok`, etc.) using posterior probability fusion.
- **Stage 3 — Exact Model ID Identification (Available now, scales with registry)**: Match against enrolled version-specific fingerprints to pinpoint exact model IDs.

## Quick Start

### Option A: One-click Web UI (macOS, no terminal experience needed)
Double-click `start_mac.command`. Your browser opens `http://127.0.0.1:8765` automatically.

Click one of the **Demo Simulation** buttons right at the top to inspect a full 5-layer forensic report in 1 second without entering any API key.

### Option B: CLI / Developers
```bash
uv sync --extra dev

# Instant offline simulations (no API key required)
uv run modelprint demo --scenario gpt_as_deepseek
uv run modelprint demo --scenario claude_as_kimi
uv run modelprint demo --scenario partial_spoof_25pct
uv run modelprint demo --scenario genuine_gpt

# Launch local Web UI
uv run modelprint web

# Live dual-blind verification against your official API key
uv run modelprint verify \
  --base-url https://api.suspected-relay.com/v1 \
  --api-key YOUR_RELAY_KEY \
  --model gpt-4o \
  --official-provider openai \
  --official-key YOUR_OPENAI_KEY \
  --depth quick \
  --md-out report.md

# Enroll an official model fingerprint locally (saved to ~/.modelprint/fingerprints/)
uv run modelprint enroll --provider openai --model gpt-4o --depth standard
```

## Privacy & Security Guarantees

- The Web UI binds exclusively to `127.0.0.1`.
- Official API keys saved via the UI are stored locally at `~/.modelprint/keys.json` with `0600` permissions.
- **Fingerprint JSON files and exported reports never contain API keys** (enforced by schema serialization and write-time secret assertions).
- Synthetic Demo Mode data is ephemeral and **never** written into `fingerprints/official/`.

## Academic Foundations & Technical Positioning

### Black-Box Verification (ModelPrint) vs Zero-Knowledge Proof (`FlashProve`)

| Dimension | **ModelPrint** (Black-Box Forensics) | **`anthropics/FlashProve`** (zkML Research Prototype) |
|---|---|---|
| **Approach** | 5-layer statistical & behavioral auditing | Cryptographic zero-knowledge proofs of inference |
| **Provider cooperation** | **Zero** — works on any opaque relay API today | **Required** — server must generate a proof per batch |
| **Compute cost** | Light (local CPU, seconds to minutes) | Heavy (GPU proving + large precomputed keys) |
| **Current status** | Ready to audit real APIs right now | Unmaintained research prototype; not deployed in commercial APIs |

### References

- **Real Money, Fake Models: Deceptive Model Claims in Shadow APIs** — Zhang et al., *ACM CCS 2026* ([arXiv:2603.01919](https://arxiv.org/abs/2603.01919)). Empirical audit showing up to 47.21% performance divergence and 45.83% fingerprint failures across shadow APIs.
- **API-TAIL: Detecting Model Substitution in LLM APIs through Temperature-Aligned Likelihood Tails** — Mei et al., 2026 ([arXiv:2610.36801](https://arxiv.org/abs/2610.36801)). Basis for ModelPrint's Layer 5 temperature-aligned surprisal tail audit detecting partial/probabilistic substitution.
- **One Token Is Enough: Fingerprinting and Verifying Large Language Models from Single-Token Output Distributions** — Bruckner, 2026. Basis for Layer 1 single-token JSD probing.
- **FlashProve** — Anthropic Frontier Red Team ([github.com/anthropics/FlashProve](https://github.com/anthropics/FlashProve)). Complementary cryptographic path toward provider-side verifiable inference.

## License

MIT — see [LICENSE](LICENSE).
