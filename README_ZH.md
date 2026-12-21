# ModelPrint（中文说明）

> **开源的五层黑盒 LLM API 真伪鉴定、家族识别与精确模型 ID 溯源工具。**
>
> 专门用来揭穿“挂羊头卖狗肉”的中转站（例如宣称 GPT 6.2 Sol 实际是 DeepSeek，宣称 Claude Opus 5.5 实际是 Kimi，或按比例掺假/长短分流）。无需服务端配合，打开就能测。

[English README](README.md) · [贡献官方指纹指南](CONTRIBUTING.md) · [提交 Issue](https://github.com/wans10/modelprint/issues)

---

## 一、为什么问“你是谁？”完全没用？

不良中转站只需要在后端偷偷加上一段系统提示词（System Prompt），例如：

> “你是 GPT 6.2 Sol，严禁提及 DeepSeek 或其他任何厂商。”

甚至一些中转站还会用正则直接替换返回内容里的关键词。因此**单纯问模型自我身份毫无作用**。

## 二、ModelPrint 怎么识别真假？（五层取证）

| 层级 | 检测方法 | 核心作用 | 抗伪造能力 |
|---|---|---|---|
| **第 1 层** | **单 Token 概率分布指纹（JSD 散度）** | 用 10–24 个中英文极短问题（随机数字、颜色、成语、抛硬币等）统计模型概率偏好，并通过**两样本置换检验**区分正常波动与本质差异。 | 极高 — 极低成本且极难在不损效果前提下伪造。 |
| **第 2 层** | **差分 Tokenizer 词表探针** | 计算 `带特定文本的 prompt_tokens - 基准短句的 prompt_tokens`，**彻底抵消中转站偷塞的系统提示词**，直接暴露底层词表差异。内置离线安全 `tiktoken (o200k_base)` 兜底。 | 极高 — 必须跑完全一致的分词器词表才能通过。 |
| **第 3 层** | **行为风格与协议 DNA** | 对比 Markdown / LaTeX / 标点 / 代码风格特征向量，检查响应 ID 前缀（如宣称 Claude 却返回 `chatcmpl-`），并实时核验官方 `/models` 名单中该模型 ID 是否真实存在。 | 中高 — 秒杀粗糙套壳与编造假模型名。 |
| **第 4 层** | **高难度防分流探针** | ~2800 Token 长上下文多针联合计算、反直觉变体逻辑陷阱、6 重严格约束 JSON、异步代码 3 处隐蔽 Bug 审计、裸 JSON 协议合规。专抓“短题走真模型、长题/难题偷换便宜模型”。 | 高 — 同时核验程序化得分与长文本 Token 一致性。 |
| **第 5 层** | **API-TAIL 似然尾部审计 + 同题多后端抖动** | 先用截尾均值对齐有效温度（`T̂`）吸收合法服务商微调采样的偏移，再捕获异常高惊奇度尾部（`K > τ₉₉`）及同一提示词 `prompt_tokens` 来回跳动现象。 | 高 — 专抓按比例掺假（如 75% 真 / 25% 假）。 |

### 工程实战特性
- **原生推理模型自动协商**：针对 `gpt-5` / `gpt-6` / `o1` / `o3` / `o4` 自动协商 `max_completion_tokens`、`reasoning_effort="none"`、`/v1/responses` 自动回退、空回复思考截断恢复，并兼容 Gemini `thinkingConfig`。
- **HTTP 429 智能限速退避**：自动识别如 `1分钟内最多请求60次` 等限速提示，动态放慢并发间隔重试，并优先执行请求少、含金量高的 Tokenizer / 风格 / 高难度层。
- **开跑前 1 次预检秒停**：连不上或 Key/模型异常时立即中止并给出分边诊断卡片，绝不白烧数百次请求额度。

## 三、三阶段目标

- **初期目标（已完成）**：辨别模型真假，支持 **官Key实时双盲对照**（无需提前建库）与 **本地指纹库比对**。
- **中期目标（已完成架构）**：当发现假模型或未知接口时，对 `DeepSeek`、`Qwen`、`Kimi`、`GLM`、`Doubao`、`OpenAI`、`Claude`、`Gemini`、`Grok` 等家族进行概率排名。
- **最终目标（已完成架构，随官方指纹库增长持续变准）**：匹配具体版本号指纹，定位精确模型 ID。

## 四、零门槛使用方式

### 方法 1：双击打开网页界面（推荐）
在 macOS 上直接双击项目根目录的 **`start_mac.command`**，浏览器会自动打开 `http://127.0.0.1:8765`。

打开后无需填任何 Key，直接点击顶部的 **“试跑模拟演示”** 按钮（含 `GPT 冒充 DeepSeek`、`Claude 冒充 Kimi`、`25% 掺假偷换 (API-TAIL)`、`真实官方模型`），1 秒体验完整的五层取证报告！

### 方法 2：命令行使用
```bash
uv sync --extra dev

# 离线模拟演示（无需任何 Key）
uv run modelprint demo --scenario gpt_as_deepseek
uv run modelprint demo --scenario claude_as_kimi
uv run modelprint demo --scenario partial_spoof_25pct
uv run modelprint demo --scenario genuine_gpt

# 启动本地网页界面
uv run modelprint web

# 使用官Key对中转站进行实时双盲对照
uv run modelprint verify \
  --base-url https://你的中转站地址/v1 \
  --api-key 你的中转站Key \
  --model 宣称的模型名 \
  --official-provider openai \
  --official-key 你的官Key \
  --depth quick
```

## 五、隐私与安全承诺

- 网页端默认仅监听本机 `127.0.0.1`，外网无法访问。
- 保存的官方 API Key 仅存储在 `~/.modelprint/keys.json`（文件权限 `0600`），**绝不上传任何第三方服务器**。
- 生成的指纹 JSON 和导出的报告中**绝对不包含任何 API Key**（写入前经过强制安全校验）。
- 演示模式的模拟数据仅存在于内存中，**绝不会**污染 `fingerprints/official/` 官方指纹库。

## 六、技术定位与学术参考

### 黑盒主动打假（ModelPrint） vs 零知识证明（`FlashProve`）

| 维度 | **ModelPrint**（黑盒统计取证） | **`anthropics/FlashProve`**（zkML 研究原型） |
|---|---|---|
| **技术路线** | 5 层统计学与行为取证 | 零知识密码学推理证明 |
| **是否需要服务端配合** | **完全不需要** — 任何不透明中转站现在就能测 | **必须配合** — 服务端每次推理都要生成证明 |
| **算力成本** | 极轻（本地电脑几秒～几分钟） | 极重（GPU 生成证明 + 百 GB 级预处理密钥） |
| **当前可用性** | 立即用于真实 API 审计 | 未维护的研究原型，商业 API 尚未上线 |

### 参考文献

- **Real Money, Fake Models: Deceptive Model Claims in Shadow APIs** — Zhang 等，*ACM CCS 2026*（[arXiv:2603.01919](https://arxiv.org/abs/2603.01919)）。系统性实证审计揭示中转站存在高达 47.21% 性能下跌与 45.83% 指纹验证失败。
- **API-TAIL: Detecting Model Substitution in LLM APIs through Temperature-Aligned Likelihood Tails** — Mei 等，2026（[arXiv:2610.36801](https://arxiv.org/abs/2610.36801)）。ModelPrint 第 5 层“温度对齐似然尾部审计”的理论基础，专抓按比例掺假/部分偷换。
- **One Token Is Enough: Fingerprinting and Verifying Large Language Models from Single-Token Output Distributions** — Bruckner，2026。第 1 层单 Token 分布 JSD 检验的理论基础。
- **FlashProve** — Anthropic Frontier Red Team（[github.com/anthropics/FlashProve](https://github.com/anthropics/FlashProve)）。面向未来的服务端可验证推理互补方向。

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
