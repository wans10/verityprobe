# VerityProbe 0.6.5

- Preserve a key entered before the API address is filled, while clearing it when an existing target host changes.
- Explain why the public visitor workbench exposes the standard depth only.

# VerityProbe 0.6.4

- Pace visitor requests at one job and 1.1 seconds between requests to reduce upstream rate-limit failures.
- Explain that a rate-limited job stops subsequent requests and that sent requests may still be billed.

# VerityProbe 0.6.3

- Allow the configured public relay presets in the visitor workbench. Official provider domains and the site’s own domain remain blocked.

# VerityProbe 0.6.2

- 标准档 GPT 和 Gemini 核验遇到推理设置差异时，可用同一批回答的前后两个时段复核。只有两段短答都明显偏离全部 12 份签名参考，且回执、计量和稳定性等检查通过，才会提示复测。不会追加请求或指定替代型号。
- 访客工作台显示复测依据。每项仍最多 204 次请求，贡献摘要的字段和保留期限不变。请使用同版本的镜像和 Compose，升级前保留原数据挂载并移除旧源码挂载。
- 新增[隔离网关演练](benchmarks/relay_lab.md)，使用合成回答分别检查正常转发、跨厂商替换、降级和版本变化。V3 签名库保持不变。

## English

A standard GPT or Gemini scan can now recommend a retest when both halves of one batch differ from all 12 signed references and the receipt, metering and stability checks pass. This adds no calls and does not identify the upstream model. The visitor workbench explains the recommendation. Its request limit, opt-in contribution fields and retention period are unchanged. Use the matching visitor image and Compose file. The offline relay lab uses synthetic replies.

# VerityProbe 0.6.1

- 修复 v0.6.0 访客镜像缺少四个运行模块、Compose 缺少必要配置的问题。新版可独立运行，默认只绑定回环地址。首次安装和升级请阅读[访客站部署说明](deploy/visitor/README.md)。
- 新增无源码挂载的断网容器测试，覆盖全新安装、重建、私有卷读写和过期清理。原有单管理员部署保持独立。
- 更正中英文首页的在线入口和计费提示。核验算法和 12 份 V3 签名参考保持不变。

## English

The standalone visitor image now includes all four missing modules. Its Compose file supplies a private data volume and requires the site hostname and public IPs. CI checks a fresh install and recreation offline without host source mounts. The hosted workbench makes real, potentially billable requests after confirmation. Detection rules and V3 references are unchanged.

# VerityProbe 0.6.0

## 本版变化

- 新增可公开部署的第三方模型核验工作台，支持单项核验、同址多模型和多址同模型。
- 支持 OpenAI Responses、OpenAI Chat Completions、Anthropic Messages 和 Gemini generateContent 四种协议。
- 支持访客自定义第三方 HTTPS 地址，拒绝本机、内网、官方直连域名和重定向目标。
- API Key 在浏览器中加密，服务端只在内存中解密。访客可选择是否贡献匿名摘要，贡献记录最多保留 90 天。
- 正式访客工作台源码位于 `deploy/visitor`，包含独立测试和部署说明。

## English

- Adds a public third-party verification workbench with single-target, same-origin multi-model, and multi-origin same-model modes.
- Supports OpenAI Responses, OpenAI Chat Completions, Anthropic Messages, and Gemini generateContent.
- Accepts custom public HTTPS origins while rejecting private, local, official-provider, and redirect targets.
- Encrypts API keys in the browser and keeps optional aggregate contributions for up to 90 days.

# VerityProbe 0.5.0

## 从 0.4.1 升级

- 工作台支持一键配置直接替换核验。标准档指纹库匹配所有目标后，可按 V3 参考调整协议和推理设置。保留地址、别名与密钥。应用设置不会启动任务。点击开始后，长题上限为 1,024 Token，可能增加用量。
- 指纹库新增离线自检。网页点击「指纹库自检」，或运行 `verityprobe audit-library --json`。模拟隐藏正确型号和家族，查看库内混淆风险。证据不足与误认分开统计。自检不调用模型。
- 过滤带有明确拒答、错误、中断或安全过滤标记的回复。排除无效文本，报告缺答原因和可取得的用量。直接核验可解释去掉两题后最近参考为何不稳定。
- 双轮复核会核对两轮回执。可选 `--review-one-missing` 仅适用于一次符合条件的多词回答，不能用它确认换模。须同时启用 `--repeat-check`，每个目标仍可能追加最多 193 次收费请求。
- 内置 12 份 V3 签名指纹保持不变。管理员可另配五款私有对照，安装包不包含私有样本。Gemini 拆分实验只用于离线研究。换模告警描述样本差异，无法单独证明真实型号或平台意图。

## Changes since 0.4.1

- Configure the V3 direct check for single targets, multiple models or multiple endpoints. Applying settings sends no requests. Starting a check can increase usage.
- Run the offline library audit in the browser or with `verityprobe audit-library --json`. It checks confusion when a model or an entire family is missing.
- Exclude malformed or interrupted replies, explain missing answers and report unstable retest comparisons. Repeat checks require distinct receipts. The optional one-missing-answer review can only suggest a retest. Repeat checks may add up to 193 billable requests per target.
- The same twelve V3 references ship with the app. Private controls stay outside the distribution. The Gemini split experiment is offline only. An alert cannot prove the upstream model or intent.

# VerityProbe 0.4.1

## 从 0.3.1 升级

- 标准档现在会复查同厂商直接替换的迹象。逐题剔除后，若差异仍然指向同一份参考，报告会说明判断依据。筛查沿用已采集的回答。
- 在工作台或 CLI 选择「直接替换核验」即可按 V3 签名基准对齐短答参数，复查 180 条短答。每个目标计划 203 次探针，预检和重试另计。此选项提高部分题目的输出上限，可能增加费用。
- 新增实验性「双轮复核」，默认关闭。标准档 GPT 或 Gemini 核验遇到推理设置不一致，且短答和分词计数都明显偏离时，才可能对同一目标追加最多 193 次收费请求。该选项与「直接替换核验」「按签名基准发送请求」互斥。
- 两轮都满足条件时，报告可提示疑似换模。设置不一致时，相似度和实际型号仍留空。证据不足时保留原结论。协议转换、系统提示词和计量方式也可能造成偏移。详见[判定条件和局限](benchmarks/answer_review.md)。
- 修复触发强制停止后，同组排队请求仍可能发出的问题。双端实时对照会同时停发两端的排队请求，已发送的请求仍可能计费。
- 内置 12 份 V3 签名参考，无需另行采集。安装包不包含管理员的私有对照。升级前请等待当前任务完成并备份数据。源码版运行 `uv sync --locked`，容器部署请参阅[部署说明](DEPLOYMENT_ZH.md)。

## Changes since 0.3.1

Standard registry scans now check for direct substitutions within a provider. The optional `--direct-check` preset aligns short-answer settings, reuses 180 replies for a second analysis and raises some output limits. A hard stop cancels queued probes across both ends of a live comparison. Requests already in flight may still incur charges.

The experimental `--repeat-check` option is off by default. For eligible GPT and Gemini scans with incompatible reasoning settings, it can add up to 193 billable requests per target. Choose it separately from `--direct-check` and `--match-settings`. Repeated shifts may warrant a warning. They cannot establish the underlying model or intent. The twelve signed V3 profiles are unchanged.

# VerityProbe 0.3.1

- 工作台支持自定义地址、两个可选预设和按厂商分组的型号菜单。地址默认留空，可以手动指定模型别名、对照 ID 和协议。切换地址的来源或官方厂商时会清除相应密钥。
- 修复同一地址混用 OpenAI、Claude 和 Gemini 时出现的重复版本路径。多址同模型核验会在启动前拦截指向同一网关的重复地址。
- 本次保留原有的 V3 签名基准、识别规则和采样预算。升级前请等运行中的任务结束。源码版更新后运行 `uv sync --locked`，Wheel 用户可运行 `python -m pip install ./verityprobe-0.3.1-py3-none-any.whl`。

Version 0.3.1 adds optional presets and grouped model menus while retaining free-form IDs. Switching destinations clears the associated credential. Mixed-protocol batches now replace pasted API suffixes and reject duplicate relay addresses before starting work. The V3 references, scoring rules and sampling budgets are unchanged.

# VerityProbe 0.3.0

[中文说明](README_ZH.md) · [English guide](README.md) · [单用户服务器部署](DEPLOYMENT_ZH.md)

## 本版变化

- 内置 V3 签名库，覆盖 OpenAI、Claude 和 Gemini 各四款型号。只需待测接口的密钥即可与内置统计核验。正式结论仅适用于本次样本。
- 增加跨厂商偏移、同厂商降级及相近版本的复核说明。多项复核共用同批回答，不将建议复测计为检出。缺少旧版本的独立基准时，无法确认具体版本互换。
- 可选的限定型号对照和用量复核有独立的适用条件。部分实验需要用户自行提供校准数据。真实核验和可选追加请求可能产生 API 费用。
- 修复 Docker 构建时漏掉 V3 文件的问题。容器可在断网状态下读取 12 份基准，并依次回退到 V2、V1。
- 离线探针实验默认分组出题，无效的对照组会提前停止。数字环只做一轮更新。实验没有接入正式判定，不改变标准核验的请求数。运行 `verityprobe probe-lab --stops` 查看模拟效果。

## 安装与升级

- 初次使用可解压 ZIP，按[快速开始](README_ZH.md#快速开始)启动。macOS 安装 uv 后可双击 `start_mac.command`。仅为 Python 环境安装时，可在虚拟环境运行 `python -m pip install ./verityprobe-0.3.0-py3-none-any.whl`。
- 已安装 0.2.0 的用户请先等待运行中的任务结束，备份本地数据或 Docker 数据卷。源码版更新后执行 `uv sync --locked`。Docker 版保留原 Compose 项目名、环境设置和数据卷，使用 `docker compose up -d --build --wait` 重建。
- `verityprobe --version` 显示程序版本。`verityprobe library status` 显示当前基准库。曾主动回退的实例会保留所选版本，`verityprobe library unpin` 可恢复本机最新可用版本并保持自动更新暂停。已保存的个人指纹与分发库独立。
- 首次打开界面默认在后台检查签名库更新。设置 `VERITYPROBE_OFFLINE=1` 可关闭更新联网。选择模拟演示无需模型密钥。

## Release notes

VerityProbe 0.3.0 ships twelve signed V3 references, expanded provider and same-family checks, and clearer reasons for a retest. A warning concerns the sampled responses. It cannot establish underlying weights or distinguish a version for which no independent reference exists.

The Docker build includes all three signed snapshots. Existing rollback pins are preserved. Back up local data or the persistent volume before upgrading. Keep the Compose project name and run `docker compose up -d --build --wait`. Check the application with `verityprobe --version` and the active references with `verityprobe library status`.

Run `verityprobe probe-lab --stops` for an offline demonstration of early stopping. The one-round ring exercise and staged trials remain experimental. They do not affect regular scans or initiate paid calls.
