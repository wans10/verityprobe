# VerityProbe

用可信直连接口核验中转站的模型声明，再与本地指纹库比较，寻找候选家族和模型 ID。

[English](README.md) · [离线评测与复现](benchmarks/README.md) · [贡献指纹](CONTRIBUTING.md) · [反馈问题](https://github.com/wans10/verityprobe/issues)

## 能查到什么

中转站可以修改系统提示词、输出文本、模型名和用量字段。问“你是谁”只能得到一段自我介绍。VerityProbe 让两端重复回答相同问题，比较回答分布和其他可观察信号。它能发现与参考服务不一致的现象，**无法单凭黑盒输出证明某次请求调用了哪一份权重**。尤其当服务会识别公开探针、重放结果或按流量分流时，抽测结论只适用于本批请求。

| 阶段 | 可用能力 | 判读边界 |
|---|---|---|
| 1 · 声明核验 | 与官方直连实时 A/B 对照，或使用同 ID 的本地基准 | 报告未检出明显差异、建议复测、疑似换模或证据不足。模型列表缺项、别名和 ID 前缀只作提示。 |
| 2 · 家族候选 | 比较已录入的 Qwen、Kimi、GLM、Doubao、DeepSeek、OpenAI、Anthropic 等 | 至少需要两个可比较家族。样本不足、候选过近或同题计数不稳定时保留未知。 |
| 3 · ID 候选 | 比较同族不同版本 | 至少需要两个同族 ID 和足够的区分证据。真实版本缺失时仍可能误认近邻。部署名、滚动别名和快照 ID 不一定一一对应。 |

仓库没有预装这些厂商的官方指纹。**实测核验可以直接使用两把独立的 Key**。想做溯源，请先用可信直连端点采集参考。模拟数据不会混入真实参考库。

## 快速开始

需要 Python 3.11 或更高版本。可在项目根目录启动本地界面，macOS 也可双击 `start_mac.command`。

```bash
uv sync --extra dev
uv run verityprobe web
```

默认打开 `http://127.0.0.1:8765`。不填密钥即可试跑四个离线场景。

```bash
uv run verityprobe demo --scenario gpt_as_deepseek
uv run verityprobe demo --scenario claude_as_kimi
uv run verityprobe demo --scenario partial_spoof_25pct
uv run verityprobe demo --scenario genuine_gpt
```

### 实时对照

先通过安全方式设置环境变量 `VERITYPROBE_RELAY_KEY` 和 `OPENAI_API_KEY`，两者分开使用。下面的 `relay-alias` 要换成中转站真正接受的请求名称。即使路由名不同，也能通过 `--official-model` 指定比较对象。

```bash
uv run verityprobe verify \
  --base-url https://relay.example/v1 --model relay-alias \
  --official-provider openai --official-model gpt-6.2-sol \
  --depth quick --md-out report.md --json-out report.json
```

Claude 对照可配置 `ANTHROPIC_API_KEY`，把末两项官方参数换成 `--official-provider anthropic --official-model claude-opus-5-5`。如果中转站本身使用原生 Messages 协议，加 `--provider anthropic`。请确认自己的官方账号能直接调用这个 ID。两端都会做预检，任意一侧失败即返回证据不足。

| 深度 | 短答探针 | 单端探针调用 | A/B 双端合计 |
|---|---:|---:|---:|
| quick | 10 题 × 5 次 | 71 | 142 |
| standard | 18 题 × 10 次 | 203 | 406 |
| deep | 24 题 × 20 次 | 504 | 1,008 |

表中不含预检、模型列表请求、限流重试或参数协商。长上下文、推理和输出也可能产生费用。先快速初筛，再用不同时段、请求长度和有明确版本的独立对照复测。不要用一次异常直接指控服务商。

### 混合路由筛查

实时对照和有同 ID 基准的指纹库核验会自动检查中转端是否出现更多少见回答。即使接口不返回 `usage` 也能运行。有其他家族的可比指纹时，还会检查回答是否向这些家族偏移。标准和深度扫描会比较同一次扫描前后两半的短答。此处复用已有回答，不增加调用。

**标准和深度核验会自动联合检查短答偏移和少见回答**。样本充足时，两项单独都没有报警，合起来也可能提示复测。两项使用同一批回答，不增加请求。快速档跳过联合检查。单靠这项提醒无法确认换模。

不使用指纹库时，新增拆分的公开短答重放中，每档 6,720 次比较。5% 随机分流的报警从 324 次增至 355 次，10% 从 991 次增至 1,078 次。**这两档仍有大多数比较没有报警。** 另两批共 4,000 次未分流完整模拟中，误报从 46 次增至 47 次。[查看联合检查的误报、漏检与复现方法](benchmarks/joint_screen.md)。

**没有历史指纹，想排查逐次随机分流时**，可在标准档实时对照中勾选“实验性集中采样”，或使用 `verify --focused`。每端从 18 题各 10 次改为 12 题各 15 次，首轮两端仍合计 406 次探针。费用还会受实际用量和重试影响。

集中采样默认关闭。加入联合检查前的 10% 随机分流完整模拟中，报警从 76/400 增至 218/400。两批未分流模拟合计误报从 34/4,000 增至 40/4,000。公开题组结果有升有降，缩小题目范围可能漏掉其他差异。[查看对照与漏检案例](benchmarks/focused_sampling.md)。

**怀疑中转站会连续切换一批请求时**，可在标准或深度实时对照中勾选“实验性短时集中检查”，也可以使用 `verify --check-bursts`。默认关闭。它按首轮短答的计划顺序寻找少见回答集中的片段，无需历史指纹，不增加请求。中转端单独触发时建议复测，官方对照触发时返回证据不足。并发、缓存和配置变动可能影响结果。

在公开中英回答上模拟连续替换 9/180 次短答，开启检查后报警从 55/864 增至 139/864。逐题打乱同一批回答后，两种设置均为 55/864。**逐次随机分流仍容易漏检**。[查看短时集中检查与误报对照](benchmarks/README.md#短时集中检查)。

实时对照可勾选“实验性历史指纹加权”，或使用 `verify --use-enrollment`，**默认关闭**。程序优先关注历史上回答稳定、这次却出现陌生回答的题目。报告分别列出中转端和官方对照在同一份历史指纹中未见过的回答次数及有效回答总数。正常波动也会产生新回答，这些次数不能用来推算分流比例。

只使用来源可信、版本和采样设置一致的历史指纹。没有可比记录时，程序自动退回默认检查。此选项不会创建新基准或自动开启收费复测。旧版本和缓存可能增加误报。

在隐藏用量的 400 组标准档完整模拟中，10% 随机分流时默认报警 97 次，使用历史加权后报警 179 次。公开中英短答重放中，历史加权报警 167/864 次。不同测试的效果有差距，未分流时也有误报。[查看模拟与公开数据的对照](benchmarks/joint_screen.md)。

**若已有独立采集、版本一致的可信直连指纹**，可在历史加权下勾选“实验性历史合并检查”，或使用 `verify --pool-history`（已包含历史加权）。默认关闭，仅用于标准或深度实时对照。在本轮已有轻微信号且历史检查通过时，程序会把历史与直连回答合并，单独检查中转端的少见回答。它不会增加请求，单独触发时只建议复测。无法确认指纹来源、版本或缓存状态时，请保持关闭。

沿用上述公开中英题组，10% 随机分流的报警从 167/864 增至 170/864，5% 仅从 63/864 增至 64/864。加入联合检查前的另一批 2,000 组未分流完整模拟中，误报从 14 次增至 16 次。[查看各组结果和历史异常测试](benchmarks/pooled_history.md)。

实时对照可以勾选“边界结果自动复测”，命令行使用 `verify --adaptive`。默认关闭。首轮没有报警、混合路由筛查 p 值在 (0.005, 0.10] 内时，最多选 10 道题，在两端各重新采样 10 次。**每端至多追加 100 次探针，可能产生费用**，预检、协商和重试另计。复测会降低首轮官方常见答案的权重，置换检验只比较两端的新回答。无法比较时返回证据不足。快速档在模拟中仍会漏掉很多部分替换。

复测报警线由首轮筛查结果预先确定。首轮已有异常时不追加复测。真实接口的检出率未知。[查看分档复测的历史对照](benchmarks/README.md#分档复测与替代家族排查)。

筛查报警表示建议复测。温度、系统提示词和缓存也会改变分布。报告不据此指认替代家族或给出替换比例。[查看混合路由对照实验](benchmarks/README.md#混合路由筛查)。

### 采集参考并识别家族

每个厂商使用独立配置的官方密钥。下例中的模型 ID 变量应设置为当前账号可用的版本。也可以在网页的指纹采集页查询。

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

若要区分两个版本，请分别录入它们并保留采集日期。指纹默认写入 `~/.verityprobe/fingerprints/`，同一家族、ID 和深度重新采集会更新本地文件。要保留独立复测样本，可指定 `--save-dir`。重复录入同一 ID 不会为家族增加票数。

### 哪些题更容易区分模型

打开“指纹库与溯源识别”，展开“题目区分力”，或运行 `uv run verityprobe probe-quality`。加 `--json` 可导出统计值。程序只读取已有指纹，不请求模型，也不会替换扫描题目。

先从同一型号的回答里取 7 条，再比较下一条回答来自同型号或其他家族时，出现新答案的概率。比如同型号为 10%，其他家族为 60%，差值为 50 个百分点。若两边几乎每次都说出新答案，这道题的区分力就很低。

每道题至少需要两个家族，每个计入的型号须有至少 8 条有效回答且有效率不低于 80%。快速档单份样本不足。差值只能反映本地库里的差异。在公开回答上，以评分自动选题没有稳定胜过现有集中采样。[查看计算方法和未采用自动换题的原因](benchmarks/probe_quality.md)。

## 结果怎么读

- **短答分布**。比较中英文数字、颜色、词语等规范化答案的平均 Jensen–Shannon 散度（JSD）。每题分别合并两端样本，保持样本量不变，随机置换 999 次。p 值按“至少同样极端的次数加一，再除以 1000”计算，前提是同一题的样本可以交换。p 值很小表示观察到的差异难以仅用抽样波动解释。缓存、模板或采样参数变化也能造成偏移。
- **分词计数**。对比固定外框中加入文本前后的输入 Token 增量，降低固定模板开销的影响。动态模板、相同词表、计费重算和伪造用量都会限制判断。
- **行为与协议**。检查格式、标点、模型回显和当前账号可见的模型列表。客户端兼容层本身也会改变协议外观。
- **长文本与难题**。比较长上下文输入长度、约束遵循和任务得分。先排除截断、能力设置和系统提示差异，再判断分流可能。
- **低频回答**。探索性检查复用短答样本，权重为零，不重复计票。这里没有白盒参考 logits，不能据此推算实际换模比例。

短答按题型校验完整内容。内置题组还要求至少一道共同的整数题或限定选项题在两端各有至少 3 条有效回答。服务状态、排队通知和重复模板不应成为模型指纹。如果旧基准可能包含这些内容，建议重新采集。

读取 JSON 时，只有 `similarity_status` 为 `measured` 才应使用 `composite_similarity`。真实测得的 0 仍是有效值。未发生比较、证据不足或设置不可比时，综合相似度为 `null`，历史记录保留但不绘制趋势点。采样设置冲突标记为 `sampling_mismatch`，缺少可比基准标记为 `no_reference`。

报告中 `verdict` 保留旧版机器码。`VERIFIED_GENUINE` 表示本批未检出明显差异，`FAKE_SPOOFED` 表示有交叉证据的疑似不一致，`SUSPICIOUS_MODIFIED` 表示需复测，`INCONCLUSIVE` 表示证据不足或未进行声明核验。单独运行 `identify` 时读取 `identification.level`、`family` 和 `model_id`。排名只表示相似度。兼容字段 `confidence`、`posterior_prob`、`probability` 和 `estimated_substitution_rate` 都没有校准为真实概率或换模比例。

判读型号时以 `identification` 为准。程序要求候选之间有足够的共同题，首位候选与目标的回答分布平均重合度至少为 50%。默认情况下，若首位与最近同族版本的综合相似度差小于 0.30，最多只给出家族候选。即使排名第一的相似度是 100%，真实版本也可能没有入库。[查看拒绝识别规则、复现方法和漏检案例](benchmarks/open_set.md)。

**实验性逐题复核默认关闭**。只有在确认指纹库包含目标版本、需要进一步区分相近型号时，才建议在溯源页勾选，或给 `identify` 加上 `--recheck-siblings`。仅限标准或深度档，复用本次短答，不增加请求。中英完整题组的正确型号从 47/98 增至 49/98，阿俄从 46/98 增至 47/98。但在真实版本缺席、只剩相近版本的深度模拟中，误认从 69/315 增至 82/315。无法确认库中是否有真实版本时，建议保持关闭。[查看逐题复核实验和误认案例](benchmarks/sibling_recheck.md)。

**公开数据评测**使用 98 个 OpenRouter 请求标签。中英、阿俄完整题组各给出 91 个正确家族候选，默认分别给出 47 和 46 个正确型号。移除正确型号后仍各有 7 和 5 次型号误认。[查看数据与分母](benchmarks/README.md)。

**目标可能未入库时**，程序会检查两端是否有一方缺答明显更多，以及短答分布是否偏移。在 628 次库外查询中，相对上一版，家族误认从 18 次降至 6 次。代价是仅移除正确型号、仍有同族参考时，2,612 次查询中少给出 41 次正确家族判断。若报告提示有效率差距大，请先排查采样失败和拒答，再独立复测。不同拆分复用同一批数据，不能据此估算真实中转站准确率。缺少 `usage` 或样本较少时仍可能漏掉低比例分流。[查看库外误认与缺答对照](benchmarks/family_evidence.md)。

## 隐私与复核

网页默认仅监听本机。主动保存的官方密钥在 `~/.verityprobe/keys.json` 中以明文存储，文件权限为 `0600`。网页报告写入本地历史。报告可能包含服务地址和诊断信息，指纹还可能包含回答片段。分享前请检查。内容校验和可识别文件变化，无法证明采集者身份或来源可信。只使用自己获准调用的接口。

## 研究资料

- [One Token Is Enough，Bruckner](https://arxiv.org/abs/2607.10252) 和 [公开数据](https://doi.org/10.5281/zenodo.21278557)
- [Real Money, Fake Models，Zhang 等](https://arxiv.org/abs/2603.01919)
- [API-TAIL，Mei 等](https://arxiv.org/abs/2610.36801)，作为尾部分析的研究参考
- [OpenAI GPT-6.2 Sol 模型卡](https://developers.openai.com/api/docs/models/gpt-6.2-sol) 和 [Claude 模型概览](https://platform.claude.com/docs/en/about-claude/models/overview)

[MIT License](LICENSE)
