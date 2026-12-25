# VerityProbe · 官方直连参考指纹

## 第 2 版 · 2026 年 12 月 25 日

本分支只分发维护者通过官方接口采集的签名统计。V2 更新了两个基准。Luna 和 Astra 现在都使用 Responses 协议和 `low` 推理强度。Opus 5.6 完整回答了 6 道行为题。其余 4 份基准与第 1 版一致。

| 服务 | 模型 ID | 每款标准档 |
|---|---|---:|
| OpenAI | `gpt-6-luna`、`gpt-6.3-astra` | 180 条短答 |
| Anthropic | `claude-haiku-5-5`、`claude-opus-5-6` | 180 条短答 |
| Google | `gemini-4-hydrogen`、`gemini-4-carbon` | 180 条短答 |

采集日期为 2026 年 12 月 23–25 日（UTC）。包含按题编码的短答频数、分词增量、采样设置及行为题和难题指标。常见短答可能被猜出。没有原始回答、账号信息、服务地址、密钥、代理样本或独立验证样本。

`library-v1.json` 中的 v1 表示文件格式。实际发行序号为 `payload.version = 2`。客户端用项目维护者的 Ed25519 公钥验签。签名证明来源与完整性，厂商没有为检测结论背书。

VerityProbe 0.2.0 已内置本版。支持自动更新的客户端可在「指纹库」检查版本，或使用 `verityprobe library update`。核验只需待测端的密钥。调用待测模型可能产生费用。结果只反映抽测样本与参考统计的关系，无法证明模型权重或排除低比例分流。

## Signed reference library · release 2

Luna and Astra now use the same low reasoning effort. The Opus reference has six complete behavior replies. Four other references are unchanged. The filename identifies the format. Clients read the release number from the signed payload. These are independent measurements from direct provider endpoints. The coded counts may reveal common answers. No raw response text, proxy samples or validation samples are distributed.
