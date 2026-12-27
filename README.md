# VerityProbe · 官方直连参考指纹

## V3 · 2026 年 12 月 27 日

V3 提供 12 款模型的标准档参考。每款包含 18 道短答题，每题采样 10 次。新增的 6 份来自 2026 年 12 月 26 日（UTC）的官方直连采集，原 V2 的 6 份内容保持不变。

| 服务 | V3 新增 | 延续自 V2 |
|---|---|---|
| OpenAI | `gpt-6.2-sol`、`gpt-6.1-terra` | `gpt-6.3-astra`、`gpt-6-luna` |
| Anthropic | `claude-fable-5-2`、`claude-sonnet-5-6` | `claude-opus-5-6`、`claude-haiku-5-5` |
| Google | `gemini-4-neon`、`gemini-helium` | `gemini-4-carbon`、`gemini-4-hydrogen` |

### 如何使用

- **新版客户端**使用 [library-expanded-v1.json](library-expanded-v1.json)。需要支持 12 款参考的版本，例如 `0.3.0.dev16`。启动后运行 `verityprobe library status`，确认当前 `version` 为 3、`count` 为 12。已经回退的用户可以运行 `verityprobe library unpin` 恢复本地最新版本，自动更新仍保持暂停。
- **旧版客户端**继续使用 [library-v1.json](library-v1.json) 的 V2 六款参考。旧版的 `library update` 只更新兼容的指纹文件。进入 V3 需先升级客户端。本分支只提供数据和说明。
- 选择标准档指纹库核验，只需要待测端的密钥。OpenAI 使用 Responses，Claude 使用 Messages，Gemini 使用原生 generateContent。勾选按签名设置发送请求时，新增六款的短答和分词题输出上限为 256 Token，长题为 1,024 Token。调用待测端可能产生费用。

两个文件名中的 `v1` 都表示文件格式。实际版本见签名内容中的 `payload.version`。V3 文件的 SHA-256 为 `95be4136a08f5f447658a1e9b2c08ff8fbf84f2126ab4c6061297e4614e17e55`。

维护者使用 Ed25519 签名，客户端验证来源与完整性。模型厂商没有为鉴定结论背书。统计包含按题编码的短答频数、分词计数、采样设置及行为题和难题指标，常见短答可能被猜出。发行文件不包括原始回答、密钥、服务地址、代理样本、独立验证样本或私有存档。

“疑似换模”表示抽测行为明显偏离基准，不能确定真实型号。即使未见差异，也不能证明每次请求的去向。遇到异常请先核对协议、版本、参数和缓存，再用新样本复测。

## Signed reference library · release 3

The [expanded feed](library-expanded-v1.json) adds six direct-provider references to the unchanged V2 set. Clients with twelve-model support use this feed. Check `verityprobe library status` for version 3 and 12 references. Older clients retain the [six-model feed](library-v1.json) and need a client upgrade to use V3. This branch distributes data only.

Both feeds use format 1. The signed payload carries the release number. Each model has 180 short answers represented by coded frequencies. Common answers may be guessed. The files exclude raw replies, credentials, endpoints, proxy samples and validation samples. A maintainer signature authenticates the data. Providers do not certify the findings. Differences warrant a fresh comparison. A matching sample cannot establish model identity or rule out routing changes.
