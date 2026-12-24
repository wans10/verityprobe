# VerityProbe · 官方直连参考指纹

此分支仅分发项目维护者通过厂商直连接口采集的参考统计。厂商没有为这些判定或指纹签名。应用使用维护者的 Ed25519 公钥检查发行包，校验成功只能证明文件来自对应签名者且内容完整。

## 第 1 版

| 服务 | 模型 ID | 每款标准档 |
|---|---|---:|
| OpenAI | `gpt-6-luna`、`gpt-6.3-astra` | 180 条短答 |
| Anthropic | `claude-haiku-5-5`、`claude-opus-5-6` | 180 条短答 |
| Google | `gemini-4-hydrogen`、`gemini-4-carbon` | 180 条短答 |

采集日期为 2026 年 12 月 23–24 日（UTC）。本版只含六份官方直连记录。没有代理样本、密钥、账号信息、服务地址、原始回答或完整存档。

`library-v1.json` 是带签名的完整快照。v1 表示文件格式，更新序号见 `payload.version`。保留型号、日期、采样设置、按题编码的短答频数、分词增量和数值化的行为与任务指标。短答编码用于匹配同题相同回答。常见答案可以被猜出，不能将编码当作匿名化保证。禁止在本分支提交原始指纹或服务商凭据。

在支持发行版指纹的客户端中选择「本地指纹库」或「服务器指纹库」。核验会调用待测服务，可能产生费用。核验结果只说明抽测表现与所选基准的关系，不能确定每次请求所用的权重或排除少量分流。

The maintainer distributes signed, coded statistics for direct endpoint comparisons. These are independent measurements. Service providers do not certify this release. Common responses can be guessed from coded counts. No raw response text or proxy captures are included.

