# New API 转发兼容性演练

用项目根目录的 `python -m benchmarks.new_api_smoke` 运行。需要 Docker 和项目的 Python 依赖，首次运行可能下载两个固定摘要的镜像。无需任何真实模型凭据。演练不使用项目的本地 Web 服务。

每个模拟上游型号单独启动 New API v1.0.0-rc.53 容器，数据库只写入临时内存。另一个 Python 容器与它共享没有外部网络的网络命名空间，只通过回环地址提供模拟回答。脚本通过初始化向导创建本次演练专用的管理员、渠道和令牌。每组只有一个上游。关闭请求重试，不发布端口，不挂载本机目录，结束后移除容器。

## 如何读结果

从 `examples/p0-models.json` 读取 12 个重点 ID。每个上游依次接收 12 个声明的请求。每个方向有 13 个带不同标记的短请求，输入计数按固定公式变化，响应文本均为 7。它们不包含真实指纹和付费模型调用。脚本给出按实际上游分组的 JSON，`claim` 是请求中的声明，`summary` 是 13 次的计数。

| 字段 | 含义 |
|---|---|
| `compatible` | 全部 13 次均成功返回，且每次仅转发一次、型号映射正确、提示标记存在、回答正确、输入用量与模拟上游相同的方向数 |
| `upstream` | 首次请求进入模拟上游的协议 |
| `single` / `http_ok` | 只转发一次 / 返回 HTTP 200 的次数 |
| `summary.match` / `summary.prompt` | 模拟端实际收到指定 ID / 保留原提示标记的次数 |
| `summary.valid` / `summary.meter` | 客户端按请求协议读到 7 / 读到原始模拟输入计数的次数 |
| `summary.cap` | 上游输出上限仍为 256 的次数 |
| `summary.low` | 上游明确收到 low 等级的次数，检查 Responses、Chat 和 Gemini 的对应字段 |
| `summary.budget` / `summary.thinking` | 上游有 Gemini 的 thinkingBudget / Claude 的 thinking 或 output_config.effort 字段的次数 |
| `summary.echo_claim` | 响应回显和声明相同的次数，不参与判分 |

OpenAI 声明使用 Responses，Gemini 使用 generateContent，这两种请求显式发送 low。Claude 使用 Messages 且省略推理等级。`low` 字段未传递、换用数值预算或出现其他推理字段时，不能推断上游实际推理程度。这些字段与输出上限单列，不用于改变转发是否成功的统计。

## 本次固定镜像结果

144 个方向的 1,872 次模拟请求全部通过转发检查，全部保留 256 的输出上限。OpenAI 声明转到 Gemini 时，Carbon、Hydrogen、Neon 合计 156 次都保留 low，Helium 的 52 次均未见 low 或 thinkingBudget。Claude 或 Gemini 声明转到 OpenAI 时，模拟上游收到 Chat Completions。分词计数冲突提示不依赖响应中回显的名称。

这里衡量网关在此配置下能否转发。模拟端不执行厂商的参数校验，也不复现拒答、限流、计费、真实模型的行为或其他 New API 部署的自定义逻辑。不能把 144 个兼容方向当作检出的换模案例。
