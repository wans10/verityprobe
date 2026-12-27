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
