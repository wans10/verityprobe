# VerityProbe 单用户部署

如需开放第三方自助核验，请使用[独立访客镜像及部署说明](deploy/visitor/README.md)。本页的默认容器只供管理员使用。

已有 Python 环境并只在自己的电脑使用时，运行 `uv run verityprobe web`。macOS 也可双击 `start_mac.command`。本地模式默认只监听回环地址，保留原有数据目录和密钥管理。网页不会自动连接 GitHub 上的私有指纹库。

需要在自己的 Linux 服务器、NAS 或电脑上用 Docker 运行时，使用下面的单用户方案。它通过浏览器内置登录框保护页面。每个实例只有一个管理员，能读写该实例所有指纹、历史及配置好的服务商额度。请勿把账号共享给其他人。

## 1. 启动

在包含 `compose.yaml` 的项目目录执行。需要 Docker Engine 或 Docker Desktop 以及支持 `--wait` 的 Compose 插件。首次构建会下载基础镜像及锁定依赖，不调用模型。之后可重用本地构建缓存。

```sh
docker compose up -d --build --wait
docker compose ps
```

macOS 可以双击 `start_docker.command`，Linux 可使用 `sh start_docker.command`。只想查看模拟结果时无需模型密钥。要测试真实中转站，先在项目根目录的 `.env` 中添加允许的中转域名。已有文件请保留原内容。以下示例允许 LLM Hub，端口可修改。

```dotenv
VERITYPROBE_PORT=8765
VERITYPROBE_RELAY_HOSTS=api.llmhub.com.cn
```

只填写确切的 DNS 名称。多个域名用英文逗号分隔，不填协议、通配符、路径或端口。修改后重新运行 `docker compose up -d --wait`。服务器默认只放行项目预设的官方域名，额外中转域名由管理员指定。网页里的待测地址填写完整的 HTTPS 基础地址，例如 `https://api.llmhub.com.cn`。地址不能携带账号、查询参数或片段。

## 2. 登录与远程访问

本机浏览器打开 `http://127.0.0.1:8765`，用户名为 `admin`。首次启动自动生成独立随机密码，用下面的命令在私人终端查看。不要把输出粘贴到聊天、日志或工单。

```sh
docker compose exec verityprobe cat /home/verityprobe/.verityprobe/web-password
```

如果 VerityProbe 在远程服务器，在自己电脑的终端运行下列命令，将 `user@server` 换成自己的 SSH 登录地址。保持这个终端打开，在本机浏览器访问 `http://127.0.0.1:18765`。若已更改服务器端口，相应调整第二个端口号。

```sh
ssh -N -L 127.0.0.1:18765:127.0.0.1:8765 user@server
```

Compose 只将服务映射到主机 `127.0.0.1`。无需在防火墙或云安全组放行 8765。登录使用 HTTP Basic，访问内容和凭据需要 SSH 隧道保护。不要把容器端口直接暴露到公网、局域网或不可信的共用网络。退出时关闭私密浏览窗口，避免浏览器继续复用凭据。未登录可读的 `GET /api/health` 仅返回状态和版本。

## 3. 服务商凭据与数据

- 服务器模式禁用网页保存密钥，不读取项目 `.env` 或 `keys.json` 内的官方密钥。网页输入仍会经过此服务器。单次采集可临时填写官方密钥，实时对照可手填对应厂商密钥。不要把官方 Key 填进待测密钥框。
- 批量采集需要管理员提供相应的服务器密钥。可通过服务商原变量名加 `_FILE` 指定只读文件。下面是可选的 `compose.override.yaml` 示例。先自行准备仅包含一把密钥的服务器文件，再按需引用。文件须允许容器内 UID 10001 读取，请勿使用全员可读权限或提交文件。容器环境中若显式设置同名原变量，其值优先。
- 如要在多台设备间固定登录密码，可用相同方式挂载 `VERITYPROBE_PASSWORD_FILE`，要求 20–256 个非空格可打印 ASCII 字符。修改后重建容器。此时使用挂载的密码，不读取自动生成的密码。

```yaml
services:
  verityprobe:
    environment:
      OPENAI_API_KEY_FILE: /run/secrets/openai_key
    secrets:
      - openai_key
secrets:
  openai_key:
    file: ./secrets/openai_key
```

- 登录密码、历史、指纹、版本及批量采集检查点保存在独立命名卷 `data` 中，不挂载本机 `~/.verityprobe`。按敏感数据保护卷及备份，内容没有额外加密。更新前保留备份和原 Compose 项目名称。单次任务和批量核验队列在内存中，重启不会自动重发。请等付费任务完成后再更新。
- 普通停止运行 `docker compose stop`，再次启动用 `docker compose start`。`docker compose down` 保留命名卷，**不要附带删除卷的参数**。更新代码后使用 `docker compose up -d --build --wait`。
- 服务器单项核验、批量核验、溯源、单次采集共用 4 个执行位，最多 20 个排队或执行中的目标。批量指纹采集另有独立的预算、确认和恢复流程。每分钟限制 60 次写操作和 30 次失败认证，过量返回 429。不要把这些限制当作账单上限。
- 模型请求客户端禁止重定向和系统代理，仅允许已批准的 HTTPS 443 域名。拒绝非公网解析结果，按域名独立连接，并使用原域名验证 TLS。访问内网测试服务或需要自定义网络配置时使用可信的本地模式。
- 服务使用单进程。不要同时运行共享一个数据卷的多个实例。当前没有多用户隔离、后台永久队列或公网站点的 TLS 终止。

## 4. 更新指纹库

镜像内置维护者签名的官方直连统计。启用指纹库模式只需要待测凭据。容器的更新缓存和选择保存在命名卷中的 `library.sqlite3`，与个人指纹隔离。首次启动会从 `raw.githubusercontent.com` 的 `wans10/verityprobe` 仓库 `fingerprints` 分支获取 `library-expanded-v1.json`。服务每小时检查是否到期，间隔至少 24 小时。更新只下载签名数据，限制 2 MiB，禁止重定向。即使服务器不能访问 GitHub，已有基准仍可使用。

0.6.1 镜像离线内置 V3 的 12 份基准，可依次回退到 V2 和 V1，各有 6 份。曾主动回退的实例会保留固定版本。旧客户端可继续使用 `library-v1.json`。文件名中的 v1 表示文件格式，版本以 `payload.version` 和界面显示为准。第 2 版已补齐 Opus 5.6 的 6 道行为题，并统一 Luna 与 Astra 的推理设置。第 1 版的 Opus 5.6 仅用于筛查差异。新签名包必须逐题记录状态，至少完整回答 3 道行为题和 2 道难题。任一型号未通过时，客户端会拒绝整包并继续使用原有版本。V3 新增六款的行为题、难题以及原生 Claude Messages 的 Opus 5.6 行为题每题输出上限为 1,024 Token，调用费用可能增加。

希望禁止更新请求时，在 Compose 的 `.env` 中设置 `VERITYPROBE_OFFLINE=1`，然后执行 `docker compose up -d --wait`。这不会阻止用户主动发起模型调用。日常可在「指纹库」暂停或恢复自动检查。界面手动更新与 `docker compose exec verityprobe verityprobe library update` 等效。系统保留内置版本及最近两份下载。回退后自动检查暂停，手动更新成功或启用自动检查将取消回退。离线回退后可点击「恢复本机最新版」或运行 `docker compose exec verityprobe verityprobe library unpin`。这会解除回退并保持自动更新暂停。更新不会更改应用代码。

## 5. 排查和复核

```sh
docker compose ps
docker compose logs --tail 30 verityprobe
docker compose port verityprobe 8765
```

如果遇到 400，检查访问地址是否为本机回环地址，核对中转域名和 HTTPS 设置。401 表示需要管理员登录。403 可能是跨站操作或尝试保存密钥。容器无法启动时检查 Docker 是否在运行、端口是否被占用以及只读密钥文件是否可读。

开发者可在项目根目录运行 `python3 scripts/smoke_compose.py`。需要支持 `!reset` 的 Compose。测试生成独立项目名，不发布端口，运行中的测试容器禁用外网，只使用模拟数据。测试完成后清理临时容器、数据卷和测试镜像。
