# VerityProbe 公开访客工作台

[English](#public-visitor-workbench) · [正式工作台](https://verityprobe.llmhub.com.cn/) · [本地和单管理员版](../../DEPLOYMENT_ZH.md)

访客在浏览器中选择第三方中转站和型号。每项最多向所选平台发送 204 次请求，按平台用量计费。支持单项、同址多模型、多址同模型。每批最多 6 项，依次执行。访客端只使用内置的 12 份 V3 签名参考。没有管理接口、官方采集、服务器密钥库或共享历史。

## 全新安装

使用 Linux x86-64 和 Docker Compose V2。在新目录中放入 [v0.6.5](https://github.com/wans10/verityprobe/releases/tag/v0.6.5) 的以下三个附件。若装有旧版，先阅读下方升级说明。

- `verityprobe-visitor-0.6.5.tar`
- `visitor-compose-0.6.5.yaml`
- `SHA256SUMS.txt`

在该目录运行以下命令。前两行校验这两个安装文件。请将示例域名换成本站 HTTPS 域名，将示例地址换成本站服务器的**所有公网 IP**，多个地址用逗号分隔。不要把待测平台的地址填到这里。

```sh
set -eu
grep -E '  (verityprobe-visitor-0\.6\.5\.tar|visitor-compose-0\.6\.5\.yaml)$' SHA256SUMS.txt > visitor-checks.txt
test "$(wc -l < visitor-checks.txt)" -eq 2 && sha256sum -c visitor-checks.txt || exit 1
docker load -i verityprobe-visitor-0.6.5.tar
export VP_SITE_DOMAIN=check.example.org
export VP_SITE_IPS=192.0.2.1,2001:db8::1
docker compose -f visitor-compose-0.6.5.yaml config --quiet
docker compose -f visitor-compose-0.6.5.yaml up -d --no-build --pull never --wait
curl -fsS http://127.0.0.1:18765/health
```

保留两项环境配置供后续管理，也可在同目录创建受保护的 `.env`。不要把密钥写入配置。镜像已内置访客程序和静态资源，无需下载旧版工作台附件或挂载额外源码。服务只映射到回环地址，`/health` 应显示版本 0.6.5。公开访问前还需配置 HTTPS。

从源码构建时，在项目根目录运行 `docker build --target visitor -t verityprobe-visitor:0.6.5 .`，并使用 `docker compose -f deploy/visitor/compose.yaml` 代替上面下载版的 Compose 命令。默认 Docker 构建仍生成单管理员版。

## HTTPS 入口

只允许可信的反向代理连接容器，拒绝明文提交。以下片段放在已有证书且仅监听 HTTPS 的 Nginx 站点中。将域名替换为与 VP_SITE_DOMAIN 一致的名称。保留站点的防护与限流，日志不要记录请求体或凭据。若前方还有 CDN，需要只信任该 CDN 的出口地址并还原真实客户地址。

```nginx
server_name check.example.org;
client_max_body_size 4096;
location / {
    proxy_pass http://127.0.0.1:18765;
    proxy_http_version 1.1;
    proxy_pass_request_headers off;
    proxy_set_header Connection "";
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto https;
    proxy_set_header X-Site-Client $remote_addr;
    proxy_set_header Origin $http_origin;
    proxy_set_header Sec-Fetch-Site $http_sec_fetch_site;
    proxy_set_header Content-Type $http_content_type;
    proxy_set_header Content-Encoding $http_content_encoding;
    proxy_buffering off;
    proxy_request_buffering off;
    proxy_cache off;
    proxy_next_upstream off;
    proxy_read_timeout 930s;
}
```

根域名启用 HTTPS 后，检查 `/health` 和 `/options`。应有 12 款型号、4 种协议。浏览器必须使用 HTTPS 才能加密提交。密钥在本站内存中解密，用于访客确认的中转站。请使用专用低额度密钥。仅支持第三方公网 HTTPS 域名及 443 端口，拒绝本机、内网、受限域名及重定向。核验只能说明本次抽样与参考的差异。

## 升级与数据

旧版 v0.6.0 的镜像及 Compose 缺少独立启动所需的模块和配置。升级时先确认没有正在执行的任务，保留旧目录、镜像和原配置以便回退。请在隔离目录预检，用明确的 `-f` 指定新配置。请勿把旧版覆盖文件或源码目录合并到新容器。

默认使用项目名 `verityprobe-visitor` 的命名卷 `records`，由 UID/GID 10001 以 0700 权限管理。原来使用其他命名卷或主机目录时，必须先将新配置中的 `records:/records` 改为指向原存储，核对解析出的路径、属主和权限。避免初始化新的空卷而误以为历史数据丢失。不要删除数据卷。恢复时按原目录使用旧版配置和原镜像。暂停期间过期清理会顺延到启动时。

贡献默认关闭。只有主动同意，才私下保存域名、声明型号、日期、结论和计数。按北京时间分日清理，最多保留 90 天。记录不含访客 IP、密钥或原始回答。安全日志独立管理。请勿将记录发布到仓库。仅站点管理员可用以下命令查看汇总。

```sh
docker compose -f visitor-compose-0.6.5.yaml exec -T portal python summary.py
```

## Public visitor workbench

Use the Linux amd64 image and matching Compose file from [v0.6.5](https://github.com/wans10/verityprobe/releases/tag/v0.6.5). Follow the shell commands above in a fresh directory. Replace the example hostname and all server IPs with your own. Keep those variables in the environment or a protected local `.env`. The proxy example belongs inside a TLS-only server block. Restrict backend access to a trusted proxy, overwrite the client address and scheme, preserve Origin and disable buffering. Keep credentials and request bodies out of proxy logs.

To build from source, run `docker build --target visitor -t verityprobe-visitor:0.6.5 .` from the repository root and use `docker compose -f deploy/visitor/compose.yaml`. The default image serves a private operator console. The visitor image includes the complete application and V3 library. No operator credentials or host code mounts are required.

Before upgrading, wait for active checks to finish. Keep the previous configuration and image for rollback. Remove old source mounts from the new configuration and preserve the existing data mount at `/records` with owner 10001 and mode 0700. A new installation creates a private Docker volume. Never remove a live data volume during an upgrade.

Checks can incur charges for up to 204 requests per target. The server decrypts each key in memory to contact the selected relay. Opt-in contributions contain only the date, target hostname, claimed model, verdict and counts. They expire after 90 calendar days, with cleanup on restart after downtime. The summary command above is for administrators only.

For automated tests, run `uv run pytest -q tests deploy/visitor/tests`. Run `python3 scripts/smoke_visitor.py` with Docker Compose 2.24.4 or newer to build and test a separate visitor instance with no published ports, no runtime network and a disposable volume.
