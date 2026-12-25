#!/bin/sh
# Local Docker / private SSH access only. Do not emit credentials to unattended logs.
set -eu
cd "$(dirname "$0")"
if ! docker compose version >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
    echo "请先启动 Docker Desktop 或 Docker Engine，并确认已安装 Docker Compose。"
    exit 1
fi
docker compose up --build --detach --wait
echo "VerityProbe 已就绪。请使用下方本机地址，远程访问请先建立 SSH 隧道。"
docker compose port verityprobe 8765
echo "登录用户 admin"
if [ -t 0 ] && [ -t 1 ]; then
    printf '按回车查看当前密码，请勿分享屏幕或复制到聊天中。'
    read -r answer
    docker compose exec -T verityprobe cat /home/verityprobe/.verityprobe/web-password
else
    echo "在私人终端中执行 docker compose exec verityprobe cat /home/verityprobe/.verityprobe/web-password 查看密码。"
fi
