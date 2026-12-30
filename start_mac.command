#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "============================================"
echo "  VerityProbe - LLM 模型一致性核验工具"
echo "  正在启动本地网页界面 (http://127.0.0.1:8765)..."
echo "============================================"

if command -v uv >/dev/null 2>&1; then
    exec uv run --locked verityprobe web
elif [ -x ".venv/bin/verityprobe" ]; then
    exec .venv/bin/verityprobe web
else
    echo "错误: 未找到 uv 或 .venv 环境。"
    echo "请先安装 uv: https://docs.astral.sh/uv/"
    exit 1
fi
