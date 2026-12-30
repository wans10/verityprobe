FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" HOME="/home/verityprobe"

FROM base AS build
WORKDIR /build
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_CACHE_DIR=/root/.cache/uv
COPY --from=ghcr.io/astral-sh/uv:0.10.12@sha256:72ab0aeb448090480ccabb99fb5f52b0dc3c71923bffb5e2e26517a1c27b7fec /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,id=verityprobe-uv-v1,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src/ ./src/
COPY fingerprints/official/ ./fingerprints/official/
RUN --mount=type=cache,id=verityprobe-uv-v1,target=/root/.cache/uv uv sync --locked --no-dev --no-editable && \
    verityprobe audit-public fingerprints/official --json && \
    VERITYPROBE_OFFLINE=1 verityprobe library status | python -c 'import json,sys; s=json.load(sys.stdin); sys.exit((s["version"],s["count"],s["error"])!=(3,12,""))'

FROM base AS runtime
RUN groupadd --gid 10001 verityprobe && \
    useradd --uid 10001 --gid 10001 --home-dir "$HOME" --no-create-home --shell /usr/sbin/nologin verityprobe && \
    install -d -o 10001 -g 10001 -m 0700 "$HOME" "$HOME/.verityprobe"
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
USER 10001:10001
ENV VERITYPROBE_SERVER=1
EXPOSE 8765
HEALTHCHECK --interval=20s --timeout=4s --start-period=8s --retries=3 \
  CMD ["python", "-c", "import http.client as h; c = h.HTTPConnection('127.0.0.1', 8765, timeout=3); c.request('GET', '/api/health'); raise SystemExit(c.getresponse().status != 200)"]
CMD ["verityprobe", "web", "--server", "--host", "0.0.0.0", "--no-browser"]
