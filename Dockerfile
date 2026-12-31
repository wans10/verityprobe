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

# Build with --target visitor. Keep the single-operator runtime as the default.
FROM base AS visitor
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY deploy/visitor/portal.py deploy/visitor/credential.py deploy/visitor/relay.py deploy/visitor/samples.py deploy/visitor/summary.py ./
COPY deploy/visitor/assets/ ./assets/
ENV HOME=/tmp VERITYPROBE_SERVER=1 VERITYPROBE_OFFLINE=1 VP_SAMPLE_DIR=/records OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN chmod -R a=rX /app && install -d -o 10001 -g 10001 -m 0700 /records
USER 10001:10001
RUN VP_SITE_DOMAIN=check.example.org VP_SITE_IPS=192.0.2.1 python -c 'from portal import create_app; import summary; create_app()'
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=4s --start-period=8s --retries=3 \
  CMD ["python", "-c", "import http.client as h,json; from verityprobe import __version__; c=h.HTTPConnection('127.0.0.1',8765,timeout=3); c.request('GET','/health'); r=c.getresponse(); raise SystemExit(r.status!=200 or json.load(r)!={'status':'ok','version':__version__})"]
CMD ["uvicorn","portal:create_app","--factory","--workers","1","--host","0.0.0.0","--port","8765","--no-access-log","--no-proxy-headers","--no-server-header","--ws","none"]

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
