# The app with its two web pages. The masking models and the settings are not in the image: see
# docs/deploy.md.
FROM node:24-slim AS pages
WORKDIR /pages
COPY frontend/ops/package.json frontend/ops/package-lock.json ops/
COPY frontend/chat/package.json frontend/chat/package-lock.json chat/
RUN npm ci --prefix ops && npm ci --prefix chat
COPY frontend/ .
RUN npm run build --prefix ops && npm run build --prefix chat

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra pii --no-install-project --no-cache
COPY config config
COPY src src
RUN uv sync --frozen --no-dev --extra pii --no-cache
COPY --from=pages /pages/ops/dist frontend/ops/dist
COPY --from=pages /pages/chat/dist frontend/chat/dist
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
  CMD ["/app/.venv/bin/python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
# One process only: it holds the locks that stop a delivery being booked twice.
CMD ["/app/.venv/bin/uvicorn", "ndr_agent.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
