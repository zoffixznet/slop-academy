# syntax=docker/dockerfile:1
#
# Slop Academy: the `slop` CLI and the web app (`slop serve`) in one image.
#
#   docker build -t slop-academy .                     (or: make docker-build)
#   docker run --rm slop-academy --help                 any CLI command
#   docker run --rm -p 127.0.0.1:8420:8420 -v slop-data:/data slop-academy
#                                                       the web app (the default command)
#
# Ollama is not in the image: it runs on the host, next to the GPU. Point
# SLOP_OLLAMA_BASE_URL at it (docker-compose.yml does). All state lives in /data.

ARG PYTHON_IMAGE=python:3.12.15-slim-bookworm@sha256:6a0e06f5ba0b373d051aabd3fffb9b873f27f9a2a3a14bcbe37dee6f0e3bbc70
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1

FROM ${UV_IMAGE} AS uv

# --- build: resolve the locked dependencies into /app/.venv -------------------------------
FROM ${PYTHON_IMAGE} AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first, so a source change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# The app reads its eval datasets, judge rubric and labs relative to the source tree, so the
# project is installed in place (editable) from /app/src rather than copied into the venv.
COPY README.md Makefile ./
COPY src ./src
COPY evals ./evals
COPY docs ./docs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# --- runtime: the same Python, the venv and the source tree, no build tools ---------------
FROM ${PYTHON_IMAGE} AS runtime

# git: `slop corpus fetch` makes sparse, shallow checkouts of the pinned doc sources.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG UID=10001
ARG GID=10001
RUN groupadd --gid "${GID}" slop \
    && useradd --uid "${UID}" --gid slop --home-dir /home/slop --create-home \
       --shell /usr/sbin/nologin slop \
    && mkdir -p /data \
    && chown slop:slop /data

COPY --from=build /app /app

# SLOP_HOME is where .env and slop.toml are read from (mount one there to configure the app
# with a file instead of environment variables). XDG_CACHE_HOME keeps the downloaded BM25
# model in the data volume, so it is fetched once.
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    SLOP_HOME=/app \
    SLOP_DATA_DIR=/data \
    XDG_CACHE_HOME=/data/cache \
    SLOP_WEB_HOST=0.0.0.0 \
    SLOP_WEB_PORT=8420

USER slop
WORKDIR /app
VOLUME ["/data"]
EXPOSE 8420

ENTRYPOINT ["slop"]
CMD ["serve"]
