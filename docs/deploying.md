# Running in containers, and CI

Slop Academy is built to run from a checkout (`make setup`, then `./slop`). The container setup
is an alternative for when you want the app, a Qdrant server and Arize Phoenix as one stack
with nothing installed on the host but Docker and Ollama, or want a reproducible image of a
given commit. This page explains the pieces, how they connect, and what they do not do.

- [The pieces](#the-pieces)
- [Quick start](#quick-start)
- [Reaching Ollama on the host](#reaching-ollama-on-the-host)
- [Configuration](#configuration)
- [Data and volumes](#data-and-volumes)
- [The image on its own](#the-image-on-its-own)
- [Continuous integration](#continuous-integration)
- [Limits](#limits)

## The pieces

| File | What it is |
|---|---|
| [`Dockerfile`](../Dockerfile) | Multi-stage build. A build stage installs the locked dependencies with uv (`uv sync --frozen --no-dev`); the runtime stage copies the virtualenv and the source tree onto the same pinned Python base image, adds git, and runs as the unprivileged user `slop` (uid 10001). The entry point is `slop`; the default command is `slop serve` |
| [`.dockerignore`](../.dockerignore) | An allow-list: only `pyproject.toml`, `uv.lock`, `README.md`, `Makefile`, `src/`, `evals/` and `docs/` reach the build. Your `.env`, `slop.toml`, data dir and virtualenv never do, so no key or index ends up in an image layer |
| [`docker-compose.yml`](../docker-compose.yml) | Three services: `app` (the image above, running the web app), `qdrant` (the vector store as a server) and `phoenix` (trace collector and UI). Every published port is bound to 127.0.0.1 |
| [`docker-compose.host-network.yml`](../docker-compose.host-network.yml) | Linux override that puts `app` on the host's network so it reaches an Ollama listening on 127.0.0.1. See [below](#reaching-ollama-on-the-host) |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Lint and the unit suite on every push and pull request (except pushes to the `solutions/` branches), plus an image build that runs `slop --help` and `slop doctor --json` inside the container |

Ollama is deliberately not in the stack. It owns the GPU and is usually shared with other
applications (see the VRAM budget section of the README), so it keeps running on the host
where `make models` created the budgeted tags. The containers only make HTTP calls to it and
need no GPU access themselves.

Make targets wrap the common operations:

| Target | What it does |
|---|---|
| `make docker-build` | Builds the image as `slop-academy:local` (`DOCKER_IMAGE=...` to rename) |
| `make docker-up` | `docker compose up -d --build`: builds the image and starts the three services |
| `make docker-ingest` | Runs `slop corpus fetch` and `slop ingest` in a one-off app container, building the index in the Qdrant service |
| `make docker-down` | Stops and removes the containers; the named volumes stay |
| `make docker-logs` | Follows the logs of all three services |

The compose targets take `DOCKER_NETWORK=host` to add the Linux host-network override.

## Quick start

Requirements: Docker Engine with the Compose plugin 2.24 or newer (or Docker Desktop), and
Ollama on the host with the models created (`make models`, or the `ollama create` lines it
runs).

```bash
make docker-up                 # Docker Desktop
make docker-up DOCKER_NETWORK=host   # Linux, Ollama on its default 127.0.0.1 address

make docker-ingest             # once: fetch the pinned docs, embed them into Qdrant
                               # (add DOCKER_NETWORK=host if you used it above)
```

Then open http://127.0.0.1:8420 for the app and http://127.0.0.1:6006 for Phoenix. Any CLI
command runs in a one-off container that shares the stack's data volume and services:

```bash
docker compose run --rm app doctor
docker compose run --rm app ask "How does LangGraph checkpoint state?"
docker compose run --rm app eval run -e chain -n 10
```

With the host-network override, every `docker compose` command needs both files:
`docker compose -f docker-compose.yml -f docker-compose.host-network.yml run --rm app doctor`.

`slop doctor` is the first thing to run when something is off. From a container that cannot
reach Ollama it reports `cannot reach Ollama at <url>` and exits 1; every other check still
runs.

## Reaching Ollama on the host

The `app` service gets `SLOP_OLLAMA_BASE_URL=http://host.docker.internal:11434`, and
`extra_hosts` maps `host.docker.internal` to the host's gateway address (`host-gateway`).

- **Docker Desktop (macOS, Windows)**: works as is. `host.docker.internal` reaches services
  listening on the host's localhost.
- **Linux**: `host-gateway` is the host's address on the Docker bridge, and Ollama's default
  is to listen on 127.0.0.1 only, which a container cannot reach. Two ways around it:
  1. **Host network (recommended).** `DOCKER_NETWORK=host` on the make targets adds
     `docker-compose.host-network.yml`: the app container shares the host's network, talks to
     Ollama on 127.0.0.1:11434, reaches Qdrant and Phoenix on their 127.0.0.1 ports, and binds
     the web app to 127.0.0.1 itself. Ollama's configuration stays untouched.
  2. **Let Ollama listen on the bridge.** Set `OLLAMA_HOST=0.0.0.0:11434` for the Ollama
     service (`sudo systemctl edit ollama`, an `Environment=` line under `[Service]`) and keep
     the default compose file. Ollama has no authentication, so this also exposes it to your
     network unless a firewall restricts port 11434 to the Docker subnets. Prefer option 1.

To point the bridge setup at an Ollama somewhere else, set `SLOP_DOCKER_OLLAMA_URL` in `.env`
or the environment; with the host-network override, set `SLOP_OLLAMA_BASE_URL` instead.

## Configuration

The `app` service reads your `.env` when there is one (`env_file`, optional), so model
choices, the VRAM budget, cloud keys and the rest of the README's configuration apply as on
the host. The service then overrides the settings that only make sense inside the stack:

| Setting | In the stack | Why |
|---|---|---|
| `SLOP_DATA_DIR` | `/data` | The data volume |
| `SLOP_WEB_HOST` | `0.0.0.0` (`127.0.0.1` with host networking) | Inside a container the app must listen on all interfaces for the published port to reach it; the port itself is published on 127.0.0.1 only |
| `SLOP_OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama on the host, see above |
| `SLOP_QDRANT_URL` | `http://qdrant:6333` | The Qdrant service instead of the embedded store |
| `SLOP_PHOENIX_URL` | `http://phoenix:6006` | The Phoenix service |
| `SLOP_TRACING` | `phoenix` unless set | Phoenix is running anyway; set `SLOP_TRACING=off` in `.env` to stop sending spans |

`SLOP_WEB_PORT` in `.env` changes both the port the app listens on and the published port.
The web app's Host check still applies: it answers to `localhost` and `127.0.0.1`, plus the
names in `SLOP_WEB_ALLOWED_HOSTS`.

The image's own defaults (`SLOP_HOME=/app`, `SLOP_DATA_DIR=/data`) mean a `.env` or
`slop.toml` mounted at `/app/.env` or `/app/slop.toml` is read too, for use without compose.

## Data and volumes

| Volume | Mounted at | Holds |
|---|---|---|
| `slop-data` | `/data` in `app` | Fetched docs, progress database, screener checkpoints, eval runs and experiments, logs, and the downloaded BM25 model (`XDG_CACHE_HOME=/data/cache`) |
| `qdrant-storage` | `/qdrant/storage` in `qdrant` | The vector index |
| `phoenix-data` | `/mnt/data` in `phoenix` | Traces |

`make docker-down` keeps all three; `docker compose down -v` deletes them. The stack's data is
separate from a checkout's `data/`: progress, experiments and the index are not shared. To
use the stack's index from a checkout, set `SLOP_QDRANT_URL=http://localhost:6333` there (the
Qdrant port is published on 127.0.0.1), as long as both use the same embedding model and chunk
settings.

To bind-mount a host directory instead of the `slop-data` volume, it has to be writable by the
container user. Either `chown 10001:10001` it, or build the image with your own ids:
`docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t slop-academy:local .`

The Qdrant and Phoenix services publish the same ports as `make qdrant-up` and
`make phoenix-up`; stop those containers before starting the stack.

## The image on its own

```bash
make docker-build
docker run --rm slop-academy:local --help
docker run --rm slop-academy:local doctor --json
docker run --rm --network host -v slop-data:/data slop-academy:local doctor   # Linux
docker run -d --name slop -p 127.0.0.1:8420:8420 -v slop-data:/data \
  -e SLOP_OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  --add-host host.docker.internal:host-gateway slop-academy:local
```

Without `SLOP_QDRANT_URL` the app uses the embedded store under `/data/qdrant`, which only one
process can open at a time: stop the web app container before running `ingest` or `eval` in
another one against the same volume, or use the compose stack's Qdrant service.

Always publish with the `127.0.0.1:` prefix. A bare `-p 8420:8420` publishes on every
interface of the host, and Docker's port rules bypass most host firewalls.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and every push except to the `solutions/`
branches, which keep the code each lab was solved on and so fail checks added since. Its official
GitHub actions are pinned to full commit hashes (the version is in a comment next to each):

- **lint and unit tests**: Python 3.12, uv at a pinned version, `uv sync --frozen`, then
  `make lint` and `make test`. The unit suite fakes every model and refuses network access, so
  it needs no Ollama, GPU or API key.
- **container image**: builds the `Dockerfile`, runs `slop --help`, and checks that
  `slop doctor --json` reports Ollama as unreachable cleanly (valid JSON, exit code 1) rather
  than crashing.

`make smoke`, `make e2e` and evals are not run in CI: they need a real Ollama with the models,
and evals need a GPU-sized amount of time. Run them locally before merging changes to the
engines, the guardrails or the web app.

## Limits

- **No authentication anywhere.** The app, Qdrant and Phoenix all trust whoever reaches their
  ports, which is why everything is published on 127.0.0.1. For access from another machine,
  use an SSH tunnel (`ssh -L 8420:127.0.0.1:8420 host`) rather than publishing the ports.
  Putting the app behind a reverse proxy also needs the proxy's host name in
  `SLOP_WEB_ALLOWED_HOSTS`, and the proxy must add authentication.
- **One user, one machine.** The stack is the local app in containers, not a multi-user
  deployment: one progress database, one job queue sized for one GPU budget, no TLS.
- **The image carries the source tree.** Eval datasets, the judge rubric and the labs are read
  relative to the source, so the project is installed in place under `/app` rather than as a
  wheel. The image is large (around 1 GB, mostly the agent frameworks).
- **No development tools in the image.** The test suites, the browser tests and
  `make screenshots` run from a checkout, not from the image.
- **Ollama models are not managed by the stack.** `make models` (on the host) creates the
  budgeted tags; `slop doctor` in the container reports any that are missing.
- **The repository corpus inside the image** is read from the files copied into `/app`
  (there is no `.git` to ask for the tracked file list), so local edits to a checkout appear in
  `slop explain` and the `repo` source only after rebuilding the image and re-running ingest.
