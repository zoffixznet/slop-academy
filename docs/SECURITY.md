# Security

Slop Academy is a single-user, local-first application. It runs models through a local
Ollama server, keeps all of its state in one data directory, and serves a web app with no
login. Its protections are built around one assumption: the only person who can reach the app
is the person running it. This page says how that assumption is kept, where it stops holding,
and how to report a problem.

The full threat model (assets, each trust boundary, the attacks it admits, the mitigation and the
code and tests behind it, residual risk, and what more users or a public deployment would change)
is in [security-model.md](security-model.md).

## Supported versions

No releases have been tagged yet. Security fixes go to the default branch; run the latest
commit.

## What the app exposes

| Piece | Listens on | Authentication |
|---|---|---|
| `./slop serve` (web app and JSON API) | `127.0.0.1:8420` by default | none |
| `make dev-server` | `127.0.0.1:8420` | none |
| `make qdrant-up` | `127.0.0.1:6333` | none |
| `make adk-web` (the ADK dev UI) | `127.0.0.1:8000` | none |
| `make phoenix-up` | `127.0.0.1:6006` (UI) and `127.0.0.1:4317` (OTLP) | none |
| `make docker-up` (app, Qdrant, Phoenix) | every published port on `127.0.0.1` | none |
| Ollama | wherever you run it (its own default is `127.0.0.1:11434`) | none |

The CLI opens no ports. Anything that can reach one of the ports above can use that service
fully: ask questions, run evals and comparisons (which hold the GPU), write screener progress
and curriculum status, read traces. Keep them on localhost.

## Localhost binding

`./slop serve` binds to `127.0.0.1` unless you pass `--host` or set `SLOP_WEB_HOST`. Binding to
`0.0.0.0` or `::` prints a warning that the app now listens on every interface. The container
image has to listen on all interfaces inside the container, so the compose file publishes the
port on `127.0.0.1` only, and the image runs as an unprivileged user.

To use the app from another computer, prefer an SSH tunnel
(`ssh -L 8420:127.0.0.1:8420 host`) to opening the port. A reverse proxy in front of it must add
authentication itself, and its host name has to be listed in `SLOP_WEB_ALLOWED_HOSTS`.
[deploying.md](deploying.md#limits) covers the container side.

## Host and Origin checks

Binding to localhost does not stop web pages in your own browser from talking to the app, so
every request passes two checks before it reaches a handler (`src/slop_academy/web/security.py`):

- **Host check.** The app answers only when the `Host` header is `localhost`, `127.0.0.1`,
  the configured `SLOP_WEB_HOST` (unless that is a wildcard address) or one of the names in
  `SLOP_WEB_ALLOWED_HOSTS`. Anything else gets `400`. This stops DNS rebinding, where a page
  on another site points its own domain at `127.0.0.1` and then reads the app's responses as
  if they were its own.
- **Origin check.** Every request other than `GET`, `HEAD`, `OPTIONS` and `TRACE` must carry an
  `Origin` header (or, without one, a `Referer`) naming the same host and port the request was
  sent to. Otherwise it gets `403` with `cross-site request refused`. This stops cross-site
  request forgery: a page elsewhere submitting a form or a `fetch()` POST to the app. A request
  with neither header did not come from a web page (browsers send `Origin` on cross-site
  POSTs), so `curl`, scripts and test clients pass; they could reach the API directly anyway.

Two smaller checks sit next to them. A form's return address (`next=`) must be a path on the
app itself, so the app cannot be used as an open redirect, and the docs viewer serves only
files inside the docs directory. `tests/test_web_security.py` holds all of this, including the
hostile cases (`//host`, backslashes, control characters, other origins and unknown hosts).

## Data, keys and models

- **State.** Everything the app writes (fetched docs, the vector store, the progress database,
  screener checkpoints, eval runs, logs, Phoenix traces) lives under `SLOP_DATA_DIR`, `data/`
  by default. It is git-ignored. Screener answers and eval reports in it contain whatever you
  typed and whatever the models said.
- **Keys.** Cloud models are optional. Their keys (`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`) are read from the process environment only; `slop` does not load them from
  `.env`. Under `make docker-up` the compose file's `env_file: .env` exports the repository's
  `.env` into the app container's environment, so keys kept there reach the container. With a
  cloud model configured, your questions and the retrieved documentation are sent to that
  provider.
- **Personal data.** The input guard redacts email addresses, phone numbers, card numbers and
  API-key shapes from a question before any engine sees it, and the agentic engines hand their
  frameworks the redacted question, so raw values do not reach a trace span
  ([tracing guide](field-guide/tracing.md)). The redaction is pattern-based and will miss
  formats it does not know.
- **Models.** `make models` pulls base models from the Ollama registry and builds local tags
  from `ollama/*.Modelfile`. Treat a model like any other dependency you download.

## The guardrails are not a security boundary

The prompt-injection, topic, canary and grounding checks are there to study and measure, not to
protect anything valuable. The injection and topic checks are regular expressions, and the
red-team datasets (`evals/datasets/redteam.yaml`, `evals/datasets/redteam-v2.yaml`) record the
attacks they currently miss. A bypass of a guardrail is a lab exercise, not a vulnerability
(the [known limitations](../README.md#known-limitations) list the known ones); please open an
ordinary issue or a pull request with a new red-team case for it.

## Reporting a vulnerability

Report anything that lets someone other than the person running the app read its data, drive
it, or run code through it: a way past the Host or Origin check, a path out of the docs viewer
or the data directory, a secret written somewhere it should not be, a dependency with a known
exploitable flaw in the way this project uses it.

- Use the repository host's private vulnerability reporting (on GitHub: the **Security** tab,
  **Report a vulnerability**). If that is not available, open an issue asking for a private
  contact and leave the details out of it.
- Include the commit you tested, how you ran the app (`./slop serve`, `make dev-server` or the
  container stack, and any `SLOP_WEB_*` settings), the requests or steps that show the
  problem, and what an attacker gains.
- Please give the maintainer a reasonable chance to fix it before publishing.

Fixes land on the default branch with a test that reproduces the report.
