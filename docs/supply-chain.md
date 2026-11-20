# Supply chain: install paths, audits and pins

What the project installs and pulls, how each path checks it, and the decisions the next
dependency refresh starts from. The concepts are in the field guide's
[Supply chain and governance](field-guide/supply-chain-and-governance.md); the models are in
[models.md](models.md).

## Install paths

`uv.lock` records a sha256 for every file it can install. "Checks hashes" means a swapped
file is refused; "on drift" is what happens when `pyproject.toml` changed without a new lock.

| path | command | checks hashes | on drift |
|---|---|---|---|
| `make install` | `uv sync --locked` | yes | fails |
| every other `make` target that runs uv (`test`, `lint`, ...) | `uv run ...` with `UV_LOCKED=1` exported by the `Makefile` | yes | fails |
| CI, uv itself | `pip install --require-hashes --no-deps -r .github/uv-requirements.txt` | yes | not applicable |
| CI, the project | `uv sync --locked` | yes | fails |
| `Dockerfile` | `uv sync --frozen --no-dev` (twice) | yes | ignored: installs the lock as it is |
| `uv run` or `uv sync` typed by hand | plain uv | yes | re-locks first, then installs the new lock |
| `uv export` to a requirements file, then `pip install --require-hashes -r` | pip | yes | not applicable (the export is the lock) |
| `uv export --no-hashes`, or any requirements file without hashes | pip or `uv pip install` | no | not applicable |
| labs 46 to 48: `uv pip install -r docs/labs/requirements/NN-*.txt` | `uv pip`, versions pinned | no | not applicable |
| `make deps` suggestion for uv | uv's versioned installer, its sha256 checked before it runs | yes | not applicable |
| `make deps` suggestion for Ollama | `curl -fsSL https://ollama.com/install.sh \| sh` | no | not applicable |

The Dockerfile keeps `--frozen`: CI's `uv sync --locked` fails the same commit before an image
matters, and `--frozen` lets the first build stage run from `pyproject.toml` and `uv.lock`
alone. The lab requirement files build a separate training environment and pin versions
without hashes; `uv pip compile --generate-hashes` would close that gap for anyone who needs
it. Ollama is a system service you install and update yourself, outside this project.

What a tampered hash does, with one character of a wheel's sha256 changed in a scratch
project's lock and the uv cache cleared:

- `uv sync --locked`, `uv sync --frozen` and `uv sync` all stop with
  "Hash mismatch for `six==1.17.0`", the expected and the computed digest side by side.
- `pip install --require-hashes -r` and `uv pip install -r` on an exported requirements file
  install anyway when only the wheel's hash was changed: the file lists the wheel and the
  sdist, the wheel no longer matches, and both fall back to building the sdist, whose hash
  still matches. The swapped wheel was refused; the install succeeded from source. With both
  hashes changed, pip stops with "THESE PACKAGES DO NOT MATCH THE HASHES FROM THE
  REQUIREMENTS FILE" and uv pip with "Hash mismatch".
- Without hashes in the file, `uv pip install -r` installs whatever the index serves.
- `uv lock` on a lock with a tampered hash keeps the tampered hash: re-locking does not
  re-check files it already has. Only an install that downloads the file finds out.

## Audits

`uv audit --frozen --output-format json` against OSV, run on 2026-11-19. Findings by package:

| package | `lab-20-start` | after the refresh | `master` | fixed in |
|---|---|---|---|---|
| pillow | 62 | 62 | 62 | 13.0.0 |
| aiohttp | 25 | 25 | 25 | 3.14.4 |
| filelock | 14 | 14 | 14 | 4.0.9 |
| authlib | 14 | 0 | 0 | |
| pydantic-ai-slim | 10 | 0 | 0 | |
| pyasn1 | 4 | 4 | 4 | 0.6.5 |
| certifi, multidict, opentelemetry-api | 2 each | 0, 2, 0 | 0, 2, 0 | multidict 6.9.1 |
| joserfc, langgraph, langgraph-checkpoint-sqlite, langgraph-sdk, litellm | 1 each | 1, 0, 0, 0, 0 | 1, 0, 0, 0, 0 | joserfc 1.7.6 |
| **total** (packages) | **140** (14) | **108** (6) | **108** (6) | |

The refresh fixed eight packages' findings and brought in none. Every finding left on
`master` sits in a transitive package:

| package | pulled in by | reachable here | decision |
|---|---|---|---|
| pillow 12.3.0 | fastembed | barely: the app embeds text; `scripts/make_sample_documents.py` writes images and decodes none | upgraded to 13.0.0 |
| aiohttp 3.14.3 | litellm | in part: litellm's client parses responses from providers; the server-side parsers are not used | upgraded to 3.14.5 |
| filelock 4.0.0 | huggingface-hub, litellm | locks in the user's own cache directory | upgraded to 4.2.12 |
| pyasn1 0.6.4 | google-auth | only with a Google provider configured | upgraded to 0.6.5 |
| multidict 6.8.0 | aiohttp, yarl | as aiohttp | upgraded to 7.2.1 |
| joserfc 1.7.5 | authlib (google-adk) | only with ADK's auth features, which the app does not use | upgraded to 1.8.0 |

`uv lock --upgrade-package` for the six resolves without loosening any pin in
`pyproject.toml`; the audit of the new lock has no findings, and `make test` passes on it.
pillow and multidict are major versions: nothing in the app calls them directly, which is why
the bump is safe here and why it is worth re-reading on the next refresh. No finding is
ignored, so there is no ignore list to expire; an ignore, when one is needed, goes here with
the advisory, the reason, an owner and an expiry date.

## Cooldown

`uv lock --exclude-newer "7 days" --dry-run` failed on 2026-11-19: `fastapi==0.165.0` was
published inside the week. The project does not set a cooldown in `pyproject.toml`, because
every pin is exact and moves only in a refresh someone reviews. A refresh does the cooldown by
hand: run that dry run first, and wait out or skip any pin younger than a week.

## Pins

`tests/test_supply_chain.py` runs `slop_academy.supply_chain.scan_pins()` over the workflows,
the `Dockerfile`, the compose files and the `Makefile`, and fails on any reference that is not
pinned to something immutable: an action at a 40-character commit, an image by `@sha256:`, a
download checked by its hash, a pip install with `--require-hashes`.

| | before | after |
|---|---|---|
| actions | 3, all by commit | 3, all by commit |
| images | 3 by digest, 4 by tag (Qdrant and Phoenix in `docker-compose.yml` and the `Makefile`), 2 self-built | 7 by digest, 2 self-built |
| downloaded tools | 2 pipe-to-shell installers, neither checked | uv's versioned installer checked by sha256; Ollama's installer accepted, with its reason in `ACCEPTED_UNPINNED` |
| pip installs | uv in CI by version, no hash | uv in CI by version and hash |
| unpinned in total | 7 | 0, plus 1 accepted |

Ollama models are pulled by tag in `make models` and cannot be pinned by digest in a
Modelfile. Their digests are recorded in [models.md](models.md), every experiment record now
carries the digest of each tag it called, and `scripts/model_table.py --check docs/models.md`
fails when a tag has moved.

## `.pth` files

The same test fails on a `.pth` file in site-packages with a line that `site` would execute
(one that starts with `import` and a space or a tab), unless its name and sha256 are in
`PTH_ALLOWED`. The list comes from a fresh environment built with `uv sync --locked`:

| file | from | executes |
|---|---|---|
| `a1_coverage.pth` | coverage | starts coverage in subprocesses when `COVERAGE_PROCESS_START` is set |
| `distutils-precedence.pth` | setuptools | the distutils shim, when `SETUPTOOLS_USE_DISTUTILS=local` |
| `_virtualenv.pth` | uv's virtual environment | `import _virtualenv` |
| `_editable_impl_slop_academy.pth` | the editable install | nothing: a path only |

A refresh that changes coverage or setuptools changes the first two hashes; read the new
file before updating the list.

## Weights

`slop_academy.supply_chain.check_weights()` decides a weights file's format from its first
bytes and refuses pickle, both raw and inside a PyTorch zip, without unpickling it. Anything
it does not recognise is refused too. Use it before loading a checkpoint someone else made.
