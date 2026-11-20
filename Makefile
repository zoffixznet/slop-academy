# Repository operations: install, models, tests, dev servers. The product itself is the
# `slop` command (`./slop --help`). `make` or `make help` lists every target.

# Settings in a local .env (SLOP_CHAT_MODEL, SLOP_WEB_PORT, ...) apply to make targets too.
-include .env

UV       ?= uv
# Every uv command make runs installs the lock as it is and fails if pyproject.toml has changed
# without a new lock, instead of quietly re-locking. Re-lock on purpose with `uv lock`.
UV_LOCKED ?= 1
export UV_LOCKED
SLOP     := ./slop
PREFIX   ?= $(HOME)/.local
BINDIR   := $(PREFIX)/bin
LAUNCHER := $(CURDIR)/slop
PORT     ?= $(or $(SLOP_WEB_PORT),8420)

CHAT_MODEL  ?= $(or $(SLOP_CHAT_MODEL),ollama:slop-qwen3-4b-instruct)
EMBED_MODEL ?= $(or $(SLOP_EMBED_MODEL),slop-nomic-embed-text)
GUARD_MODEL ?= $(or $(SLOP_GUARD_MODEL),slop-llama-guard3)
MODELFILES  := $(wildcard ollama/*.Modelfile)
CPU_THREADS ?= $(shell echo $$(( $$(nproc 2>/dev/null || echo 4) / 2 )))

.DEFAULT_GOAL := help
BASELINE_SAMPLE ?= 40
# Parallel test processes: one per core, at most eight. Each worker imports the whole suite
# (several seconds, about half a gigabyte), and past eight the run stops getting shorter while
# the memory keeps growing. TEST_WORKERS=0 runs everything in one process.
TEST_WORKERS    ?= $(shell n=$$(nproc 2>/dev/null || echo 4); echo $$(( n < 8 ? n : 8 )))
PHOENIX_IMAGE   ?= arizephoenix/phoenix:version-20.23.0@sha256:c542e7de1dc1fdd0f938de337d44ebefa7266e91391eed6e7978523d7f6e1f2f
QDRANT_IMAGE    ?= qdrant/qdrant:v1.19.1@sha256:12364fe851b9f17356fc88189fc06d1b521262e04659ec7345975b00c9246a10
PHOENIX_DIR     := $(abspath $(or $(SLOP_DATA_DIR),data))/phoenix
DOCKER_IMAGE    ?= slop-academy:local
DOCKER_NETWORK  ?= bridge
COMPOSE         := docker compose -f docker-compose.yml \
                   $(if $(filter host,$(DOCKER_NETWORK)),-f docker-compose.host-network.yml)

.PHONY: help deps install install-cli uninstall-cli models models-cpu setup test test-fast coverage smoke browser e2e a11y \
        lint fmt docs-check release-check clean screenshots rebaseline dev-server adk-web qdrant-up qdrant-down \
        phoenix-up phoenix-down mutate docker-build docker-up docker-down docker-ingest docker-logs

help: ## List every target
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

deps: ## Check system tools (git, curl, make, uv, Ollama); on Linux, print and run the apt-get line for missing ones
	@missing=""; os=$$(uname -s 2>/dev/null); \
	for tool in git curl make; do command -v $$tool >/dev/null 2>&1 || missing="$$missing $$tool"; done; \
	command -v uv >/dev/null 2>&1 || echo "uv is missing. Install 0.12.5, its installer checked by hash: curl -LsSfo uv-installer.sh https://releases.astral.sh/github/uv/releases/download/0.12.5/uv-installer.sh && echo \"504511fbbbd811aeaba6738abc79408956b6c7da0ca35437b3dcc24a41efc111  uv-installer.sh\" | shasum -a 256 -c - && sh uv-installer.sh"; \
	if command -v ollama >/dev/null 2>&1; then :; \
	elif [ "$$os" = Darwin ]; then echo "Ollama is missing. Install the app from https://ollama.com/download"; \
	else echo "Ollama is missing. Install it with: curl -fsSL https://ollama.com/install.sh | sh"; fi; \
	if [ -z "$$missing" ]; then \
		echo "System tools present: git curl make"; \
	elif [ "$$os" = Darwin ]; then \
		echo "Missing system packages:$$missing"; \
		echo "Install them with: xcode-select --install (or brew install$$missing)"; \
	else \
		echo "Missing system packages:$$missing"; \
		echo "sudo apt-get install -y$$missing"; \
		if [ -z "$(DRY_RUN)" ]; then sudo apt-get install -y $$missing; fi; \
	fi

install: ## Create the virtualenv and install the locked dependencies, hashes checked (uv sync --locked)
	$(UV) sync --locked

install-cli: ## Put `slop` on your PATH: link PREFIX/bin/slop to ./slop (PREFIX=~/.local)
	@mkdir -p "$(BINDIR)"
	@target="$(BINDIR)/slop"; \
	if [ -L "$$target" ] && [ "$$(readlink "$$target")" = "$(LAUNCHER)" ]; then \
		echo "already installed: $$target -> $(LAUNCHER)"; \
	elif [ -e "$$target" ] || [ -L "$$target" ]; then \
		echo "refusing to overwrite $$target: it is not a link to $(LAUNCHER); remove it first" >&2; \
		exit 1; \
	else \
		ln -s "$(LAUNCHER)" "$$target" && echo "installed $$target -> $(LAUNCHER)"; \
	fi; \
	case ":$$PATH:" in *":$(BINDIR):"*) ;; \
		*) echo "warning: $(BINDIR) is not on your PATH; add it in your shell profile" >&2 ;; \
	esac

uninstall-cli: ## Remove the PREFIX/bin/slop link (only if it points at this checkout)
	@target="$(BINDIR)/slop"; \
	if [ -L "$$target" ] && [ "$$(readlink "$$target")" = "$(LAUNCHER)" ]; then \
		rm "$$target" && echo "removed $$target"; \
	elif [ -e "$$target" ] || [ -L "$$target" ]; then \
		echo "leaving $$target alone: it is not a link to $(LAUNCHER)" >&2; exit 1; \
	else \
		echo "nothing to remove: $$target does not exist"; \
	fi

models: ## Pull base models and create the budgeted model tags from ollama/*.Modelfile
	@for f in $(MODELFILES); do \
		base=$$(awk '/^FROM /{print $$2; exit}' $$f); \
		tag=$$(basename $$f .Modelfile); \
		echo "pulling $$base"; ollama pull $$base >/dev/null || exit 1; \
		echo "creating $$tag"; ollama create $$tag -f $$f >/dev/null || exit 1; \
	done

models-cpu: models ## Optional: CPU-only variants of the models (use with SLOP_OLLAMA_DEVICE=cpu)
	scripts/ollama-cpu-models.sh --threads $(CPU_THREADS) \
		$(patsubst ollama:%,%,$(CHAT_MODEL)) $(EMBED_MODEL) $(GUARD_MODEL)

setup: install models ## First-time bootstrap: install, models, fetch the docs, build the index
	$(SLOP) corpus fetch
	$(SLOP) ingest
	$(SLOP) doctor

test: ## Run unit and API tests in parallel (no network, no Ollama; TEST_WORKERS=0 for one process)
	$(UV) run pytest -q -n $(TEST_WORKERS) --dist worksteal

test-fast: ## The unit tests minus the slow ones (git worktrees, subprocesses, property tests), in parallel
	$(UV) run pytest -q -n $(TEST_WORKERS) --dist worksteal -m 'not slow and not smoke and not e2e'

coverage: ## Unit-test line and branch coverage per module: terminal table plus HTML under build/coverage/html
	@mkdir -p build/coverage
	$(UV) run pytest -q --cov --cov-report=term-missing:skip-covered --cov-report=html
	@echo "HTML report: build/coverage/html/index.html"

smoke: ## CLI end to end against real Ollama on the fixture corpus (temporary data dir)
	$(UV) run pytest -q -m smoke tests/smoke

browser: ## Install headless Chromium for make e2e and make screenshots (a quick no-op once it is there)
	$(UV) run playwright install chromium

e2e: browser ## Browser end to end (headless Chromium) against real Ollama (temporary data dir)
	$(UV) run pytest -q -m e2e tests/e2e

# Mutation testing over the core and the code around it (docs/mutation-testing.md; mutmut config in
# pyproject.toml). One mutmut run per module, MUTATE_WORKERS mutants at a time, each module
# stopped after MUTATE_TIMEOUT seconds. Memory is capped twice: every process gets an
# address-space limit of MUTATE_PROC_KB, so a mutant that turns a loop into an endless
# allocation fails on its own (one BLAS thread and two malloc arenas per process keep what idle
# threads reserve small), and each module run sits in a systemd user scope with
# MemoryMax=MUTATE_MEMORY and no swap where systemd-run is available. MUTATE narrows the run to
# mutant-name globs, one entry per module, several globs for one module joined with commas:
#   make mutate MUTATE='slop_academy.citations.*'
MUTATE ?= slop_academy.guardrails.checks.* \
          slop_academy.guardrails.policy.* \
          slop_academy.corpus.chunk.* \
          slop_academy.citations.* \
          slop_academy.evals.evaluators.* \
          slop_academy.store.retriever.x_rrf_fuse*,slop_academy.store.retriever.x_fuse_results*,slop_academy.store.retriever.x_source_filter* \
          slop_academy.evals.stats.* \
          slop_academy.evals.report.x_per_case_values*,slop_academy.evals.report.x_baseline_key*,slop_academy.evals.report.x_compare_to_baseline*,slop_academy.evals.report.x_regressions* \
          slop_academy.vram.* \
          slop_academy.evals.experiments.* \
          slop_academy.evals.history.* \
          slop_academy.screener.bank.* \
          slop_academy.engines.base.* \
          slop_academy.screener.graph.* \
          slop_academy.screener.session.* \
          slop_academy.evals.runner.* \
          slop_academy.corpus.manifest.* \
          slop_academy.corpus.fetch.* \
          slop_academy.corpus.load.* \
          slop_academy.store.ingest.* \
          slop_academy.explain.* \
          slop_academy.web.jobs.*
MUTATE_WORKERS ?= 2
MUTATE_MEMORY  ?= 6G
MUTATE_PROC_KB ?= 3000000
MUTATE_TIMEOUT ?= 2400
MUTATE_SCOPE   := systemd-run --user --scope --quiet -p MemoryMax=$(MUTATE_MEMORY) -p MemorySwapMax=0

mutate: ## Mutation testing of the core, one module at a time under a memory cap; MUTATE=globs, MUTATE_WORKERS, MUTATE_MEMORY, MUTATE_PROC_KB, MUTATE_TIMEOUT
	@mkdir -p build; : > build/mutmut.log; set -f; \
	export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2; \
	ulimit -v $(MUTATE_PROC_KB) || exit 1; \
	if $(MUTATE_SCOPE) true >/dev/null 2>&1; then cap="$(MUTATE_SCOPE)"; \
	else cap=""; echo "systemd-run is unavailable: only the per-process limit of $(MUTATE_PROC_KB) KB applies"; fi; \
	failed=0; \
	for module in $(MUTATE); do \
		globs=$$(echo "$$module" | tr , ' '); \
		echo "mutating $$globs"; \
		status=0; \
		$$cap timeout --kill-after=30 $(MUTATE_TIMEOUT) \
			$(UV) run mutmut run --max-children $(MUTATE_WORKERS) $$globs >> build/mutmut.log 2>&1 || status=$$?; \
		if [ $$status -eq 124 ]; then \
			echo "  stopped after $(MUTATE_TIMEOUT)s; the score covers the mutants it reached"; \
		elif [ $$status -ne 0 ]; then \
			echo "  mutmut exited with $$status (see build/mutmut.log)"; failed=1; \
		fi; \
	done; \
	$(UV) run python scripts/mutation_score.py --survivors $$(echo "$(MUTATE)" | tr , ' '); \
	exit $$failed

a11y: browser ## Accessibility audit of every screen: axe-core and keyboard checks in headless Chromium (no Ollama)
	$(UV) run pytest -q -m e2e tests/e2e/test_a11y_e2e.py

lint: ## Lint with ruff
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

fmt: ## Format with ruff
	$(UV) run ruff format src tests scripts
	$(UV) run ruff check --fix src tests scripts

# The tests that hold the docs to the code: cited paths and symbols, commands, links, page
# structure, solution notes, reading guides. They are part of `make test` as well.
DOCS_TESTS := $(sort $(wildcard tests/test_docs*.py tests/test_field_guide_*.py \
              tests/test_lab_pages_*.py)) tests/test_cli_reference.py tests/test_cookbook.py \
              tests/test_design_exercises.py tests/test_design_rationale.py \
              tests/test_failure_modes.py tests/test_first_hour.py \
              tests/test_framework_comparison.py tests/test_framework_verdicts.py \
              tests/test_glossary.py tests/test_reading_guides.py tests/test_release_check.py \
              tests/test_solution_notes.py tests/test_learning_path.py tests/test_walkthroughs.py

docs-check: ## Docs only: wording, em-dash, link and anchor scan, then the docs tests
	$(UV) run python scripts/release_check.py
	$(UV) run pytest -q $(DOCS_TESTS)

release-check: lint ## Lint, the docs and commit-message scan, the docs tests, then the rest of the unit suite
	$(UV) run python scripts/release_check.py --commits
	$(UV) run pytest -q $(DOCS_TESTS)
	$(UV) run pytest -q $(addprefix --ignore=,$(DOCS_TESTS))

clean: ## Remove caches and build artifacts (never the data dir)
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +

rebaseline: ## Re-record evals/baseline.json with the configured judge (chain on the full golden and golden-hard sets, then every engine on BASELINE_SAMPLE golden cases and the red team)
	$(SLOP) eval run -e chain --save-baseline -x rebaseline --note "chain, full golden set"
	$(SLOP) eval run -e chain -d golden-hard --save-baseline -x rebaseline --note "chain, golden-hard"
	$(SLOP) compare -n $(BASELINE_SAMPLE) --save-baseline -x rebaseline --note "all engines, $(BASELINE_SAMPLE) golden cases + red team"

HARD_ENGINES ?= chain langgraph pydantic-ai adk lc-agent

.PHONY: rebaseline-hard
rebaseline-hard: ## Re-record the hard-set baselines: every engine on all of golden-hard and redteam-v2 (one engine at a time)
	for e in $(HARD_ENGINES); do \
		$(SLOP) compare -e $$e -d golden-hard -d redteam-v2 --save-baseline -x hard-baselines \
			--note "$$e, full golden-hard and redteam-v2" || exit 1; \
	done

screenshots: browser ## Regenerate the README screenshots (headless browser, scratch data dir removed afterwards)
	$(UV) run python scripts/screenshots.py --out docs/assets

dev-server: ## Run the web app with auto-reload on http://127.0.0.1:8420 (PORT=... to change)
	$(UV) run uvicorn slop_academy.web.app:create_app --factory --reload \
		--reload-dir src/slop_academy --host 127.0.0.1 --port $(PORT) --timeout-graceful-shutdown 3

adk-web: ## Open the ADK dev UI on the study workflow (http://localhost:8000)
	$(UV) run adk web --session_service_uri memory:// --artifact_service_uri memory:// \
		src/slop_academy/engines/adk/web

phoenix-up: ## Start Arize Phoenix in docker, bound to localhost (UI and OTLP on http://localhost:6006; traces kept under the data dir)
	mkdir -p "$(PHOENIX_DIR)"
	docker run -d --name slop-phoenix -p 127.0.0.1:6006:6006 -p 127.0.0.1:4317:4317 \
		-e PHOENIX_WORKING_DIR=/mnt/data -v "$(PHOENIX_DIR):/mnt/data" $(PHOENIX_IMAGE)
	@echo "Phoenix is starting at http://localhost:6006 (localhost only); set SLOP_TRACING=phoenix to send traces"

phoenix-down: ## Stop and remove the Phoenix docker container (traces stay under the data dir)
	-docker rm -f slop-phoenix

qdrant-up: ## Start a Qdrant server in docker, bound to localhost (then set SLOP_QDRANT_URL=http://localhost:6333)
	docker run -d --name slop-qdrant -p 127.0.0.1:6333:6333 -v slop-qdrant:/qdrant/storage $(QDRANT_IMAGE)

qdrant-down: ## Stop and remove the Qdrant docker container
	-docker rm -f slop-qdrant

docker-build: ## Build the app image (DOCKER_IMAGE=slop-academy:local); runs the CLI and `slop serve`
	docker build -t $(DOCKER_IMAGE) .

docker-up: ## Start the app, Qdrant and Phoenix with docker compose on 127.0.0.1 (DOCKER_NETWORK=host on Linux: see docs/deploying.md)
	$(COMPOSE) up -d --build
	@echo "Slop Academy: http://127.0.0.1:$(PORT)  Phoenix: http://127.0.0.1:6006"
	@echo "First run: make docker-ingest$(if $(filter host,$(DOCKER_NETWORK)), DOCKER_NETWORK=host) to fetch the docs and build the index"

docker-ingest: ## Fetch the docs and build the index inside the compose stack (needs Ollama on the host)
	$(COMPOSE) run --rm app corpus fetch
	$(COMPOSE) run --rm app ingest

docker-down: ## Stop the compose stack (the named volumes keep the index, progress and traces)
	$(COMPOSE) down

docker-logs: ## Follow the compose stack's logs
	$(COMPOSE) logs -f

GOLDEN_ENGINES ?= chain langgraph pydantic-ai adk lc-agent
.PHONY: rebaseline-golden
rebaseline-golden: ## Re-record every engine's baseline on the full golden set (one engine at a time; GOLDEN_ENGINES=... to narrow)
	for e in $(GOLDEN_ENGINES); do \
		$(SLOP) compare -e $$e -d golden --save-baseline -x full-golden-baselines \
			--note "$$e, full golden set" || exit 1; \
	done
