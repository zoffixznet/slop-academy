# Slop Academy front door. `make` or `make help` lists every target.

# Settings in a local .env (SLOP_CHAT_MODEL, SLOP_OLLAMA_DEVICE, ...) apply to make targets too.
-include .env

UV       ?= uv
SLOP     := $(UV) run slop
ENGINE   ?= chain
LIMIT    ?=
Q        ?=
DATASET  ?= golden

CHAT_MODEL  ?= $(or $(SLOP_CHAT_MODEL),ollama:slop-qwen3-4b-instruct)
EMBED_MODEL ?= $(or $(SLOP_EMBED_MODEL),slop-nomic-embed-text)
GUARD_MODEL ?= $(or $(SLOP_GUARD_MODEL),slop-llama-guard3)
MODELFILES  := $(wildcard ollama/*.Modelfile)
CPU_THREADS ?= $(shell echo $$(( $$(nproc 2>/dev/null || echo 4) / 2 )))

.DEFAULT_GOAL := help
.PHONY: help deps install models models-cpu corpus ingest doctor vram ask study screener progress search \
        test smoke eval redteam compare lint fmt clean qdrant-up qdrant-down adk-web

help: ## List every target
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

deps: ## Check system tools (git, curl, make); print and run the apt-get line if any are missing
	@missing=""; \
	for tool in git curl make; do command -v $$tool >/dev/null 2>&1 || missing="$$missing $$tool"; done; \
	command -v uv >/dev/null 2>&1 || echo "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; \
	command -v ollama >/dev/null 2>&1 || echo "Ollama is missing. Install it with: curl -fsSL https://ollama.com/install.sh | sh"; \
	if [ -n "$$missing" ]; then \
		echo "Missing system packages:$$missing"; \
		echo "sudo apt-get install -y$$missing"; \
		if [ -z "$(DRY_RUN)" ]; then sudo apt-get install -y $$missing; fi; \
	else \
		echo "System tools present: git curl make"; \
	fi

install: ## Create the virtualenv and install pinned dependencies (uv sync)
	$(UV) sync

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

corpus: ## Fetch the pinned documentation sources into the data dir
	$(SLOP) corpus fetch

ingest: ## Chunk, embed and index the fetched docs (only changed docs are re-embedded)
	$(SLOP) ingest

doctor: ## Check Ollama, models, vector store and data dir
	$(SLOP) doctor

vram: ## Estimate the models' VRAM and check it against SLOP_VRAM_BUDGET_MB
	$(SLOP) vram

ask: ## Ask one question: make ask Q="..." [ENGINE=chain]
	@test -n "$(Q)" || { echo 'usage: make ask Q="your question" [ENGINE=chain]'; exit 2; }
	$(SLOP) ask --engine $(ENGINE) "$(Q)"

search: ## Show hybrid retrieval results: make search Q="..."
	@test -n "$(Q)" || { echo 'usage: make search Q="your query"'; exit 2; }
	$(SLOP) search "$(Q)"

study: ## Start the interactive study REPL [ENGINE=chain]
	$(SLOP) study --engine $(ENGINE)

screener: ## Start (or resume) a mock screener session
	$(SLOP) screener

progress: ## Show per-topic screener scores and weak spots
	$(SLOP) progress

test: ## Run unit tests (no network, no Ollama)
	$(UV) run pytest -q

smoke: ## End-to-end run against real Ollama on the fixture corpus (temporary data dir)
	$(UV) run pytest -q -m smoke tests/smoke

eval: ## Run the golden eval set on one engine: make eval [ENGINE=chain] [LIMIT=5]
	$(SLOP) eval run --engine $(ENGINE) --dataset $(DATASET) $(if $(LIMIT),--limit $(LIMIT))

redteam: ## Run the guardrail red-team set on one engine
	$(SLOP) eval run --engine $(ENGINE) --dataset redteam $(if $(LIMIT),--limit $(LIMIT))

compare: ## Run every engine over the eval sets and write a comparison report [LIMIT=5]
	$(SLOP) compare $(if $(LIMIT),--limit $(LIMIT))

lint: ## Lint with ruff
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

fmt: ## Format with ruff
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

clean: ## Remove caches and build artifacts (never the data dir)
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +

adk-web: ## Open the ADK dev UI on the study workflow (http://localhost:8000)
	$(UV) run adk web --session_service_uri memory:// --artifact_service_uri memory:// \
		src/slop_academy/engines/adk/web

qdrant-up: ## Start a Qdrant server in docker (then set SLOP_QDRANT_URL=http://localhost:6333)
	docker run -d --name slop-qdrant -p 6333:6333 -v slop-qdrant:/qdrant/storage qdrant/qdrant:v1.19.1

qdrant-down: ## Stop and remove the Qdrant docker container
	-docker rm -f slop-qdrant
