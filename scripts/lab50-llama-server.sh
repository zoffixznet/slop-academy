#!/usr/bin/env sh
# Start llama.cpp's llama-server on the GGUF file behind an Ollama tag, with every
# memory-relevant flag set explicitly so a run can be repeated and nothing is sized to
# whatever memory happens to be free.
#
#   LLAMA_SERVER=/path/to/llama-server scripts/lab50-llama-server.sh [more llama-server flags]
#
# Environment:
#   LLAMA_SERVER   the llama-server binary (required; the release tarball's, or a local build)
#   LLAMA_MODEL    GGUF path (default: the FROM line of `ollama show --modelfile $LLAMA_TAG`)
#   LLAMA_TAG      Ollama tag whose GGUF to serve (default slop-qwen3-4b-instruct)
#   LLAMA_ALIAS    model name the API answers to (default qwen3-4b-instruct)
#   LLAMA_CTX      context per slot, tokens (default 8192, the Modelfile's num_ctx)
#   LLAMA_SLOTS    parallel slots (default 1, as Ollama's OLLAMA_NUM_PARALLEL default)
#   LLAMA_KV       KV cache type for K and V (default f16; q8_0 halves it, q4_0 quarters it)
#   LLAMA_UNIFIED  1 to share one KV pool across slots (-kvu) instead of a fixed share per slot
#   LLAMA_CACHE_RAM host-memory prompt cache in MiB (default 0: off, so a prompt is reused only
#                  from the slot that last processed it, as under Ollama, and host memory stays
#                  flat; the server's own default is 8192, which grows by one KV cache per
#                  distinct prompt and makes repeated prompts skip prefill)
#   LLAMA_PORT     port (default 8080)
#
# Extra flags are appended, so `--cache-reuse 256` can be added per run.
set -eu
: "${LLAMA_SERVER:?set LLAMA_SERVER to the llama-server binary}"
LLAMA_TAG=${LLAMA_TAG:-slop-qwen3-4b-instruct}
LLAMA_MODEL=${LLAMA_MODEL:-$(ollama show --modelfile "$LLAMA_TAG" | sed -n 's/^FROM //p' | head -1)}
LLAMA_ALIAS=${LLAMA_ALIAS:-qwen3-4b-instruct}
LLAMA_CTX=${LLAMA_CTX:-8192}
LLAMA_SLOTS=${LLAMA_SLOTS:-1}
LLAMA_KV=${LLAMA_KV:-f16}
LLAMA_CACHE_RAM=${LLAMA_CACHE_RAM:-0}
LLAMA_PORT=${LLAMA_PORT:-8080}
[ -r "$LLAMA_MODEL" ] || { echo "cannot read $LLAMA_MODEL" >&2; exit 1; }

set -- \
    -m "$LLAMA_MODEL" --alias "$LLAMA_ALIAS" --host 127.0.0.1 --port "$LLAMA_PORT" \
    -ngl 99 --fit off -c $((LLAMA_CTX * LLAMA_SLOTS)) -np "$LLAMA_SLOTS" \
    -fa on -ctk "$LLAMA_KV" -ctv "$LLAMA_KV" --cache-ram "$LLAMA_CACHE_RAM" --jinja --metrics "$@"
if [ "${LLAMA_UNIFIED:-0}" = 1 ]; then set -- -kvu "$@"; fi
echo "llama-server $*" >&2
exec "$LLAMA_SERVER" "$@"
