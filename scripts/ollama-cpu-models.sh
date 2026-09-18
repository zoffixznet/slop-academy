#!/bin/sh
# Create CPU-only variants of Ollama models: <name>-cpu:<tag>, built FROM the original
# with num_gpu 0, so they never take VRAM. Variants share the original's weights on disk.
#
#   scripts/ollama-cpu-models.sh [--threads N] model [model ...]
#
# Use them by setting SLOP_OLLAMA_DEVICE=cpu; the app maps each configured model to its
# -cpu variant.
set -eu

threads=""
if [ "${1:-}" = "--threads" ]; then
    threads="$2"
    shift 2
fi
[ "$#" -gt 0 ] || { echo "usage: $0 [--threads N] model [model ...]" >&2; exit 2; }

tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

for model in "$@"; do
    name=${model%%:*}
    tag=${model#*:}
    [ "$tag" = "$model" ] && tag=latest
    variant="$name-cpu:$tag"
    {
        echo "FROM $model"
        echo "PARAMETER num_gpu 0"
        [ -n "$threads" ] && echo "PARAMETER num_thread $threads"
    } > "$tmp"
    echo "creating $variant (from $model, CPU only${threads:+, $threads threads})"
    ollama create "$variant" -f "$tmp" >/dev/null
done
