#!/usr/bin/env bash
# Lab 60: build one index per chunk transform and score each on golden-hard.
#
# Usage: scripts/lab60_build_indexes.sh <phase> [sources...]
#   plain              the default index (no transform) and its retrieval run
#   late               late chunking through the in-process checkpoint, then its run
#   ctx [source...]    contextual retrieval, one `slop ingest -s` per source given (all
#                      sources when none), then its retrieval run once every source is in
#   raptor             the per-document summary tree, then three runs: summaries kept,
#                      expanded into their children, hidden
#   answers <index>    the end-to-end runs (chain engine) on the plain index and on <index>
#                      (ctx, late or raptor)
#
# Every collection lives in the same data dir (SLOP_DATA_DIR), so `slop eval diff` sees every
# run; each ingest report is kept under $LAB60_OUT as JSON for the cost table
# (scripts/lab60_report.py). Phases are safe to repeat: an ingest that already happened
# writes nothing, and the context lines and summaries come from the cache.
set -euo pipefail

phase=${1:?phase}
shift || true
out=${LAB60_OUT:-${SLOP_DATA_DIR:-data}/lab60}
mkdir -p "$out"
checkpoint=${LAB60_CHECKPOINT:-nomic-ai/nomic-embed-text-v1.5}
engine=${LAB60_ENGINE:-chain}
sources=(langchain pydantic-ai adk field-guide repo)

ingest() { # <report name> [slop ingest args...]
  local name=$1
  shift
  uv run slop ingest --json "$@" | tee "$out/ingest-$name.json" | python3 -c '
import json, sys
r = json.load(sys.stdin)
t = r["timings"]
print(f"transform={r[\"transform\"]} calls={r[\"transform_calls\"]} written={r[\"chunks_written\"]} "
      f"collection={r[\"collection_chunks\"]} transform_s={t.get(\"transform\", 0)} embed_s={t.get(\"embed\", 0)} "
      f"total_s={r[\"seconds\"]}", file=sys.stderr)'
}

retrieval() { # <experiment> <note> [env...]
  local name=$1 note=$2
  shift 2
  env "$@" uv run slop eval run -d golden-hard --retrieval-only -x "$name" --note "$note"
}

case $phase in
  plain)
    ingest plain
    retrieval lab60-plain "default index, no transform"
    ;;
  late)
    export SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1
    export SLOP_EMBED_PROVIDER=st SLOP_EMBED_MODEL=$checkpoint
    ingest late
    retrieval lab60-late "late chunking, $checkpoint in process, whole-document windows"
    ;;
  ctx)
    export SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1
    todo=("$@")
    [ ${#todo[@]} -eq 0 ] && todo=("${sources[@]}")
    for src in "${todo[@]}"; do
      ingest "ctx-$src" -s "$src"
    done
    done_all=true
    for src in "${sources[@]}"; do
      [ -f "$out/ingest-ctx-$src.json" ] || done_all=false
    done
    if $done_all; then
      retrieval lab60-ctx "contextual-v1, one context line per chunk from the chat model"
    fi
    ;;
  raptor)
    export SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1
    ingest raptor
    retrieval lab60-raptor "raptor-v1, summary nodes kept in the results"
    retrieval lab60-raptor-expand "raptor-v1, summary hits replaced by their children" SLOP_SUMMARY_NODES=expand
    retrieval lab60-raptor-hide "raptor-v1, leaves only" SLOP_SUMMARY_NODES=hide
    ;;
  answers)
    which=${1:?index: ctx, late or raptor}
    uv run slop eval run -d golden-hard -e "$engine" -x lab60-plain-answers --note "$engine, default index"
    case $which in
      ctx) extra=(SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1) ;;
      late) extra=(SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st "SLOP_EMBED_MODEL=$checkpoint") ;;
      raptor) extra=(SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 SLOP_SUMMARY_NODES=expand) ;;
      *) echo "unknown index $which" >&2; exit 2 ;;
    esac
    env "${extra[@]}" uv run slop eval run -d golden-hard -e "$engine" -x "lab60-$which-answers" --note "$engine, $which index"
    ;;
  *)
    echo "unknown phase $phase" >&2
    exit 2
    ;;
esac
