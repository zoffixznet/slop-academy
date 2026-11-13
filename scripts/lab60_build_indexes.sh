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
#   answer <index>     one end-to-end run (chain engine) on <index>: plain, ctx, late or raptor
#   answers <index>    `answer plain`, then `answer <index>`
#
# Every collection lives in the same data dir (SLOP_DATA_DIR), so `slop eval diff` sees every
# run; each ingest report is kept under $LAB60_OUT as JSON for the cost table
# (scripts/lab60_report.py). Phases are safe to repeat: an ingest that already happened
# writes nothing and keeps the first report (the one with the build's cost), a failed one
# leaves no report behind, and the context lines and summaries come from the cache.
set -euo pipefail

phase=${1:?phase}
shift || true
out=${LAB60_OUT:-${SLOP_DATA_DIR:-data}/lab60}
mkdir -p "$out"
checkpoint=${LAB60_CHECKPOINT:-nomic-ai/nomic-embed-text-v1.5}
engine=${LAB60_ENGINE:-chain}
# The two transforms that call the chat model only write for documents golden-hard can
# retrieve (SLOP_TRANSFORM_SCOPE); the rest go in plain, and the eval's scope filters them out.
scope=${LAB60_SCOPE-golden-hard}
sources=(langchain pydantic-ai adk field-guide repo)

ingest() { # <report name> [slop ingest args...]
  local name=$1 report=$out/ingest-$1.json
  shift
  # The report lands only once the ingest finished, so `ctx` never counts a failed source
  # as done; a repeat that wrote nothing is filed under repeats/ and the first report stays.
  uv run slop ingest --json "$@" >"$report.tmp"
  if [ -s "$report" ] && python3 - "$report.tmp" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
sys.exit(0 if r["chunks_written"] == 0 and r["transform_calls"] == 0 else 1)
PY
  then
    mkdir -p "$out/repeats"
    mv "$report.tmp" "$out/repeats/ingest-$name-$(date +%Y%m%dT%H%M%S).json"
    echo "ingest $name: nothing new, keeping $report" >&2
  else
    mv "$report.tmp" "$report"
  fi
  python3 - "$report" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
t = r["timings"]
print(
    "transform=%s calls=%s written=%s collection=%s transform_s=%s embed_s=%s total_s=%s"
    % (r["transform"], r["transform_calls"], r["chunks_written"], r["collection_chunks"],
       t.get("transform", 0), t.get("embed", 0), r["seconds"]),
    file=sys.stderr,
)
PY
}

retrieval() { # <experiment> <note> [env...]
  local name=$1 note=$2
  shift 2
  env "$@" uv run slop eval run -d golden-hard --retrieval-only -x "$name" --note "$note"
}

answer() { # <index>: one end-to-end run on that index, with the settings it was built with
  local which=$1 note
  local extra=()
  case $which in
    plain) note="default index" ;;
    ctx) extra=(SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 "SLOP_TRANSFORM_SCOPE=$scope") ;;
    late) extra=(SLOP_COLLECTION=lab60-late SLOP_CHUNK_TRANSFORM=late-v1 SLOP_EMBED_PROVIDER=st "SLOP_EMBED_MODEL=$checkpoint") ;;
    raptor) extra=(SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 "SLOP_TRANSFORM_SCOPE=$scope" SLOP_SUMMARY_NODES=expand) ;;
    *) echo "unknown index $which" >&2; exit 2 ;;
  esac
  env "${extra[@]}" uv run slop eval run -d golden-hard -e "$engine" -x "lab60-$which-answers" \
    --note "$engine, ${note:-$which index}"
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
    export SLOP_COLLECTION=lab60-ctx SLOP_CHUNK_TRANSFORM=contextual-v1 SLOP_TRANSFORM_SCOPE=$scope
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
    export SLOP_COLLECTION=lab60-raptor SLOP_CHUNK_TRANSFORM=raptor-v1 SLOP_TRANSFORM_SCOPE=$scope
    ingest raptor
    retrieval lab60-raptor "raptor-v1, summary nodes kept in the results"
    retrieval lab60-raptor-expand "raptor-v1, summary hits replaced by their children" SLOP_SUMMARY_NODES=expand
    retrieval lab60-raptor-hide "raptor-v1, leaves only" SLOP_SUMMARY_NODES=hide
    ;;
  answer)
    answer "${1:?index: plain, ctx, late or raptor}"
    ;;
  answers)
    which=${1:?index: ctx, late or raptor}
    answer plain
    answer "$which"
    ;;
  *)
    echo "unknown phase $phase" >&2
    exit 2
    ;;
esac
