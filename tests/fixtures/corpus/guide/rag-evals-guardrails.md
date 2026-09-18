# Retrieval-augmented generation

RAG retrieves passages from a document index and gives them to the model as context, so answers can
cite sources instead of relying on the model's memory.

## Chunking

Documents are split on markdown headers first, keeping the heading path as metadata, then split by
size with some overlap so that a sentence cut at a boundary still appears whole in one chunk.

## Hybrid search

Dense embeddings capture meaning, while sparse BM25 vectors match exact terms such as API names.
Hybrid search runs both and merges the rankings with reciprocal rank fusion (RRF): each document
scores the sum of 1 / (k + rank) over the rankings, with k usually 60. A cross-encoder reranker can
reorder the fused candidates afterwards.

## Vector databases

Qdrant stores dense and sparse vectors in one collection with named vectors and payloads. It can run
embedded in-process with on-disk storage, or as a server, with the same client API. Alternatives
include Chroma, pgvector and Pinecone.

# Evaluating LLM applications

A golden dataset pairs questions with expected sources and key points. Retrieval is measured with
hit rate at k, recall at k and mean reciprocal rank (MRR). Generation is measured with deterministic
checks (schema validity, citation validity, refusal correctness) plus an LLM judge for faithfulness
and coverage.

## LLM-as-judge pitfalls

Judges show position bias, verbosity bias and self-preference, favouring text produced by the same
model. Calibrate the judge against a small set of human labels and prefer a different, stronger
model as judge when possible.

# Guardrails

Guardrails check input and output. Input checks cover length limits, prompt injection, topic scope
and PII redaction. Output checks cover schema validity, citation grounding, PII leaks and system
prompt leaks, detected with a canary token planted in the system prompt.

## Indirect prompt injection

Retrieved documents are untrusted. An attacker can plant instructions in a web page or document that
the system later retrieves. Delimit retrieved text clearly, scan it for instructions aimed at the
model, and never let it change the system's rules.
