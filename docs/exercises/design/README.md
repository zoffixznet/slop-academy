# System-design exercises

Six design questions of the kind a senior AI-engineering interview asks, each grounded in this
repository. You get a prompt with explicit constraints (traffic, a latency budget, a VRAM or
cost ceiling, a compliance need), the list of things a good answer has to cover, the
trade-offs a strong candidate names unprompted, and a section on how this project's own
design relates to the question, with pointers into the code. A separate solution note for
each gives one worked design with the arithmetic, the alternatives it was chosen over, and
the questions an interviewer pushes on next.

The [debugging exercises](../README.md) start from a symptom and the
[code-review exercises](../review/README.md) start from a diff. These start from a blank page
and a set of constraints, which is the part of the job that does not show up in a test suite.

| # | Exercise | Constraint that decides it | Ground truth in this repo | Solution |
| --- | --- | --- | --- | --- |
| 01 | [A RAG service for a 50-person team](01-rag-service-for-a-team.md) | peak traffic against one GPU; documents stay on the network | the retriever, the citation checks, the job queue, the evals | [note](solutions/01-rag-service-for-a-team.md) |
| 02 | [Evals as a CI gate](02-evals-as-a-ci-gate.md) | 15 minutes of CI, no GPU, a false-positive budget | the paired bootstrap, the baseline, the experiment records | [note](solutions/02-evals-as-a-ci-gate.md) |
| 03 | [A guardrail layer for a customer-facing agent](03-guardrails-for-a-customer-agent.md) | a latency budget per check; PCI and residency rules | the three guard stages, the hook points, the red-team sets | [note](solutions/03-guardrails-for-a-customer-agent.md) |
| 04 | [Multi-tenant vector storage](04-multi-tenant-vector-storage.md) | 400 million chunks, strict isolation, provable deletion | the vector store wrapper, the source filter, the ingest rules | [note](solutions/04-multi-tenant-vector-storage.md) |
| 05 | [An agent platform choice across four frameworks](05-agent-platform-choice.md) | durable pauses for approval, two providers, an 18-month horizon | the five engines behind one interface, the screener graph | [note](solutions/05-agent-platform-choice.md) |
| 06 | [Cost-bounded serving on a fixed GPU](06-serving-on-a-fixed-gpu.md) | 18 GB of VRAM, ten concurrent users, no spill to CPU | the VRAM estimate, the derived model tags, the single-worker queue | [note](solutions/06-serving-on-a-fixed-gpu.md) |

They are independent; 01 and 06 share the most ground, and 02 is the one to do first if you
have not run `./slop eval diff` yet.

## How to do one

1. Read the prompt and the constraints only. Set a timer for 45 minutes.
2. Write the design the way you would at a whiteboard: the components, the data flow, the
   numbers (every constraint in the prompt should turn into a number somewhere in your
   answer), what you would measure, and what you would cut first if the budget halved.
3. Only then read "What a good answer must cover" and "Trade-offs a strong candidate names",
   and mark what you missed.
4. Read "How this repository's design relates" with the code open. Each pointer is a place
   where this project made the same decision under its own constraints (one user, one GPU, a
   fixed budget); the question is which of those choices survive the exercise's constraints
   and which have to change.
5. Compare with the solution note. It is one defensible design, not the answer key: a
   different design that covers the same points with its own numbers is just as good.
   Answer the interviewer follow-ups out loud before reading the responses.

Pointers come in two forms, the same as in the [design rationale](../../design-rationale.md):
`src/slop_academy/store/retriever.py:rrf_fuse` names a symbol in a file (dotted for methods
and nested functions) and a plain path names a file. `tests/test_design_exercises.py` checks
that every pointer on these pages still resolves and that every page keeps its parts.

## What the interviewer is listening for

- Arithmetic before architecture. Requests per second times seconds per request against the
  number of things that can run at once decides most of the design; a candidate who skips it
  is designing a different system than the one asked for.
- The constraint that decides. Each prompt has one constraint that rules out the obvious
  design (a compliance rule that forbids a hosted model, a GPU that cannot hold two models,
  a CI runner without a GPU). Name it early.
- Measurement. "How would you know it worked" and "how would you know it broke" are part of
  the design, not a follow-up. The evals, traces and verdict logs this repository records
  are the concrete form of that answer.
- Failure modes by name. The [failure-modes catalogue](../../field-guide/failure-modes.md)
  has the shapes that recur (paraphrased quotes, refusals that were retrieval failures, tool
  calls the model skipped, judge optimism, injections the regexes miss); a design that does
  not say where each one lands is incomplete.
- What you would not build. Every solution note cuts something. Saying what you leave out
  and why is worth as much as what you include.
