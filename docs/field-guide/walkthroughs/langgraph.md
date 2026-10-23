# Walkthrough: the `langgraph` engine

The same question as the [chain walkthrough](chain.md), through
`src/slop_academy/engines/langgraph_rag.py:LangGraphEngine`: a LangGraph `StateGraph` doing
corrective RAG. Retrieval is graded by the model, a weak round rewrites the query and searches
again (at most `MAX_REWRITES` = 2 times), and a badly cited answer loops back to `generate`
through a conditional edge instead of a Python `for` loop.

```sh
uv run python scripts/capture_trace.py langgraph \
  "How do you pause a LangGraph graph to wait for human input, and how do you resume it?"
```

## The graph

```text
START -> input_guard -(ok)-> retrieve -> grade_documents -(>=2 relevant)-> generate -> validate -(ok)-> output_guard -> END
              |(blocked)-> END            |(<2, rewrites left)-> rewrite_query -> retrieve      |(retry)-> generate
                                          |(0 relevant, no rewrites left)-> refuse -> END        |(fail)-> END
```

The wiring is `src/slop_academy/engines/langgraph_rag.py:_build_graph`; the routing functions
are `LangGraphEngine._route_input_guard`, `LangGraphEngine._route_grade` and
`LangGraphEngine._route_validate`. `src/slop_academy/engines/langgraph_rag.py:mermaid` draws
the same layout. Run-scoped objects (the `RunState`) are not graph state: they arrive through
`context=RunContext(run)` and each node reads them with
`src/slop_academy/engines/langgraph_rag.py:_run`.

## The trace

```text
engine.answer                         0ms  3792ms  status=answered llm_calls=2 retries=0
  LangGraph                           0ms  3791ms
    input_guard                       1ms     1ms
      _route_input_guard              2ms     0ms
    retrieve                          2ms   102ms
    grade_documents                 105ms   979ms
      RunnableSequence > ChatOllama 111ms   965ms  prompt=1276 completion=62 tokens
      _route_grade                 1083ms     0ms
    generate                       1084ms  2705ms
      RunnableSequence > ChatOllama 1086ms 2694ms  prompt=1095 completion=290 tokens
    validate                       3790ms     1ms
      _route_validate              3790ms     0ms
    output_guard                   3791ms     0ms
  guard.input                         2ms     0ms  all pass
  retrieval                           2ms   100ms  k=5 hits=5
  guard.context                     103ms     1ms  indirect_injection: pass
  guard.output                     3791ms     0ms  all pass
```

One thing to notice before the steps: the app's own spans (`guard.input`, `retrieval`,
`guard.context`, `guard.output`) are not nested under the graph node that ran them. The
LangChain instrumentor records LangGraph nodes from LangChain callbacks without making them
the active OpenTelemetry span, so anything opened with the plain OpenTelemetry API inside a
node attaches to the nearest real parent, `engine.answer`. Line them up by start time:
`retrieval` at +2 ms is the work inside the `retrieve` node at +2 ms.

1. **`input_guard`** runs `RunState.guard_input` (the same checks as every engine) and writes
   the redacted question into the graph state as `query`. **`_route_input_guard`** shows up as
   its own child span: every conditional edge is a traced runnable, which makes routing
   decisions visible in a waterfall. Here it returned `ok`.
2. **`retrieve`** searches with `state["query"]`, applies the context guard, and returns only
   this round's kept chunks and best dense score. `pool` and `top_dense` are declared with
   reducers in `GraphState` (`src/slop_academy/engines/langgraph_rag.py:_merge_chunks`, deduped
   by id with earlier rounds first, and `src/slop_academy/engines/langgraph_rag.py:_higher`), so
   LangGraph folds each round into the state; the node never reads the old pool. Same five
   chunks as the chain engine, since the query is the same.
3. **`grade_documents`** is the first model call: `GRADE_SYSTEM_PROMPT` plus all five chunks,
   structured to `DocGrade` (a list of relevant ids). One call grades the whole pool, so the
   cost stays flat as `top_k` grows. The model kept four and dropped the field guide's screener
   section (`bb0ad206d350`), a reasonable call: it describes this repository's screener, not
   how LangGraph pauses. Ids the model invents are filtered against the pool. This node is also
   where `run.retrieved` is set to the whole merged pool, until `generate` narrows it.
4. **`_route_grade`** saw four relevant chunks (two or more), so it went straight to
   `generate`. With fewer than two, the trace would show `rewrite_query` (a third, small model
   call producing a new search query), then `retrieve` and `grade_documents` again, and
   `usage.retries` would count the rewrite.
5. **`generate`** is the second model call: the shared system prompt and only the four graded
   chunks. Narrowing the context is visible in the token counts: 1095 prompt tokens here
   against 1423 for the chain engine's five chunks. `run.retrieved` is set to exactly those
   four, so citations are checked against what the model saw.
6. **`validate`** ran `citation_problems` on the answer: three verbatim quotes, no problems,
   `_route_validate` returned `ok`. On a problem it would append the raw reply and
   `retry_feedback` to `feedback` in the state and route back to `generate` (step
   `generate_retry`), up to `SLOP_OUTPUT_RETRIES` times.
7. **`output_guard`** calls `RunState.finish`, which opens `guard.output`. The node itself
   takes 0 ms; the guard span beside it holds the work.

## The prompts the model saw

Grading call:

```text
[system]  You grade retrieved documentation excerpts for relevance to a question.
          Look at each excerpt in the <documents> block and decide which ones actually help
          answer the question below. ... Return the ids of the relevant excerpts only.
[human]   <documents> ... five <doc> blocks ... </documents>

          Question: How do you pause a LangGraph graph to wait for human input, ...
-> {"relevant_ids": ["f7a79741749c", "6499edefdaa4", "871a113aba35", "7a4e8569d756"]}
```

Generation call: identical in shape to the chain engine's (shared system prompt with the
canary, `<documents>` with the four graded chunks, the question), schema in Ollama's
`format`. On a citation retry the `feedback` placeholder adds the rejected reply and the
rejection message.

## Guard verdicts

The same eleven checks as the chain engine, all `pass`. The context guard runs once per
`retrieve` visit, so a run with rewrites records one `indirect_injection` verdict per round.

## Where the time went

| Part | Time | Share |
|---|---|---|
| Input guard and routing | about 2 ms | 0% |
| Retrieval | 100 ms | 3% |
| Grading call (62 completion tokens) | 965 ms | 25% |
| Generation call (290 completion tokens) | 2694 ms | 71% |
| Validate, output guard | about 1 ms | 0% |
| Total | 3792 ms | |

The grading call is the price of corrective RAG: about a second on top of the chain engine
here, mostly prompt reading since it writes only a short list of ids. It bought a smaller
generation prompt, which barely paid back on this question (2694 ms versus 2850 ms). On a
question where retrieval is weak, each rewrite round adds a rewrite call, a retrieval and
another grading call, roughly 1.5 s each at these sizes, before generation starts.

## Changing the behaviour

- **How picky grading is:** `src/slop_academy/engines/langgraph_rag.py:GRADE_SYSTEM_PROMPT`
  and the `>= 2` threshold in `LangGraphEngine._route_grade`.
- **How many rewrite rounds:** `src/slop_academy/engines/langgraph_rag.py:MAX_REWRITES`.
  `src/slop_academy/engines/langgraph_rag.py:recursion_limit` derives the step budget from it
  and from `SLOP_OUTPUT_RETRIES`, so raising either raises the limit; `RECURSION_LIMIT` (25) is
  only the floor.
- **What a rewrite looks like:** `src/slop_academy/engines/langgraph_rag.py:REWRITE_SYSTEM_PROMPT`.
- **What happens when nothing is relevant:** `LangGraphEngine._refuse_node` and
  `src/slop_academy/engines/langgraph_rag.py:REFUSAL_WEAK_RETRIEVAL`.
- **Skip grading entirely:** route `retrieve` straight to `generate` in `_build_graph`; the
  trace then looks like the chain engine's with graph node spans around it.
- **Retry budget, chunk count, citation rules:** the same settings and functions as the
  [chain engine](chain.md#changing-the-behaviour).
