# Lab 51: record and replay: cassettes for model calls

## Goal

Run the engines' real code paths in CI without a model. Today the unit tests swap the model
for a fake (`tests/fakes.py`), so the framework clients, the request they build and the
parsing of what comes back are never exercised without Ollama. Record each engine's HTTP
exchanges with Ollama once, commit them as cassettes, and replay them in `make test` with the
network guard on: the real `ChatOllama` and PydanticAI clients, the real retries and citation
checks, no GPU. Redact what the recordings carry before they are committed, decide what makes
a request "the same", and add a drift check that tells a code change (the request changed)
from a model change (the answer changed).

Time: about 4 to 6 hours hands-on. Recording needs Ollama and takes a few minutes of GPU time
per engine; replaying needs nothing and should add seconds, not minutes, to the suite.

## Before you start

- [Contributing](../CONTRIBUTING.md): "Checks", for what `make test` may touch (nothing: a
  guard fails any network connection) and how the smoke tests differ.
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "Checks (framework-agnostic)",
  for the PII patterns `redact_pii()` knows and the ones it does not.
- [LLM evals](../field-guide/evals.md): "Paired differences" and "The regression check", for
  the live half of the drift check.
- Walkthroughs: [chain](../field-guide/walkthroughs/chain.md) and
  [pydantic-ai](../field-guide/walkthroughs/pydantic-ai.md), for the exact requests each engine
  sends and in what order.
- Reading guides: [Ollama](../field-guide/reading-the-source/ollama.md), items 2, 3, 5 and 7
  (where each client builds its `httpx` client and where it retries), and
  [LiteLLM](../field-guide/reading-the-source/litellm.md), item 7, for the HTTP layer the `adk`
  engine goes through.
- Failure modes [6, malformed structured output after retries](../field-guide/failure-modes.md#6-malformed-structured-output-after-retries)
  and [13, transient model-server errors](../field-guide/failure-modes.md#13-transient-model-server-errors):
  two paths worth a cassette each.
- Design rationale: [validated outputs with bounded retries](../design-rationale.md#validated-outputs-with-bounded-retries).
- [LLM evals](../field-guide/evals.md#record-and-replay-tests-for-model-calls):
  "Record-and-replay tests for model calls", for the layers to record at, matching, redaction
  and the drift check.
- Related labs: [20](20-dependency-refresh.md) (a framework bump is exactly what cassettes catch
  on the wire), [33](33-prompt-management.md) (a prompt change invalidates cassettes) and
  [36](36-trajectory-evals.md) (what a run did, rather than what it said).
- Dependencies: nothing new. A cassette transport needs only `httpx`, which is already
  installed. vcrpy (`vcrpy==9.2.0`) is optional, for the `adk` engine (see the hints).

## Background

There are three ways to test code that calls a model. A **fake** replaces the model object
and returns canned messages; it is fast and exact, and it skips the client, the HTTP request
and the parsing of the response, which is where framework upgrades break things. A **live**
call is the truth and is slow, needs a GPU and answers differently from one day to the next.
A **cassette** sits between them: record the real HTTP exchange once, then replay it, so the
client and the parsing run for real and the model does not.

A cassette is a list of interactions, each a request (method, path, body) and the response
that came back (status, headers, body). Replaying means matching an outgoing request to a
recorded one, and that is the design decision: match on everything and any harmless change
(a header with a version number in it) fails the test; match on too little and a changed
prompt still replays the old answer. Ollama's `/api/chat` streams newline-delimited JSON and
the OpenAI-compatible `/v1/chat/completions` streams server-sent events, so a cassette keeps
the raw body and replays it as it was. Record modes, in the names vcrpy uses: `none` (replay
only, fail on a miss; what CI runs), `new_episodes` (replay what exists, record the rest) and
`all` (re-record everything).

Recordings carry whatever was sent: the user's question, retrieved text, headers with keys in
them. Redact before writing, and apply the same redaction to the live request before matching
in replay, or every redacted request misses. **Drift** comes in two kinds. Code drift: the
request the code builds changed (a prompt edit, a framework bump that reorders fields), so
replay misses; CI catches it and someone re-records on purpose. Model drift: the same request
now gets a different answer (a new model build, another quantization, a server upgrade);
replay cannot see it, so a scheduled live run re-records and compares, on what the answer
means (status, cited chunks, key points), not byte for byte.

The hook: `model_transport()` in `src/slop_academy/llm.py`. Inside `with
model_transport(transport):`, every LangChain and PydanticAI model built by
`langchain_chat_model()` and `pydantic_ai_model()` sends its HTTP through `transport` (an
object with `handle_request` and `handle_async_request`, like `httpx.MockTransport`), for the
Ollama paths and for a local OpenAI-compatible server. Models built before the block keep
their own clients. ADK models go through LiteLLM and do not use it, and neither does the
embedder: in tests the `runtime` fixture in `tests/conftest.py` uses hash encoders and the
fixture corpus, so retrieval is deterministic and needs no model, and only the chat calls need
cassettes. `test_a_chain_answer_runs_through_an_installed_transport` in
`tests/test_lab_hooks_49_51.py` runs a whole `chain` answer through a transport with a canned
reply and checks the request it was sent.

## Where to work

- A cassette transport in `tests/` (`cassettes.py`, say): in record mode it forwards to a real
  `httpx` transport and writes each exchange; in replay mode it answers from the file and
  raises on a miss with the request's key, so a failure says what changed.
- Cassette files under `tests/cassettes/<engine>/`, one per test, in a format you can review
  in a diff (JSON or YAML, bodies as text).
- Replay tests in the normal suite: each engine answering a question or two from the fixture
  corpus, through `build_engine()` with no model given, inside `model_transport()`.
- Recording runs need Ollama and a socket: mark them like the smoke tests
  (`@pytest.mark.smoke` exempts a test from the network guard and from `make test`), and run
  them on purpose, under whatever lock your machine uses for the GPU.
- The drift check: a command or test that re-records into a temporary directory and compares
  with the committed cassettes, reporting request changes and answer changes separately.

## Hints

- Start with one engine and one question. Record it, stop Ollama (`ollama stop
  slop-qwen3-4b-instruct`), and replay with the network guard on. Then the other engines.
- Canonicalise JSON bodies before matching: parse, sort keys, dump. Decide field by field what
  belongs to the request's identity. The messages and the model name do; `keep_alive` probably
  does not; a version in a header does not.
- Drop `Authorization`, cookies and `User-Agent` from what you store. Run `redact_pii()` over
  every string you write, and add a test that runs it over the committed cassettes and finds
  nothing.
- `ChatOllama` calls the sync client for `invoke` and the async one for `ainvoke`; a transport
  needs both methods. PydanticAI is async only.
- Record with the settings the tests use (`Settings()` with the fixture corpus), and keep the
  temperature where it is. Determinism at record time matters less than it seems: replay
  returns what was recorded, whatever the model would say now.
- Record the unhappy paths too: a retry after an answer that failed validation, a 500, a
  timeout. A hand-edited cassette is a fake again; name it so.
- For the `adk` engine, find which HTTP client LiteLLM uses for `ollama_chat` in the pinned
  version (the reading guide's item 7) before choosing a layer. vcrpy (`vcrpy==9.2.0`, MIT)
  patches `httpx` globally and may reach it where `model_transport()` cannot.
- The live half of the drift check is an eval: run the cassette questions live as a named
  experiment and diff it against the run recorded with the cassettes, so "the model changed"
  comes with an interval rather than a feeling.

## Eval command

```sh
make test
./slop eval run -e chain -d golden -n 20 -x lab51-recorded --note "the questions the cassettes hold, at record time"
./slop eval run -e chain -d golden -n 20 -x lab51-live --note "the same questions, live, later"
./slop eval diff <lab51-recorded run> <lab51-live run>
./slop eval history -p lab51-
```

Report how many engine paths now run in `make test` without a model (which engines, which
branches: answer, retry, refusal, error), what replay adds to the suite's time, the size of
the committed cassettes, and the drift check on two deliberate changes: a one-word edit to a
prompt (code drift: which cassettes miss, and is the failure message enough to act on) and a
different quantization or model build (model drift: what the live diff shows).

## Stretch goal

Cover the `adk` engine and the screener graph, which make several calls per run and carry
session state between them. Then make re-recording cheap: a `--record` option on the test run
that re-records only the cassettes whose requests missed, and a review step that shows the
answer diff for each before it is committed.

## Checkpoint questions

1. A colleague adds a field to the system prompt and every chain cassette misses. Was the
   matching too strict? What would you change, and what would that change let through?
2. The same request gets a different answer today than when it was recorded. Why does replay
   not notice, which check does, and when should that check fail a build rather than warn?
3. A recorded question contains an email address that `redact_pii()` replaced with
   `[EMAIL]`. In replay, the live request still has the address. What has to happen for the
   two to match, and what could go wrong if the redaction pattern changes later?

---

Solution notes: [solutions/51-record-and-replay.md](solutions/51-record-and-replay.md). Open them only after attempting the lab.
