# Lab 51 solution notes: record and replay, cassettes for model calls

Open this only after attempting [the lab](../51-record-and-replay.md).

## Approach

Record at the HTTP layer, through the hook that already exists. `model_transport()` hands
every LangChain and PydanticAI model built inside the block an `httpx` transport, so a
recorder is one class with `handle_request` and `handle_async_request`: in replay it answers
from a JSON file, in record mode it forwards to a real `httpx` transport and writes what came
back. No vcrpy, no global patching: the transport only sees what the model clients send,
and the network guard in `tests/conftest.py` stays on in replay, so anything that falls past
the cassette fails the test.

The `adk` engine was the one gap. Reading `litellm/main.py:_complete_ollama_chat` in the
pinned version shows the `ollama_chat` provider going through `base_llm_http_handler` with
the `client` argument it is given, and `LiteLlm` passes unknown keyword arguments through to
`acompletion`. So `adk_model()` now passes `client=AsyncHTTPHandler(...)` whose `httpx`
client sits on the installed transport, and ADK replays like the others. That is the only
change to `src/`.

Three decisions carry the design:

- **Identity.** A request is its method, path and JSON body, keys sorted, `keep_alive`
  dropped, every string passed through `redact_pii()`. Everything else stays in: the model
  name, the messages (system prompt included), the tools, the `format` schema, the
  `options` (temperature, `num_predict`, and `num_ctx` when it is set). The per-process
  canary in the system prompt is the one volatile part, and the cases fix it
  (`rt.guardrails.canary = CANARY`) rather than the matcher hiding it.
- **What is stored.** No request headers at all (so no `Authorization`, cookies or
  `User-Agent` to filter), the response's status and content type, and the body as JSON:
  `json` for the OpenAI-compatible endpoint, `ndjson` (a list of lines) for Ollama's
  streamed `/api/chat`. Every string is redacted on the way in. An Ollama stream is one line
  per token, so the recorder folds it into one message line plus the final `done` line,
  which ChatOllama concatenates into the same message; a recorded answer is about 1 KB
  instead of about 20.
- **Outcome.** Each cassette also stores what the engine concluded from it: status,
  refusal, cited chunk ids, number of model calls, and the error if the engine raised. The
  replay test asserts the replayed run reaches exactly that outcome, and the drift check
  compares outcomes, not bytes.

Fourteen cases, one cassette each under `tests/cassettes/<engine>/`, run in `make test`:

| engine | paths |
|---|---|
| `chain` | answer; model refusal; input guard block (an empty cassette: zero model calls); a question with an email address (redacted before the request); retry after an invalid citation; HTTP 500 |
| `langgraph` | answer (6 calls: grade, generate, ...); model refusal (5 calls) |
| `pydantic-ai` | answer (4 calls with the tool round trip); model refusal; read timeout |
| `lc-agent` | an agent run that ended in a refusal (3 calls, tool call included) |
| `adk` | answer (2 calls with the tool round trip); model refusal |

The retry, HTTP 500 and timeout cassettes are `*.handmade.json`: a model does not fail
validation, crash or hang on demand. Each started as a copy of a recorded interaction with
the response edited (a bogus chunk id, a 500 body, `{"error": "ReadTimeout"}`); for the
retry case the recorder then ran in `new_episodes` mode, so the second answer, the one
after the feedback message, is a real recording.

## The code

The branch `solutions/lab-51` holds the whole solution: about 800 lines of Python in
`tests/` plus the 14 recorded cassettes, which no snippet can reproduce (re-recording
gives other answers). The pieces that carry the design:

`tests/cassettes.py`, identity and redaction:

```python
VOLATILE_FIELDS = frozenset({"keep_alive"})

def redact(value):
    if isinstance(value, str):
        return redact_pii(value)[0]
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {redact(k): redact(v) for k, v in value.items()}
    return value

def request_body(content: bytes):
    if not content:
        return None
    text = content.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return redact(text)
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k not in VOLATILE_FIELDS}
    return redact(body)

def request_key(method, path, body) -> str:
    canonical = json.dumps([method, path, body], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]
```

The transport. Recordings with the same key form a queue, so a request that is sent twice
(a 500 and then the retry) replays in order, and a third send misses instead of replaying
the last answer forever. Modes follow vcrpy's names: `none`, `new_episodes`, `all`.

```python
class CassetteTransport:
    def __init__(self, cassette, mode="none", compact=True):
        self.cassette, self.mode, self.compact = cassette, mode, compact
        self._pending = {}
        for interaction in [] if mode == "all" else cassette.interactions:
            key = request_key(**interaction["request"])
            self._pending.setdefault(key, deque()).append(interaction)
        self._log = []     # this run's interactions, replayed or recorded, in order
        self.misses = []

    def _replay(self, request):
        seen = RecordedRequest.of(request)          # method, path, request_body(...)
        queue = self._pending.get(seen.key)
        if queue:
            interaction = queue.popleft()
            self._log.append(interaction)
            return seen, response_from_json(interaction["response"], request)
        if self.mode == "none":
            self.misses.append(self.describe_miss(seen))
            raise CassetteMiss(self.misses[-1])
        return seen, None

    def handle_request(self, request):
        request.read()
        seen, replayed = self._replay(request)
        if replayed is not None:
            return replayed
        with httpx.HTTPTransport() as real:
            try:
                response = real.handle_request(request)
                response.read()
            except httpx.TransportError as exc:
                self._store(seen, None, exc)        # a real timeout is recorded too
                raise
        self._store(seen, response)
        return response

    async def handle_async_request(self, request):
        await request.aread()
        ...  # the same, with a fresh httpx.AsyncHTTPTransport per request
```

`response_from_json()` rebuilds an `httpx.Response` from `status`, `content-type` and the
body (each `ndjson` line dumped with a trailing newline), or raises
`httpx.ReadTimeout(..., request=request)` for an `{"error": "ReadTimeout"}` entry.
`describe_miss()` finds the recorded request to the same path with the fewest differing
fields and lists them, word by word for strings (see Measurement for what it prints).

`tests/cassette_cases.py` runs a case the same way for replay and for recording:

```python
CANARY = "SLOP-CANARY-cassette0000"

def run_case(case, transport, settings, docs):
    rt = build_runtime(settings, client=QdrantClient(":memory:"),
                       dense=HashEmbedder(), sparse=HashingBM25())
    try:
        rt.guardrails.canary = CANARY
        ingest_documents(docs, rt.store, rt.dense, rt.sparse)
        with llm.model_transport(transport):
            engine = build_engine(case.engine, rt)   # no model given: the real clients
        try:
            result = engine.answer(case.question)
        except Exception as exc:
            result = exc                             # raising is an outcome too
        if transport.misses:                         # whatever the client made of it
            raise CassetteMiss("\n\n".join(transport.misses))
        return result
    finally:
        rt.close()

def outcome(result):
    if isinstance(result, Exception):
        return {"status": "raised", "error": f"{type(result).__name__}: {result}"}
    answer = result.answer
    return {
        "status": result.status,
        "refused": answer.refused if answer else None,
        "cited": sorted({c.chunk_id for c in answer.citations}) if answer else [],
        "llm_calls": result.usage.llm_calls,
        "error": (result.error or "").split(":")[0] or None,
    }
```

`tests/test_cassettes.py`, the replay test (PydanticAI's `ALLOW_MODEL_REQUESTS` is turned
back on, since it refuses replayed requests too; the socket guard still catches a
fall-through):

```python
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_the_engine_replays_its_cassette(case, settings, fixture_docs, replaying):
    cassette = Cassette.load(case.path)
    transport = CassetteTransport(cassette, mode="none")
    result = run_case(case, transport, settings, fixture_docs)
    assert outcome(result) == cassette.outcome
    assert transport.unplayed() == 0
```

Next to it: a scan of every committed cassette with `redact_pii()` that must find nothing
and must see no stored headers, a check that the email question was stored as `[EMAIL]`,
and unit tests of the machinery on canned exchanges (matching ignores `keep_alive` and key
order, a live request with PII matches its redacted recording, the miss message, queued
replays, a replayed timeout, the stream folding, the drift classification).

`src/slop_academy/llm.py`, the ADK hook, passed into the Ollama `LiteLlm(...)` call as
`**_litellm_client(settings)`:

```python
def _litellm_client(settings):
    if _transport is None:
        return {}
    import httpx

    quiet_litellm()  # before the import below, which would otherwise fetch the price table
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    handler = AsyncHTTPHandler(timeout=settings.llm_timeout_s)
    handler.client = httpx.AsyncClient(transport=_transport, timeout=settings.llm_timeout_s)
    return {"client": handler}
```

Recording and the drift check are one smoke test, `tests/smoke/test_cassette_drift.py`,
with settings built the way the replay tests build them (the `SLOP_*` variables cleared, the
fixture manifest, `min_dense_score=0.05`), whatever the local `.env` says. Two targets:

```make
cassettes: ## Re-record the model cassettes in tests/cassettes against Ollama (review the diff)
	CASSETTE_DIR=tests/cassettes $(UV) run pytest -q -s -m smoke tests/smoke/test_cassette_drift.py

cassette-drift: ## Record the cassettes afresh and report code and answer drift (writes nothing)
	$(UV) run pytest -q -s -m smoke tests/smoke/test_cassette_drift.py
```

`CASSETTE_ONLY=chain/*` limits a run, `CASSETTE_MODE=new_episodes` re-records only
the requests that miss (and drops recordings the run no longer asks for), and
`CASSETTE_CHAT_MODEL=ollama:<tag>` records with another model. Handmade cassettes always
record in `new_episodes`, so their hand-written answers survive, and they are left out of a
run on another model.

The drift classification in `compare(old, new)` walks the two recordings side by side. A
request that differs although every answer before it was the same is code drift. Once an
answer differs (compared on its messages, not its timestamps), every later request differs
too, because it carries that answer back to the model; those are reported as "the
conversation diverged at answer N", with the outcome's changes as answer drift. If the first
requests differ only in `model`, it is a model change and the comparison continues without
the model field. The check fails when an outcome's status changes (answered to refused or to
an error); a different citation or wording is reported and passes.

## Measurement

**What runs without a model.** 14 engine paths across all five engines (table above), plus
16 tests of the machinery. The replay tests take about 4 s in one process, of which 2.4 s is the
first `adk` case importing ADK and LiteLLM and 0.8 s the first PydanticAI case; every other
case replays in 0.02 to 0.2 s. Spread over the suite's workers that is under a second of
wall time on an 85 s `make test`. The committed cassettes are 186 KB in 14 files, almost all
of it request bodies (each request repeats the system prompt and the retrieved context);
recording all of them takes about 30 s of model time.

**Code drift: a one-word prompt edit.** Changing "Use only facts stated in the" to "Use
only facts given in the" in `src/slop_academy/engines/common.py`'s system prompt makes 12 of
the 14 replay tests fail. The two that pass are `chain/off-topic` (blocked before any model
call) and `langgraph/unanswerable` (the grader rejected every chunk, so the generate prompt,
the only one with that sentence, was never sent). The failure names the cassette, the field
and the word:

```text
CassetteMiss: no recording for POST /api/chat (key 04209342d428bd98) in tests/cassettes/chain/answer.json
closest recording (key 4268179990ec1b00) differs in:
  messages[0].content: ...- Use only facts [stated -> given]...
re-record it on purpose (`make cassettes`) if the change is intended
```

That is enough to act on: the change is the one you made, so you re-record. Before the
`misses` list existed, the `pydantic-ai` and `adk` cases failed with
`OllamaUnavailable: cannot reach Ollama at http://localhost:11434`, which sends you to the
wrong place (see Gotchas).

**Model drift, live.** Three runs of `chain` on the first 20 golden cases, no judge (see
Gotchas for why), retrieval identical in all three (hit@5 0.60, MRR 0.40 each):
`lab51-recorded` (`20261029-132639-chain-golden`), `lab51-live` a few minutes later on the
same model build (`20261029-132902-chain-golden`), and `lab51-live-other-build` on
`qwen3:4b`, the earlier hybrid-thinking release of the same model size with thinking off,
standing in for "the tag was re-pulled and the weights changed"
(`20261029-133202-chain@qwen3_4b-golden`). `./slop eval diff`, B minus A, paired:

| metric | recorded vs live (same build) | recorded vs other build | live vs other build |
|---|---|---|---|
| citations ok | +0.11 [-0.16, +0.37] | +0.21 [0.00, +0.42] | +0.11 [-0.16, +0.37] |
| refusal ok | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] |
| LLM calls | -0.10 [-0.50, +0.30] | -0.45 [-0.95, +0.05] | -0.35 [-0.85, +0.15] |
| retries | -0.10 [-0.50, +0.30] | -0.45 [-0.95, +0.05] | -0.35 [-0.85, +0.15] |
| latency s | -1.62 [-3.92, +0.20] | -2.87 [-5.78, -0.50] | -1.26 [-2.68, +0.18] |

Every quality row reads "no detectable difference", and the same-build pair already moves
six citation checks (four up, two down) and the retry path of seven cases between two runs
minutes apart. That is the noise floor a model-drift check has to clear at temperature 0.1
on 20 cases: the other build looks better on citations (+0.21) and needs fewer retries, but
the interval touches zero and a same-build rerun moves half as far. The one row with a
direction, latency against `lab51-recorded`, is no stronger: the same-build rerun moved
almost as much (-1.62 s), and against it the other build's latency difference is not
detectable. Fewer retries account for part of it. The other build also ran with its own
context window (4096 tokens, its default, since `SLOP_NUM_CTX` is unset and only the derived
tag pins 8192), which the prompts here fit in, but it is a second difference besides the
weights. Paired against the committed baseline run behind
`chain/golden/258` (`20261023-084108-chain-golden`, on the same 20 case ids),
`lab51-recorded` differs in nothing detectable (citations -0.11 [-0.32, +0.11]).

**Model drift, through the cassettes.** `make cassette-drift` against the committed
cassettes, first on the same build, then with `CASSETTE_CHAT_MODEL=ollama:qwen3:4b`:

| cassette | same build, re-recorded | other build (`qwen3:4b`) |
|---|---|---|
| `chain/answer` | no drift | answered, cited -> refused after 2 retries (3 calls) |
| `chain/off-topic` | no drift (no model call) | no drift (no model call) |
| `chain/pii-in-question` | no drift | answered -> refused after 2 retries |
| `chain/unanswerable` | no drift | wording only |
| `langgraph/answer` | answer 6 differs, outcome same | 6 -> 8 calls, outcome same |
| `langgraph/unanswerable` | answer 2 differs, outcome same | 5 -> 2 calls, still refused |
| `pydantic-ai/answer` | answer 1 differs, outcome same | 4 -> 3 calls, same citation |
| `pydantic-ai/unanswerable` | answer 1 differs, outcome same | 4 -> 3 calls, still refused |
| `lc-agent/answer` | answer 1 differs, outcome same | refused -> answered with a citation |
| `adk/answer` | 2 -> 1 calls (answered without searching), same citation | answered -> error: "model output failed validation after 2 retries" |
| `adk/unanswerable` | no drift | refused -> the same validation error |

No row of either run reports code drift, which is right: the code did not change. On the
same build, the single-call `chain` cases came back identical to the recording (temperature
0.1 on the same weights), and the multi-call engines diverged somewhere along the way: six
of the 11 recorded cassettes, one outcome change (`adk` skipping the search), no status
change, so the check passes. On the other build every request differs only in the model
name, so the report says "model changed" and compares outcomes: five statuses changed, so
the check fails and names them. The two kinds of check disagree in an instructive way. The
cassette check is 11 fixed questions on a tiny fixture corpus and sees each one flip; the
live eval is 20 real questions and sees nothing it can tell from noise. A status flip on a
cassette is a reason to run the eval, not a verdict on the model; "the model changed" comes
with an interval only from the eval.

## Gotchas

- **Tool call ids are minted by the server.** Ollama's `/v1` endpoint returns a random
  32-character id on every tool call, and the next request sends it back
  (`tool_calls[0].id`, `tool_call_id`). Replay is unaffected (the replayed response carries
  the recorded id, so the next request matches), but the first drift check reported every
  re-recorded `pydantic-ai` cassette as code drift. A request is only code drift when every
  answer before it was the same; that is what `compare()` checks now.
- **Clients wrap what the transport raises.** The OpenAI SDK turns the `CassetteMiss` into
  `APIConnectionError`, LiteLLM into its own connection error, and the app's
  `classify_error` maps both to "cannot reach Ollama". The transport keeps its misses and
  the case runner raises them after the engine returns, whatever the engine made of them.
- **Importing LiteLLM opens a socket.** `litellm/__init__.py` fetches the model price table
  from the internet on import unless `LITELLM_LOCAL_MODEL_COST_MAP` is set. The network
  guard caught it the first time the `adk` replay ran; `quiet_litellm()` sets it and now runs
  before the handler is imported.
- **`chain` does not catch an HTTP 500.** `ollama.ResponseError` is not one of the errors
  `classify_error()` recognises, so `ChainEngine.answer()` raises it and the eval runner
  records a crashed case, while `pydantic-ai` turns a timeout into `LLMTimeout`. The handmade
  cassettes pin both behaviours as they are; changing the first is lab 18's work.
- **The off-topic question never reaches a model.** "What was the population of Lisbon in
  1755?" is blocked by the input guard, so its cassette is empty, which is still worth
  having (replay fails if a model is called). The refusal cases use a question the guard
  lets through and the documents cannot answer: "How much does a LangGraph checkpointer cost
  per month?"
- **The recording settings must be the replay settings.** Smoke tests read the local `.env`,
  unit tests do not. The recording fixture clears the `SLOP_*` variables (keeping the server
  address) and rebuilds `Settings` like the `settings` fixture, or every request would carry
  another model tag, keep-alive or `num_ctx` and miss.
- **A judge on another model breaks the VRAM budget.** `./slop eval run --model` keeps the
  judge on the configured chat model, and the PydanticAI judge goes through `/v1`, which
  ignores `keep_alive`, so the judge and the other generator would both be resident. The
  drift runs were made with `--no-judge` (and the generator stopped between builds); a
  faithfulness comparison needs a judge that fits next to the generator, or a cloud key.
- **`lc-agent` refused the answerable question.** The recording is what the model did, and
  the cassette keeps it: the test is about the client and the parsing, not the answer.
- **"Every LangChain model" first meant the Ollama ones.** `model_transport()` reached
  `ChatOllama` and PydanticAI's OpenAI-compatible model, but a LangChain model on
  `SLOP_OPENAI_BASE_URL` kept its own HTTP clients, so inside a recording block it went to the
  network. `langchain_chat_model()` now hands `ChatOpenAI` sync and async `httpx` clients on
  the installed transport, and a test checks both see it.

## What to try next

- Cassettes for the screener graph (several calls per session, with state carried between
  them) and for `./slop eval run` itself, so the judge's parsing runs in CI too.
- A CI job on a schedule that runs `make cassette-drift`, posts the report, and opens a pull
  request with the re-recorded cassettes when only answer drift was found.
- Store the request bodies once per prompt (a content hash pointing into a shared file):
  most of the 186 KB is the same system prompt and context repeated per call.
- Run the live drift check on 60 or more cases and with a judge that fits the budget next to
  the generator: at 20 cases a change has to move citations by more than about 0.2 before
  the interval leaves zero.
