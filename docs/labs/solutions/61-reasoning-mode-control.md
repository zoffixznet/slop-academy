# Lab 61 solution notes: reasoning mode control

Open this only after attempting [the lab](../61-reasoning-mode-control.md).

## Approach

Three pieces, each kept as small as the measurement needs.

The hybrid model under a budgeted tag, outside `make models`, and on the right base. The lab
names `qwen3:4b-q4_K_M` because plain `qwen3:4b` in the Ollama library resolves to
Qwen3-4B-Thinking-2507, a thinking-only build: `ollama show` lists `general.finetune:
Thinking`, its template always opens `<think>`, and `think: false` (or `reasoning_effort:
"none"`) only stops Ollama from separating the thinking, so the model thinks into the answer.
`qwen3:4b-q4_K_M` is the original hybrid release (2.6 GB, no finetune in its model info, and
the template that closes an empty think block when thinking is off, like `qwen3:1.7b` and
`qwen3:8b`). The tag is built on that. Its Modelfile lives in `ollama/optional/` (the
convention lab 34's solution uses), where `make models` does not see it, so nobody downloads
2.6 GB for one lab; `slop-qwen3-4b` still gets an entry in `DERIVED_TAG_BASES`, because without
it the PydanticAI path picks a profile by tag name and an unknown `slop-` name gets no Qwen
profile. The tag-sync test now reads `ollama/optional/*.Modelfile` too. Same `num_ctx 8192` and
`num_gpu 99` as the default chat model; `ollama ps` showed 4.0 GB, 4.3 GB with the embedder.
The base model ships the sampling Qwen recommends for thinking (`temperature 0.6`, `top_k 20`,
`top_p 0.95`); the engines send `SLOP_TEMPERATURE`, which overrides only the temperature.

A thinking budget as an HTTP transport, not an engine. `ThinkingBudgetTransport` sits under
ChatOllama and turns each `/api/chat` request that asks for thinking into the two budgeted
calls, then answers in the shape ChatOllama reads (`message.thinking`, `eval_count`). The
`chain` and `langgraph` engines get it without a line of engine code, the thinking still
lands in `additional_kwargs["reasoning_content"]`, and `RunState.note_thinking()` records it
as for any other call. A `ChainEngine` subclass would have covered one engine and needed its
own registry entry and tests. Requests that carry `tools` pass through unbudgeted: rendering
tool definitions in the template by hand is where a hand-rolled renderer would drift from
Ollama's, and `lc-agent` is not in the measured plan. `SLOP_THINKING_BUDGET` sets N; it only
applies when `SLOP_REASONING` is on or a level, so the judge (always off) is never budgeted.

The judge held still with its own temperature. `SLOP_TEMPERATURE` reaches the judge through
`_judge_for()`, so a run at 0.6 would change the grader along with the thing graded.
`SLOP_JUDGE_TEMPERATURE` (unset: follow `SLOP_TEMPERATURE`) pins it; the 0.6 run sets it to
0.1. Both new settings are in `SETTING_KEYS`, so `./slop eval diff` names them.

Everything else is measurement: a wire probe script (`scripts/think_probe.py`) for the
controls, and the eval runs of the lab's plan, compared per question kind.

## The code

The branch `solutions/lab-61` holds the change: `src/slop_academy/thinking_budget.py`, the
settings and wiring in `config.py`, `llm.py` and `cli.py`,
`ollama/optional/slop-qwen3-4b.Modelfile`, `scripts/think_probe.py` and
`tests/test_thinking_budget.py` (14 tests against a fake Ollama), plus corrected tag names in
the lab page and `docs/field-guide/reasoning-models.md`. About 800 lines, more than snippets
can carry, so the branch is kept; the snippets below carry the design.

### The budget

Rendering. The prompt `/api/generate` continues must be the one Ollama builds for
`/api/chat`, token for token, or the continuation answers a slightly different conversation.
From `ollama show --template qwen3:4b-q4_K_M`: the system block starts with a blank line,
the last user turn gets ` /think` appended when the flag is set, earlier assistant turns lose
their thinking, tool results go back as user turns, and the generation prompt is a bare
`<|im_start|>assistant` after which the model writes `<think>` itself:

```python
def render_chatml(messages):
    system = "\n\n".join(m.get("content") or "" for m in messages if m.get("role") == "system")
    out = f"<|im_start|>system\n\n{system}<|im_end|>\n" if system else ""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i, m in enumerate(messages):
        role, content = m.get("role"), m.get("content") or ""
        if role == "user":
            mark = " /think" if i == last_user else ""
            out += f"<|im_start|>user\n{content}{mark}<|im_end|>\n"
        elif role == "assistant":
            out += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        elif role == "tool":
            out += f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
    return out + "<|im_start|>assistant\n<think>\n"
```

The check that it matches: the probe script sends the same system and user message through
`/api/chat` with `think: true` and through raw `/api/generate` with this rendering, one token
each. Ollama counted 44 prompt tokens for the first and 46 for the second, the difference being
the `<think>` and newline the model would have generated.

The two calls. The first streams `/api/chat` and counts thinking chunks; leaving the `with`
block closes the connection, and Ollama stops generating for a client that went away. The
second continues the turn raw, with the request's `format` and `options` (so the schema still
constrains the answer and `num_predict` still caps it) and no `think` field:

```python
CLOSE = "\n\nI have thought about this enough. Time to write the answer.\n"

def budgeted_chat(client, body, budget, close=CLOSE):
    first = {**body, "stream": True, "think": body.get("think") or True}
    thinking, content, final, cut = [], [], {}, False
    with client.stream("POST", "/api/chat", json=first) as resp:
        _check(resp, body.get("model", ""))
        for line in resp.iter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            msg = chunk.get("message") or {}
            if msg.get("thinking"):
                thinking.append(msg["thinking"])
            if msg.get("content"):
                content.append(msg["content"])
            if chunk.get("done"):
                final = chunk
                break
            if not content and len(thinking) >= budget:
                cut = True
                break
    if not cut:  # stopped thinking inside the budget: one call
        return BudgetedReply(content="".join(content), thinking="".join(thinking), calls=1, ...)
    kept = "".join(thinking).rstrip() + close
    second = {
        "model": body["model"],
        "prompt": render_chatml(body.get("messages") or []) + kept + "</think>\n\n",
        "raw": True,
        "stream": False,
    }
    for key in ("format", "options", "keep_alive"):
        if body.get(key) is not None:
            second[key] = body[key]
    out = client.post("/api/generate", json=second).json()
    return BudgetedReply(content=out.get("response") or "", thinking=kept, calls=2, ...)
```

(The real function also maps timeouts and HTTP errors to `LLMTimeout` and
`OllamaUnavailable` the way `OllamaClient` does, and an `error` line in the stream to
`OllamaUnavailable`.)

Token counts. `eval_count` of the synthetic reply is the streamed thinking chunks plus the
answer's tokens, so `output_tokens` on a budgeted run counts the thinking whatever the path.
For an uncut call the answer's share depends on the request: Ollama counts thinking and answer
together without a `format` and the answer alone with one, so:

```python
def _answer_tokens(body, final, thinking):
    count = int(final.get("eval_count") or 0)
    return count if body.get("format") else max(count - thinking, 0)
```

### The transport and the wiring

```python
class ThinkingBudgetTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    def __init__(self, budget, inner=None, timeout=120.0, on_reply=None):
        self.budget = budget
        self.inner = inner or httpx.HTTPTransport()
        # Pass-through on the async side needs an async transport.
        self.ainner = inner if hasattr(inner, "handle_async_request") else httpx.AsyncHTTPTransport()
        ...

    def handle_request(self, request):
        body = _chat_body(request, request.read())
        if not wants_budget(request, body):  # POST /api/chat, think set and truthy, no tools
            return self.inner.handle_request(request)
        with self._client(request) as client:
            reply = budgeted_chat(client, body, self.budget)
        objs = chat_response(body, reply)  # a message chunk, then the closing chunk with counts
        if body.get("stream", True):
            data = b"".join(json.dumps(o).encode() + b"\n" for o in objs)
            return httpx.Response(200, headers={"content-type": "application/x-ndjson"}, content=data)
        ...

    async def handle_async_request(self, request):
        raw = await request.aread()
        if not wants_budget(request, _chat_body(request, raw)):
            return await self.ainner.handle_async_request(request)
        return await asyncio.to_thread(self.handle_request, request)
```

In `langchain_chat_model()`, wrapping whatever transport `model_transport()` installed (so a
test's mock or lab 51's recorder still sees the real requests):

```python
transport = _transport
if settings.thinking_budget and reasoning not in ("off", "unset"):
    from .thinking_budget import ThinkingBudgetTransport

    transport = ThinkingBudgetTransport(
        settings.thinking_budget, inner=_transport, timeout=settings.llm_timeout_s
    )
through = {"transport": transport} if transport is not None else {}
```

Settings, in `config.py`:

```python
thinking_budget: int | None = Field(default=None, ge=1)   # SLOP_THINKING_BUDGET
judge_temperature: float | None = None                    # SLOP_JUDGE_TEMPERATURE
```

and in `cli.py`:

```python
def _judge_for(s, enabled):
    if not enabled:
        return None
    from .llm import pydantic_ai_model

    if s.judge_temperature is not None:  # hold the judge still while SLOP_TEMPERATURE moves
        s = s.model_copy(update={"temperature": s.judge_temperature})
    return pydantic_ai_model(s.judge, s)
```

The Modelfile, `ollama/optional/slop-qwen3-4b.Modelfile`, and the `DERIVED_TAG_BASES`
entry `"slop-qwen3-4b": "qwen3:4b-q4_K_M"`:

```
FROM qwen3:4b-q4_K_M
PARAMETER num_ctx 8192
PARAMETER num_gpu 99
```

```sh
ollama pull qwen3:4b-q4_K_M
ollama create slop-qwen3-4b -f ollama/optional/slop-qwen3-4b.Modelfile
```

Tests (`tests/test_thinking_budget.py`), all against a fake Ollama that streams one thinking
chunk per line and counts the lines read: the stream is cut at the budget (at most N + 1
lines read of 52) and the second request is a raw `/api/generate` whose prompt is the
rendering plus the partial thinking, `CLOSE` and `</think>`, with the format and options
kept and no `think`; a model that stops early costs one call; the renderer against the
template's shape for every role; requests with thinking off, unset or with tools pass through
read to the end; the reply in both streamed and single-object shapes; `langchain_chat_model`
budgets only when thinking (sync and `ainvoke`); the `chain` engine end to end records the cut
thinking and `output_tokens` = budget + answer; the settings and `SETTING_KEYS`; and the judge
keeping its own temperature; and the Modelfile's base.
## Measurement

All runs: `SLOP_CHAT_MODEL=ollama:slop-qwen3-4b` (the hybrid 4B under the tag above),
`SLOP_JUDGE_MODEL` empty, so the judge is the same weights with thinking off in every run,
`SLOP_TEMPERATURE=0.1` unless stated, the shared index, one chat model and the embedder on
the GPU (4.3 GB in `ollama ps`). `golden-hard` is 63 cases: 20 `hx-`, 15 `hm-`, 16 `hr-`, 12
`hn-`. Intervals are the 95% bootstrap intervals `./slop eval run` and `./slop eval diff` print;
per-kind paired differences use the same `paired_bootstrap()` from
`src/slop_academy/evals/stats.py` on rows paired by case id.

### Proving the model thinks, and the controls on the wire

`./slop ask --json` on "What does LangGraph's interrupt() do, and how do you resume the graph?":
with `SLOP_REASONING=on`, two model calls (one schema retry), thinking of 1,683 and 5,707
characters, 18.5 s, `output_tokens` 490; with it off, one call, no thinking, 2.4 s,
`output_tokens` 221. Thinking went out and came back; the token count barely moved (below).

`scripts/think_probe.py` sent five `golden` questions (no retrieval, just the question as the
user turn) to `/api/chat` and `/v1/chat/completions`, `num_predict` / `max_tokens` 1024,
temperature 0.1:

| control | thought (of 5) | mean thinking chars | mean s | hit the 1024 cap |
|---|---|---|---|---|
| `think` absent | 5 | 3,641 | 8.8 | 5 |
| `think` absent, ` /no_think` at the end | 5 | 4,008 | 8.9 | 5 |
| `think: false` | 0 | 0 | 6.9 | 0 |
| `think: false`, ` /think` at the end | 0 | 0 | 7.2 | 1 |
| `think: true` | 5 | 3,955 | 8.9 | 5 |
| `think: true`, ` /no_think` at the end | 5 | 3,754 | 8.9 | 5 |
| `think: "low"` | 5 | 3,625 | 9.0 | 5 |
| `think: "high"` | 5 | 3,611 | 9.0 | 5 |
| `/v1` `reasoning_effort` absent | 5 | 3,764 | 9.0 | 5 |
| `/v1` `reasoning_effort: "none"` | 0 | 0 | 7.0 | 0 |
| `/v1` `reasoning_effort: "low"` / `"medium"` / `"high"` | 5 / 5 / 5 | 3,416 / 3,854 / 3,564 | 8.8 / 8.9 / 9.0 | 5 / 5 / 5 |

(The `/think` and `/no_think` rows not shown for `"low"` and `"high"` look the same as the
plain ones: 3,600 to 4,100 characters, every call capped.)

What it says:

- **The flag decides; the soft switch does nothing through Ollama.** The template appends
  ` /think` or ` /no_think` to the last user turn itself whenever the flag is set, after
  anything the user wrote, so the user's switch is always overridden. With the flag absent
  the model still thought with ` /no_think` in the question: Ollama 0.32 treats a missing
  `think` on a thinking-capable model as on.
- **Levels are on.** `"low"` and `"high"`, on either endpoint, thought as long as `true` (the
  spread between them is smaller than between questions). Qwen3 has no levels; Ollama maps any
  level to on.
- **Every thinking call hit 1,024 tokens on open questions.** Without excerpts to anchor it,
  the 4B thinks past a thousand tokens on a one-line question. In the engines (excerpts in the
  prompt, `num_predict` 2048) it thinks less: a median of 353 tokens per uncut call in the
  budget run below.
- **One streamed chunk is one token.** On the budget's uncut calls without a format the
  chunk count matched `eval_count` minus the answer exactly (256 thinking chunks, `eval_count`
  264 with an 8-token answer, in the smoke test).

### `chain` on `golden-hard`: off, on, on at 0.6, and the 512-token budget

| run | faithfulness | coverage | refusal_correct | latency s (p50 / p95) | thinking chars | output tokens | refused | judge failed |
|---|---|---|---|---|---|---|---|---|
| `lab61-hard-off` | 0.79 [0.73, 0.85] (n=38) | 0.78 [0.69, 0.86] (n=37) | 0.95 [0.89, 1.00] | 4.3 (3.2 / 8.4) | 0 | 392 | 8 | 16 of 54 |
| `lab61-hard-on` | 0.84 [0.77, 0.89] (n=32) | 0.91 [0.85, 0.96] (n=31) | 0.92 [0.84, 0.98] | 17.1 (17.6 / 38.9) | 5,684 | 575 | 14 | 16 of 48 |
| `lab61-hard-on-t06` | 0.80 (n=36) | 0.78 (n=36) | 0.95 | 17.6 | 5,747 | 547 | 12 | 14 of 50 |
| `lab61-hard-budget512` | 0.78 [0.72, 0.85] (n=29) | 0.79 [0.70, 0.88] (n=28) | 0.92 [0.84, 0.98] | 11.8 (10.9 / 21.0) | 3,505 | 1,149 | 14 | 19 of 48 |

Means per case; no run had an errored case. `hard-on-t06` sets `SLOP_TEMPERATURE=0.6` and
`SLOP_JUDGE_TEMPERATURE=0.1` (the experiment record shows both).

Paired against thinking off (`./slop eval diff`, B minus A):

| metric | on | on, t=0.6 | budget 512 |
|---|---|---|---|
| faithfulness | +0.03 [-0.02, 0.09] (n=26) | +0.02 [-0.04, 0.09] (n=28) | 0.00 [-0.05, 0.06] (n=25) |
| coverage | **+0.10 [+0.03, +0.17]** (n=26) | -0.01 [-0.10, 0.09] (n=28) | +0.02 [-0.08, 0.14] (n=25) |
| refusal_correct | -0.03 [-0.11, 0.05] | 0.00 [-0.06, 0.06] | -0.03 [-0.11, 0.05] |
| latency s | **+12.8 [+9.9, +15.8]** | about +13 | **+7.5 [+6.0, +8.9]** |

And the two thinking variants against `on` at 0.1: t=0.6 coverage -0.10 [-0.19, -0.03],
latency +0.5 [-2.2, +3.2]; the budget coverage -0.09 [-0.17, -0.01], citations_valid +0.19
[+0.04, +0.34], latency -5.3 [-7.8, -2.9], retries -0.24 [-0.46, -0.02].

By question kind, thinking on against off (paired, judged cases only for the judge metrics):

| kind | coverage | faithfulness | refusal_correct | latency s off / on | thinking chars |
|---|---|---|---|---|---|
| `hx-` (20) | +0.07 [-0.03, 0.17] (n=10) | 0.00 [-0.12, 0.12] | **-0.15 [-0.30, 0.00]** | 4.6 / 19.5 | 6,939 |
| `hm-` (15) | +0.12 [0.00, 0.29] (n=6) | +0.04 [0.00, 0.12] | 0.00 | 5.5 / 22.2 | 7,499 |
| `hr-` (16) | +0.10 [0.00, 0.25] (n=10) | +0.05 [0.00, 0.12] | -0.06 [-0.19, 0.00] | 4.8 / 19.2 | 5,719 |
| `hn-` (12) | | | **+0.17 [0.00, 0.42]** | 1.8 / 4.1 | 1,279 |

The refusal pattern held in all three thinking runs. Off refused exactly the 8 `hn-` cases it
refused; every thinking run refused 2 more `hn-` cases correctly (`hn-03`, `hn-06`) and 2 to 4
answerable cases wrongly (`hx-03` and `hx-18` in all three, plus `hx-16`, `hr-05`, `hx-02` or
`hx-13`). Against off, `hx-` refusal_correct was -0.15, -0.10 and -0.20 [-0.40, -0.05], and
`hn-` +0.17 each time.

Reading it:

- **Quality: no gain I would act on.** The one interval that excludes zero, coverage +0.10 for
  thinking on, did not reproduce: the same mode at temperature 0.6 scored -0.01 against off and
  -0.10 against the 0.1 run, and the budget run +0.02. Three thinking runs, one significant
  gain, on 25 to 28 judged pairs out of 63 cases: that is noise from which cases the judge
  managed to grade until a second run says otherwise. Faithfulness never moved more than 0.03.
- **Refusals: thinking makes this model more cautious, not less.** The lab's warning was that a
  small model thinks itself into answering an `hn-` question. On this model it went the other
  way: thinking talked it out of answering more often, which helps on `hn-` and hurts on `hx-`,
  where an answer needs two sources and the thinking notices one excerpt does not cover both
  frameworks. Same direction in every run, so I would act on it as a property of the mode, not
  as a size. `hx-03` and `hx-18` are borderline to begin with: `pydantic-ai` refuses them
  with thinking off. Thinking tips `chain` over the same edge.
- **Cost: four times the latency.** 4.3 s to 17.1 s mean, p95 8.4 s to 38.9 s, for about 1,280
  thinking tokens per case (5,684 characters at 4.45 characters per token, the ratio measured
  on the budget run). Temperature 0.6 changed neither the length of the thinking nor the
  latency.
- **The budget lands between, as designed, and keeps none of the (doubtful) quality of on.**
  At 512 tokens, 43 of 120 model calls were cut; the uncut 77 thought a median 353 tokens
  (max 508). Latency 11.8 s, thinking 3,505 characters per case, coverage back at off's level.
  It also produced fewer schema retries than unbudgeted thinking and more valid citations
  (+0.19 against on): long thinking runs into `num_predict`, and the budget leaves room for the
  answer.

### Output tokens hide the thinking on `chain`

| run | thinking chars (total) | about thinking tokens | `output_tokens` (total) |
|---|---|---|---|
| `chain` off | 0 | 0 | 24,689 |
| `chain` on | 358,120 | about 80,500 | 36,208 |
| `chain` budget 512 | 220,794 | 49,620 (counted) | 72,404 |
| `pydantic-ai` off | 0 | 0 | 38,708 |
| `pydantic-ai` on | 461,064 | about 103,600 | 87,601 |

With thinking on, `chain` spent about 80,000 thinking tokens and `output_tokens` rose by
11,500: with a JSON-schema `format`, Ollama's `eval_count` counts the answer alone. The budget
run, where the transport adds the streamed thinking to the count, shows 72,404, close to the
49,620 thinking tokens it counted plus the answers. The `pydantic-ai` path (tool calls, no
`format`) did count thinking, but its increase (48,900) is about half the estimate; I did not
chase the rest. Thinking characters and latency are the comparable columns, as the lab says.

### `pydantic-ai` on `golden-hard`: off and on

| run | faithfulness | coverage | refusal_correct | latency s (p50 / p95) | thinking chars | errored | judge failed |
|---|---|---|---|---|---|---|---|
| `lab61-hard-off-pai` | 0.83 [0.77, 0.88] (n=36) | 0.77 [0.69, 0.86] (n=33) | 0.86 [0.76, 0.94] | 7.2 (6.4 / 11.5) | 0 | 0 | 18 of 54 |
| `lab61-hard-on-pai` | 0.78 [0.72, 0.84] (n=32) | 0.72 [0.61, 0.83] (n=32) | 0.93 [0.87, 0.98] | 24.7 (25.5 / 42.8) | 7,318 | 2 | 17 of 49 |

Paired (on minus off): faithfulness -0.02 [-0.11, 0.05], coverage -0.05 [-0.15, 0.04],
refusal_correct **+0.08 [+0.02, +0.15]** (`hn-` +0.33 [+0.08, +0.58]), citations_valid
**-0.27 [-0.46, -0.08]** (`hx-` -0.50, `hm-` -0.43), latency **+17.5 [+15.0, +20.0]** s,
retries +0.38 [+0.08, +0.67]. The two errored cases (`hx-20`, `hm-01`) are `LLMTimeout` after
120 s: the PydanticAI path sends no output cap, so a call that keeps thinking runs until the
client gives up. (2026-12-18: the PydanticAI path on Ollama now sends `max_tokens=2048`, like
the LangChain path's `num_predict`; these runs predate it.) Same story as `chain` in a different engine: more correct refusals, no quality
gain, three to four times the latency, and here worse citations (tool-calling turns that think
before each search lose track of which chunk said what).

### `golden`, first 60 cases

`lab61-golden-off`: faithfulness 0.91 [0.86, 0.96] (n=40), coverage 0.93 [0.87, 0.98] (n=40),
refusal_correct 0.95 [0.88, 1.00] (n=60), 3.8 s a case, 1 refusal, judge failed on 19 of 59.
The thinking-on half of the pair was stopped partway through and is not reported, so there is
no `golden` diff here; on `golden-hard` thinking did not move quality, and `golden` is the
easier set, with less room for it to help.

### Checkpoint questions, briefly

1. Same scores with the default chat model and `SLOP_REASONING=on`: either the flag never went
   out (a path that drops it, a cloud model the factory warns about), or it went out to a model
   that does not think (the 2507 instruct build accepts `think: true` and ignores it). Both show
   `thinking_chars` 0; the field that tells them apart is the request itself, so read it on the
   `engine.answer` span (`reasoning` says what was asked for) and in a recorded request (lab 51's
   transport) or the probe: `think: true` in the body with zero thinking back is the model. A
   third reason turned up here: a thinking-only model with the flag off thinks into the answer
   and `thinking_chars` is 0 too; there `output_tokens` and latency jump while the scores sag.
2. On this model the mechanism ran the other way from the question's premise: thinking checked
   whether the excerpts covered every part of the question and refused when they did not. That
   raised `hn-` refusal_correct and lowered `hx-`, where one framework's half was thinly
   retrieved. I would ship thinking off for this app and model: no quality gain survived a second
   run, refusals moved in both directions, and latency went up four times. A budget is the right
   shape if a later model shows a real gain (it cut latency by a third against unbudgeted
   thinking), and a router only once there is a gain to route to.
3. Under the JSON-schema `format` that `chain` sends, Ollama counted only the answer in
   `eval_count`; the thinking (about 1,280 tokens per case) was generated, streamed back as
   `message.thinking` and not counted. The write-up measures it with `thinking_chars`
   (converted at 4.45 characters per token, the ratio the budget's own chunk count gives) and
   with latency, paired by case id.

## Gotchas

- **`qwen3:4b` is not the hybrid model any more.** In the Ollama library it resolves to
  `qwen3:4b-thinking-2507-q4_K_M` (same digest). Its template always opens `<think>`, so
  `think: false` and `reasoning_effort: "none"` only stop Ollama from separating the thinking:
  the answer to "17 * 23, number only" came back as 1,430 tokens of reasoning in `content`, and
  a judge on those weights spent up to a minute per verdict. Overriding the template with an
  empty think block for off did not help either: the 2507 thinking model is trained to reason
  and wrote the same reasoning after `</think>`. Check `general.finetune` in `ollama show
  --verbose` (or `/api/show`'s `model_info`) before measuring anything. The hybrid release is
  `qwen3:4b-q4_K_M`; `qwen3:1.7b` and `qwen3:8b` are still hybrid. That is why the lab page
  and the reasoning-models guide name `qwen3:4b-q4_K_M`.
- **The hybrid 4B is a weaker judge than the instruct build.** With the judge on the same
  weights and thinking off, it produced no valid verdict after two retries on 14 to 19 of
  about 50 answered cases per run (the instruct judge's baselines have none), so every
  faithfulness and coverage figure here rests on 25 to 38 cases and the paired ones on 21 to 28.
  Its scores also run higher than the instruct judge's (`chain` off on `golden-hard`: coverage
  0.78 against 0.41 in the committed baseline, `chain/golden-hard/63` in `evals/baseline.json`,
  where the instruct model answers and judges), so compare only within this lab's runs. A judge
  on other weights would be better, but a second 4B model does not fit the 5 GB budget.
- **No output cap on the PydanticAI path.** `langchain_chat_model()` sets `num_predict`; the
  PydanticAI model sends no `max_tokens`, so a call that keeps thinking runs until
  `SLOP_LLM_TIMEOUT_S` (two `LLMTimeout` cases at 120 s). The budget transport covers only the
  LangChain engines. (2026-12-18: `pydantic_ai_model()` now sends `max_tokens=2048` on Ollama,
  like the LangChain path's `num_predict`, so such a call stops at the cap instead of the
  timeout; the measured runs above predate it.)
- **Cutting the stream works because Ollama stops on disconnect.** Leaving the `with
  client.stream(...)` block closes the connection, and Ollama ends the generation. Reading the
  stream to the end and ignoring the rest would have cost the full thinking anyway.
- **The continuation carries the request's `format`.** Under a JSON schema the raw
  continuation still had to produce valid JSON, and it did (`{ "answer": 391 }` in the smoke
  test, `schema_valid` 1.00 in the budget run). Without the format the answer comes back as
  prose and the engine retries.
- **A cut can land mid-calculation.** At 64 tokens the 4B had written "First, multiply 17 by"
  when the stream was cut; the answer was still right on the hybrid, but the thinking-only
  build answered 371. 512 tokens left about two calls in three uncut on retrieval questions.
- **Prompt counts double up.** The cut first call never reports its counts, and the second
  call's `prompt_eval_count` includes the whole prompt again plus the kept thinking (115 tokens
  against 34 in the smoke test), although the KV cache makes most of it cheap. The reply
  reports the second call's prompt count and the streamed thinking plus the answer as output.
- **`SLOP_THINKING_BUDGET=` (empty) is a validation error.** An empty value does not mean
  unset; leave the variable out.
- **Do not edit the worktree while a measurement runs from it.** Each `./slop eval run` imports
  the code when it starts, so a change mid-pipeline lands in the next run and not the current
  one; the runs here were all taken from one commit.

## What to try next

- The router of the stretch goal, with the trigger this data suggests: answer with thinking
  off and escalate to thinking on only for `hn-`-like questions (a refusal decision is where
  thinking changed outcomes), not for `hx-`, where it hurt.
- `qwen3:1.7b` with thinking against the 4B without, the stretch goal's second half, now that
  the 4B's cost is known (17 s a case on `chain`).
- A budget on the PydanticAI path: the same transport on `/v1/chat/completions`, or at least
  `max_tokens` from a setting, so a thinking call cannot run into the client timeout.
- A judge on different weights inside the budget (a 1.7B judge next to the 4B is about 6.5 GB
  with the embedder, so this needs a smaller `num_ctx` or a judge run after the answers), to get the
  judged-case count back to 63.
- Two more runs of thinking on at 0.1 to settle whether the coverage gain was noise; with this
  judge, that is about 40 minutes of GPU each.

## Changelog

- 2026-11-18: the notes say why the lab names `qwen3:4b-q4_K_M` instead of describing a
  correction to the lab page still to come, and the baseline coverage the thinking judge is
  compared with is the committed one (0.41, `chain/golden-hard/63` in `evals/baseline.json`)
  instead of 0.38.
- 2026-12-18: the PydanticAI path's missing output cap is marked as fixed since
  (`max_tokens=2048` on Ollama); the recorded runs predate it.
