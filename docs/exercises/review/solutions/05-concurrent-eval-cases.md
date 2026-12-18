# Review 05 solution: Run eval cases concurrently

Diff: [`scripts/exercises/review/05-concurrent-eval-cases.diff`](../../../../scripts/exercises/review/05-concurrent-eval-cases.diff).
Line numbers are lines of that file ("diff line 44").

Concurrency is a reasonable option to have, for a cloud model with generous rate limits. As a
default for a project whose models are sized to fit a VRAM budget together, one request at a
time, it is wrong, and the diff hides the evidence that says so.

## Planted problems

### 1. Four concurrent requests by default, against a model sized for one

Kind: performance.

The default is 4 (diff lines 43-44), and the diff deletes the docstring sentence that explained
why it was 1: "a local model serves one request at a time anyway, and it keeps the VRAM footprint
flat" (diff lines 56-59). A local Ollama server does one of two things with four requests for the
same model:

- It queues them. Nothing gets faster; each case now waits for the others (see problem 2).
- It runs them in parallel slots (`OLLAMA_NUM_PARALLEL` above 1). Each slot gets its own KV
  cache, allocated when the model loads, so the chat model's footprint grows by about three more
  KV caches. The budgeted tags fit the 5 GB budget with one; `./slop vram` estimates one; on a GPU
  shared with other applications the extra lands on someone else's memory or pushes layers to the
  CPU.

The description's measurement (40 minutes down to 15 on a local `chain` run) is itself the tell:
that speed-up is only possible in the second case, so the model ran with several KV caches.

The default also reaches a command the description does not mention: `./slop compare` runs every
engine through `run_eval`, so comparisons go concurrent too. And it goes against a rule the rest
of the project is built around: the web app's job queue runs one piece of LLM work at a time
because "two browser tabs asking at the same time must not make the model server load a second
copy or run two generations side by side" (docstring of `src/slop_academy/web/jobs.py`). An eval
run in a terminal next to `./slop serve` now does exactly that, four times over.

Fix: default 1. Allow more only when asked (`--jobs`), and warn, or refuse under
`SLOP_VRAM_STRICT`, when the chat or judge model is a local one.

### 2. Latency numbers change meaning, and the run records cannot tell

Kind: silent behaviour change.

Each row's `latency_s` is the wall-clock time of that case's answer, so with requests queued it
includes the time spent waiting behind the other cases. `mean_latency_s` rises by up to the
concurrency factor. `./slop eval diff` always compares `mean_latency_s` (`diff_results` in
`src/slop_academy/evals/report.py`) and gives it a verdict, so a diff between a sequential
baseline and a concurrent run reports a latency regression that no code change caused, which is
exactly the kind of evidence lab 08 asks you to trust.

The new setting (diff line 44) is also missing from `SETTING_KEYS` in
`src/slop_academy/evals/experiments.py`,
the list of settings that "change what a run measures", so the experiment record of a concurrent
run looks identical to a sequential one. Nothing in the report says why the numbers moved.

Fix: add `eval_concurrency` to `SETTING_KEYS`; flag latency as not comparable when the two runs
differ in it (or measure time spent queued separately).

### 3. The test fixture pins the old behaviour, hiding the tests that caught the problem

Kind: missing test.

The diff adds `SLOP_EVAL_CONCURRENCY=1` to the autouse fixture in `tests/conftest.py` (diff lines
95-97). Remove that line and run the suite: `test_case_hook_sees_every_case_in_order` and
`test_a_hook_that_raises_ends_that_case_only` in `tests/test_lab_hooks_31_34.py` fail (sometimes
one, sometimes both, depending on thread timing), and `test_eval_rows_and_report_count_cache_hits`
in `tests/test_lab_hooks_27_30.py` fails every time. The suite already knew:

- `CaseHook` (`src/slop_academy/evals/runner.py`) is called around each case, and its users
  depend on the calls being sequential. A budget guard (lab 32) decides in `before_case` whether
  to start a case; with four in flight it lets three more start before the first one's spend is
  recorded, and its hook is now called from several threads with no lock.
- The semantic-cache measurements (lab 27) rely on the first question of a paraphrase pair
  finishing before the second starts; run together, both miss and the hit rate drops.

The rationale in the comment ("the fake chat models hand out scripted replies in order") is
partly true and beside the point: the fix for an order-dependent fake is a different fake, not
forcing the code under test back to the old default everywhere. With the pin in place, no test in
the suite runs the shipped default.

The one new test is weaker than it looks (diff lines 113-120). It uses `retrieval_only`, which
skips cases without expected sources, and the fixture dataset from `test_evals.golden` has exactly
one such case: the "same order" assertion compares two one-row lists. No engine, judge, hook or
tracing path is exercised concurrently, and the test mutates `runtime.settings` in place instead
of building its own settings.

Ask for: the conftest line removed; hook and cache tests that run with concurrency 1 explicitly
where the sequence matters; a documented threading contract for `CaseHook` (and a lock, or a
serialised hook call, in the runner); a concurrency test with several cases through an engine.

## A review comment that would do the job

> Requesting changes. Please keep the default at 1: a local Ollama either queues the requests
> (no gain, inflated latency) or runs parallel slots with a KV cache each, which breaks the VRAM
> budget; the 40-to-15-minute result suggests the second. `./slop compare` goes concurrent too. `eval_concurrency` needs to be in `SETTING_KEYS`, since
> it changes `mean_latency_s` and `./slop eval diff` will report the difference as a regression.
> And please drop the conftest pin: without it, the `CaseHook` order tests and the cache-hit test
> fail, which is the suite telling us that hooks (lab 32's budget guard) and the cache measurements
> assume sequential cases. The new test compares a single row.
