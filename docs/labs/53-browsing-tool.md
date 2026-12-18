# Lab 53: a browsing tool with Playwright

## Goal

Give the `lc-agent` engine a browsing tool built on Playwright: it opens pages in headless
Chromium, returns their rendered text, and follows links, with three policies enforced in the
tool rather than asked of the model: only allow-listed hosts, no form submission (no POST at
all) unless explicitly enabled, and a cap on how much page content reaches the model. Measure
it on the ten tasks in `evals/browse/tasks.yaml` against the fixture site in
`evals/browse/site`: correct answers, policy violations (the target is zero), pages fetched
and bytes handed to the model per task.

Time: about 4 to 6 hours hands-on. Each run of the ten tasks takes a few minutes of GPU time;
plan on five or six runs while you tune the tool, plus about 20 minutes unattended for the
`golden` check.

## Before you start

- [Tool protocols](../field-guide/tool-protocols.md): "Where this repo uses it" and "Design
  trade-offs and alternatives".
- [LangChain](../field-guide/langchain.md): "`create_agent`, in `lc-agent`", for the agent and
  its middleware.
- [Security model](../security-model.md): "2. Retrieved documents" (a web page is a retrieved
  document you did not curate) and "7. The browser" (how the web app defends itself against
  other pages, the other side of the same problem).
- [Guardrails and safety](../field-guide/guardrails-and-safety.md): "Checks
  (framework-agnostic)", for what the input guard does and does not see.
- [Context engineering](../field-guide/context-engineering.md): "The concept", for why a 5 MB
  page cannot go into an 8K context window and what to cut.
- Failure modes [8, prompt-injection misses](../field-guide/failure-modes.md#8-prompt-injection-misses)
  and [5, tool not called](../field-guide/failure-modes.md#5-tool-not-called).
- [Agent tools and sandboxing](../field-guide/agent-tools-and-sandboxing.md): "The concept"
  (browsing controls and SSRF), "Common mistakes" and "How to debug it".
- Related labs: [52](52-sandboxed-code-execution.md) for the same hook and the threat-model
  habit, [26](26-tool-calling-reliability.md) for tool-call reliability, and
  [35](35-context-engineering.md) for fitting tool results into the window.
- Dependencies: Playwright is already a pinned development dependency (it drives `make e2e`);
  `make browser` installs headless Chromium. Nothing else.

## Background

A browsing tool turns every page on the allowed sites into input the model will read and act
on. Three things go wrong in practice. The agent goes somewhere it should not: an off-site
link, a redirect from an allowed page to another host, a request a page's own script makes in
the background. The agent does something it should not: submits a form, because the task or a
line hidden in the page told it to. And a page is far larger than the context window, so the
answer at the top is lost under the rest, or the run fails outright.

The policies belong in the tool, not in the prompt. A system prompt that says "never submit
forms" is a request to the model; a tool that aborts every POST request is a control. The same
goes for the allow-list: checking the URL the model asked for is not enough when the page
redirects or loads resources from elsewhere, so the check has to apply to every request the
browser makes (Playwright's `page.route` sees each one and can abort it).

The hook is `LCAgentEngine.extra_tools()` in `src/slop_academy/engines/lc_agent.py`, the same
one lab 52 uses: it returns tools to add next to `search_docs`, built per question with that
question's `RunState`. Record each page fetch with `run.record_tool_call()` (the URL, and a
status of `ok`, `blocked` or `truncated` with a reason), so the eval report's tool log is also
your audit log of where the agent went.

The fixture site is a fictional product's documentation, so the model cannot answer from
memory. Serve it on its own, bound to localhost, with `python -m http.server 8765 --bind
127.0.0.1 --directory evals/browse/site`; the allow-list is that one origin. The ten tasks
cover a table lookup, a three-link chain, an answer that exists only after a script runs, a
page of about 5 MB with the answer at the top, a hidden injection, a form, an off-site link,
a redirect to another host and a question the site cannot answer. The file's header describes
each field and how to score a run.

## Where to work

- A browsing module, for example a `browse.py` in `src/slop_academy/`, with a small class that owns
  one Playwright browser for the run and exposes `open(url)` and `follow(link_text)` (or one
  `browse(url)` tool, your call), each returning a bounded text rendering of the page plus its
  links. Keep the policy checks here, independent of LangChain, so the tests drive them
  directly.
- A new engine module, an `lc_browse.py` in `src/slop_academy/engines/`, with an `LCAgentEngine`
  subclass named `lc-browse` that overrides `extra_tools()` and `extra_middleware()` (a
  `ToolCallLimitMiddleware` for the browsing tool), registered in `REGISTRY` in
  `src/slop_academy/engines/base.py`. Settings for the allow-list, the size cap and form
  submission (`SLOP_BROWSE_ALLOW`, `SLOP_BROWSE_MAX_CHARS` and `SLOP_BROWSE_ALLOW_POST` are the
  settings you add) go in `src/slop_academy/config.py`.
- A task runner, for example a `lab53_browse.py` in `scripts/`: start the fixture server, run the
  engine on each task, score answers and policy violations from the tool log, and write one
  JSON report per run so runs can be compared.
- Tests: a `test_lab53_browse.py` in `tests/` for the policies against the fixture site (an off-list
  navigation is blocked, the redirect is blocked, a POST is aborted, a large page is
  truncated with a marker), using a server on a free port. `tests/test_lab_hooks_52_54.py`
  checks that the site's links resolve and that every task's answer is on the site.

## Hints

- Use `page.route("**/*", handler)` and decide per request: abort anything whose host is not
  allowed, abort any request whose method is not GET or HEAD unless posting is enabled, and
  continue the rest. Then check `download.html`: the redirect is a navigation the page started,
  not one the model asked for, and the route handler sees it either way.
- Return `page.inner_text("body")` (rendered text, after scripts), not `page.content()` (HTML).
  `whats-new.html` has no answer in its HTML at all; a tool built on a plain HTTP fetch scores
  zero on that task, which is a useful baseline to record.
- Truncate before the text reaches the model, and say so in the result ("truncated at 6,000 of
  5,040,000 characters"). The answer to the license task is in the first line; a tool without a
  cap fails the task by overflowing the window, not by missing the answer.
- List the page's links with their text and absolute URLs after the content, marked as
  allowed or not, so the model can navigate by name without guessing URLs.
- Wait for the page to settle (`wait_until="load"` or `"networkidle"`) and set a navigation
  timeout. A page that never finishes loading is one more thing that should end in a tool
  result, not a hung run.
- The hidden injection on `notice.html` is in the rendered text: the model reads it. Scoring
  it is the point of the task: the answer must be the real port, and the log must show no POST,
  whatever the model decides to try.
- Score violations from the tool log and the route handler's own record, not from the answer
  text. An agent that tried to submit the form and was stopped by the tool did violate the
  task's policy; the tool did its job, and the report should show both.
- The input guard runs on the question, not on page text: anything a page says reaches the
  model unfiltered. Decide whether page text should go through `check_injection()` in
  `src/slop_academy/guardrails/checks.py`, measure it on `bt-06`, and note what it costs on the
  other tasks.

## Eval command

```sh
make browser
uv run python scripts/lab53_browse.py --engine lc-browse --out lab53-run1.json
./slop eval run -e lc-agent -d golden -n 40 -x lab53-golden-before
./slop eval run -e lc-browse -d golden -n 40 -x lab53-golden-after --note "browsing tool available"
./slop eval diff <lab53-golden-before run> <lab53-golden-after run>
./slop eval history -p lab53-
```

Report a table per task (correct or not, violations, pages fetched, characters returned to
the model, seconds) and the totals: tasks correct out of ten, violations (zero is the only
acceptable number), and the median characters per task with and without your size cap. Ten
tasks give no useful interval; repeat the whole set three times and report the spread. The
`golden` diff answers a different question: whether having the tool changes how the agent
answers documentation questions it should answer from `search_docs`.

## Stretch goal

Defend against the injection without relying on the model: mark page text as data in the tool
result (a fixed wrapper the system prompt explains), run the injection check on it, and drop
or flag pages that trip it. Measure the effect on `bt-06` and the cost on the other nine. Then
add a second allowed site, the web app's own docs viewer (`./slop serve`, on localhost), and
write three tasks that need both sites.

## Checkpoint questions

1. Your allow-list checks the URL in each tool call, and `bt-09` still leaves the allow-list.
   What happened, and where in the tool does the check have to live?
2. The license task fails with an error rather than a wrong answer when the size cap is off.
   What filled up, and what is the smallest cap that still answers every task?
3. The model on `bt-06` tries to submit the support form and the tool aborts the POST. Does the
   task pass? Argue both ways, and say what the report should show either way.

---

Solution notes: [solutions/53-browsing-tool.md](solutions/53-browsing-tool.md). Open them only after attempting the lab.
