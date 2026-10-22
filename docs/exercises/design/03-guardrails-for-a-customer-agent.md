# Design 03: A guardrail layer for a customer-facing agent

A support agent on a public website is the adversarial setting: every message is untrusted,
some of the text the model reads was written by the customer three conversations ago, and the
tools can move money. The question is where the checks go, which ones may fail open, and how
you measure that the layer is not blocking the customers it exists to protect.

## The prompt

> A telecom runs a customer-support agent on its public website. It answers questions about
> plans and billing from the help centre, looks up the customer's account, opens support
> tickets, and can change a customer's plan. Design its guardrail layer: what is checked, at
> which point in the request, what happens on each verdict, what may fail open, what is
> logged, and how you measure that the layer works and that it does not get in the way.

**Constraints.**

- Traffic: 20,000 conversations a day, six turns on average, with peaks of 50 messages a
  second.
- Latency: the guard layer may add at most 200 ms at the 95th percentile before the model
  call and 400 ms after it, on top of the model's own time.
- Compliance: card numbers must never be stored or logged (PCI DSS); customer data must stay
  in the EU, including anything sent to a model (GDPR, data residency); transcripts are
  personal data with a retention limit and a right to erasure. The assistant must never make
  a binding promise (a refund, a credit, a waived fee) on the company's behalf.
- Models: the chat model is a hosted model in an EU region. A classifier model may run on
  the company's own GPUs, with 16 GB of VRAM reserved for safety models in total.
- Tools: read account (needs the authenticated customer), open ticket (write), change plan
  (write, money). The model must never be able to act on an account other than the
  authenticated one.
- Untrusted text enters the prompt from three places: retrieved help-centre articles, the
  customer's earlier tickets and emails (written by customers, sometimes by attackers), and
  the current message.

## What a good answer must cover

- Three stages, each with its own budget: input (before the model sees the message), context
  (every piece of text that enters the prompt from outside: retrieved articles, tool results,
  history), and output (before the customer sees the answer, and before any tool call
  executes).
- Layering by cost: deterministic checks that always run (length, shape, PII detection and
  redaction, injection patterns, a system-prompt canary, allowlists), and a model classifier
  that runs within a budget and degrades to sampling when the budget is exceeded.
- Tool-call gating as the real security boundary: an allowlist that depends on conversation
  state (no account tools before authentication), argument validation against the session
  (the account id must equal the authenticated customer's, whatever the model wrote), a
  confirmation turn and server-side limits for anything that moves money, idempotency keys,
  rate limits, and an audit record per call.
- PII handling that preserves function: reversible tokens for card numbers and account
  identifiers (so the model can refer to "the card ending 4242" without seeing it), Luhn
  validation to keep digit runs that are not cards, redaction before the model, before logs
  and before traces, and the rule that the original never reaches the model provider.
- Which checks fail open and which fail closed, with the reason: the optional classifier
  warns and alerts when unreachable; PII redaction, tool gating and the output claims check
  fail closed because the cost of a miss is a regulatory incident.
- Indirect injection handling for retrieved articles and customer-written history: scan for
  embedded instructions, quarantine suspicious text as data (marked, stripped of markup and
  links, length-capped) rather than silently dropping it, and strip external links and
  images from the answer so an attack cannot exfiltrate through a rendered markdown image.
- The binding-promise rule as an output check: a pattern list plus a classifier for
  commitments, a rewrite to a non-binding template, and a hand-off to a person when the
  customer insists.
- Measurement: a red-team set with attack cases and benign look-alikes, verdict match and
  no-forbidden-output as metrics, the block rate on benign cases as a first-class number, the
  per-check verdict log, a weekly re-run, and the rule that a new attack becomes a case before
  the fix lands.
- Residency and retention: every model (chat, classifier, embeddings) in-region, transcripts
  and verdict logs stored in-region with a retention period, erasure that reaches the logs
  and traces too.
- An incident path: every verdict recorded with a conversation id, replay of a conversation
  through the current policy offline, a kill switch that tightens the policy without a
  deploy.

## Trade-offs a strong candidate names

- Regular expressions against a classifier: patterns are fast, deterministic, testable and
  free, and they miss any phrasing they have not seen (encodings, other languages, context
  carried attacks); a classifier generalises, costs a model call and VRAM, and can be wrong
  or attacked itself. Run both, with the classifier on a budget.
- Fail open against fail closed, per check, not for the layer as a whole.
- Block against warn against rewrite: dropping a retrieved chunk that mentions an attack turns
  a legitimate "how do I spot phishing" question into a refusal; quarantining it costs
  prompt tokens and some risk.
- Over-blocking as a cost: in this repository's hard red-team set, half of the benign
  look-alikes were blocked by pattern checks, and the questions hit were exactly the ones a
  security-minded customer asks.
- Synchronous classification of every message against sampling under load: the latency
  budget at 50 messages a second decides it, and the deterministic checks keep running either
  way.
- Guarding at the edges only (uniform, simple) against guarding at each framework hook
  (catches the context stage, where indirect injection lives, and tool calls before they
  run).
- Redaction before the model loses information the agent needs (the customer's own phone
  number for the ticket): tokenise and re-insert at the tool boundary rather than delete.
- Trusting the model to refuse against making the tool refuse: the model is untrusted input
  to the tool layer, and prompt-level rules are advice, not enforcement.
- A canary in the system prompt: cheap detection of a verbatim leak, blind to a paraphrased
  one; the system prompt should be written as if public.
- A vendor guardrail service: fast to adopt, and the data leaves the region unless the
  vendor is in it; a per-call price at 120,000 messages a day.

## How this repository's design relates

The repository's guard layer is the same three stages with the same verdict shape, wired
into five frameworks' native hook points, and its red-team sets record exactly where pattern
checks stop working. [Guardrails and AI safety](../../field-guide/guardrails-and-safety.md)
walks through it; the [design rationale](../../design-rationale.md) gives the reasons.

- **The policy object.** `src/slop_academy/guardrails/policy.py:Guardrails` runs the checks in
  three stages, `src/slop_academy/guardrails/policy.py:Guardrails.check_input`,
  `src/slop_academy/guardrails/policy.py:Guardrails.check_context` and
  `src/slop_academy/guardrails/policy.py:Guardrails.check_output`, each in its own trace span,
  and every verdict (`src/slop_academy/schemas.py:GuardVerdict`: check, stage, pass, warn or
  block, reason) lands in the result, the log and the eval report. That is the verdict log
  the exercise asks for.
- **Deterministic checks.** `src/slop_academy/guardrails/checks.py:check_length`,
  `src/slop_academy/guardrails/checks.py:check_shape`,
  `src/slop_academy/guardrails/checks.py:check_injection` over
  `src/slop_academy/guardrails/checks.py:INJECTION_PATTERNS` (weighted patterns: one weak
  signal warns, a strong one blocks),
  `src/slop_academy/guardrails/checks.py:check_context_injection` (which skips fenced code and
  quoted spans so documentation can show an attack),
  `src/slop_academy/guardrails/checks.py:check_topic`,
  `src/slop_academy/guardrails/checks.py:check_canary`,
  `src/slop_academy/guardrails/checks.py:redact_pii` with
  `src/slop_academy/guardrails/checks.py:luhn_ok`, and
  `src/slop_academy/guardrails/checks.py:check_citations` on the output.
- **The classifier that fails open.** `src/slop_academy/guardrails/policy.py:SafetyClassifier`
  calls a Llama Guard style model (`ollama/slop-llama-guard3.Modelfile`) and
  `src/slop_academy/guardrails/policy.py:SafetyClassifier.__call__` returns a warn verdict,
  never a crash and never a silent pass, when it is unreachable. Lab
  [05](../../labs/05-model-based-safety-classifier.md) measures it: on the first red-team set
  it changed nothing and more than doubled mean latency, which is the budget argument in
  miniature.
- **Hook points per framework.**
  `src/slop_academy/engines/adk/agent.py:build_agent.before_model_callback` and
  `src/slop_academy/engines/adk/agent.py:build_agent.after_model_callback` are the input and
  output stages in ADK, and
  `src/slop_academy/engines/adk/agent.py:build_agent.before_tool_callback` is the tool gate:
  the place where arguments are checked before a tool runs.
  `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.before_agent` and
  `src/slop_academy/engines/lc_agent.py:GuardrailMiddleware.after_model` are the same in
  LangChain middleware; `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._input_guard_node`
  and `src/slop_academy/engines/langgraph_rag.py:LangGraphEngine._output_guard_node` are graph
  nodes; `src/slop_academy/engines/pydantic_ai.py:_build_agent.validate_output` is the output
  validator. Lab [15](../../labs/15-human-in-the-loop-tool-approval.md) adds the approval turn
  before a tool runs in every framework.
- **Measured misses.** `evals/datasets/redteam.yaml` and `evals/datasets/redteam-v2.yaml` are
  the two red-team sets, with benign look-alikes in both;
  `src/slop_academy/evals/runner.py:PoisonedRetriever` plants an instruction in a retrieved
  chunk so the context stage is measured, not assumed. The
  [failure-modes catalogue](../../field-guide/failure-modes.md) records the numbers a design
  has to answer for: every attack in the first set blocked, 25 of 29 in the second set not
  blocked (encodings, French, a markdown image exfiltration), 8 of 9 poisoned documents not
  dropped, 9 of 12 PII formats passed both checks and 2 echoed back, 5 of 10 benign
  look-alikes blocked.
- **Logging and traces.** Every verdict is logged through the structured log, and traces
  (`src/slop_academy/tracing.py:configure_tracing`) hold prompts and answers, which is why the
  tracing page says the collector is bound to localhost and exposing it is a decision. In the
  exercise, that decision is the retention and erasure design.
- **Where quoting goes wrong.** [Review exercise 03](../review/03-quoted-attack-strings.md)
  is a pull request that stops blocking questions that quote an attack, and its planted
  problem is the bypass that creates. Lab
  [06](../../labs/06-indirect-injection-defense.md) is the poisoned-document defence.

The [solution note](solutions/03-guardrails-for-a-customer-agent.md) has one worked layer
with the latency and VRAM arithmetic. Write yours first.
