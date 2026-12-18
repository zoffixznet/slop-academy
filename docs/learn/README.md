# Learning guides

These guides explain the ideas the course is built on from first principles, in plain language
with worked examples, for an engineer who is new to building with language models. Each
level's guides come first in that level: read them before its reading and labs.

| # | Guide | Time | Level |
|---|---|---|---|
| 1 | [What a language model actually does with your text](01-how-language-models-work.md) | 30 min | Level 0 |
| 2 | [Tokens, the context window and what a chat really is](02-tokens-context-and-chat.md) | 25 min | Level 0 |
| 3 | [RAG from first principles: answering from documents instead of memory](03-what-rag-is.md) | 30 min | Level 0 |
| 4 | [Embeddings: turning meaning into numbers you can search](04-embeddings-and-similarity.md) | 25 min | Level 1 |
| 5 | [Keyword search, hybrid search and how two rankings become one](05-keyword-and-hybrid-search.md) | 20 min | Level 1 |
| 6 | [Prompts are code: instructions, examples and system prompts](06-prompting-basics.md) | 25 min | Level 1 |
| 7 | [Getting data, not prose: schemas, validation and retries](07-structured-output.md) | 25 min | Level 1 |
| 8 | [How do you know it works? Evals from scratch](08-evals-from-scratch.md) | 30 min | Level 1 |
| 9 | [Is the difference real? Just enough statistics for evals](09-statistics-for-evals.md) | 30 min | Level 1 |
| 10 | [Why the same prompt gives different answers: sampling, temperature and confidence](10-sampling-and-logprobs.md) | 25 min | Level 1 |
| 11 | [Prompt injection and guardrails: when text is both data and instructions](11-prompt-injection-and-guardrails.md) | 30 min | Level 1 |
| 12 | [Running a model on your own GPU: weights, quantization and memory](12-running-models-locally.md) | 30 min | Level 1 |
| 13 | [Tools and agents: letting the model decide what to do next](13-tool-calling-and-the-agent-loop.md) | 30 min | Level 2 |
| 14 | [MCP and friends: tools that live in another process](14-mcp-and-tool-protocols.md) | 30 min | Level 2 |
| 15 | [LangChain, LangGraph, PydanticAI and Google ADK: what each is and why there are four](15-why-frameworks.md) | 35 min | Level 2 |
| 16 | [Graphs, state and checkpoints: workflows that branch, pause and resume](16-graphs-state-and-checkpoints.md) | 30 min | Level 2 |
| 17 | [Seeing inside a run: traces and spans](17-tracing-and-observability.md) | 25 min | Level 2 |
| 18 | [When first-pass search is not enough: reranking, query rewriting and filters](18-better-retrieval.md) | 30 min | Level 2, RAG depth |
| 19 | [Memory is just text you choose to send again](19-memory-and-context-management.md) | 30 min | Level 2, RAG depth and Agents |
| 20 | [Can you trust the grader? Agreement, bias and noise in LLM judges](20-judging-the-judge.md) | 25 min | Level 2, Evals |
| 21 | [Designing so that injection cannot hurt: trust boundaries, least privilege and sandboxes](21-securing-llm-systems.md) | 30 min | Level 2, Safety |
| 22 | [From one prompt to many users: latency, streaming and serving](22-serving-and-streaming.md) | 35 min | Level 2, Serving |
| 23 | [More than one agent: when splitting the work helps and when it does not](23-multi-agent-systems.md) | 30 min | Level 3 |
| 24 | [Inside the index: approximate search, compression and beyond one vector per chunk](24-inside-vector-search.md) | 30 min | Level 3, RAG depth |
| 25 | [Changing the model itself: what fine-tuning is and when it is worth it](25-fine-tuning-basics.md) | 35 min | Level 3, RAG depth, Evals and Safety |

Start with guide 1. [The learning path](../learning-path.md) lists each guide at the top of its
level, and `./slop curriculum` shows them first under each level.

Some pages include diagrams written as Mermaid: code blocks that start with `` ```mermaid ``
and a line such as `flowchart LR`. GitHub shows them as pictures, and so does VS Code with the
"Markdown Preview Mermaid Support" extension; any other viewer shows them as text, which is
still readable.
