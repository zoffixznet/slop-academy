# LangChain Expression Language

LangChain Expression Language (LCEL) composes runnables with the pipe operator. A prompt
template, a chat model and an output parser are all runnables, so `prompt | model | parser`
builds a chain that supports `invoke`, `batch` and `stream` without extra code.

## Runnables

Every LCEL component implements the Runnable interface. `RunnableLambda` wraps a plain Python
function, `RunnablePassthrough` forwards its input unchanged, and `RunnableParallel` runs several
runnables on the same input and returns a dict of their outputs. A common retrieval pattern is
`{"context": retriever, "question": RunnablePassthrough()} | prompt | model`.

## Structured output

`model.with_structured_output(Schema)` returns a runnable that produces an instance of a Pydantic
model instead of a message. With Ollama the `json_schema` method passes the schema to the server,
which constrains decoding so the output parses. Passing `include_raw=True` returns the raw message,
the parsed object and any parsing error, which lets the caller retry with the error text.

# Agents in LangChain 1.0

`create_agent(model, tools, system_prompt=..., middleware=[...], response_format=...)` builds a
tool-calling agent on top of LangGraph. Legacy chains and retrievers such as MultiQueryRetriever
moved to the `langchain-classic` package in LangChain 1.0.

## Middleware

Middleware hooks into the agent loop: `before_model`, `after_model`, `wrap_model_call` and
`wrap_tool_call`. The built-in `PIIMiddleware` detects emails, credit cards and API keys and can
redact, mask, hash or block them. A hook can end the run early by returning `{"jump_to": "end"}`.
`SummarizationMiddleware` compresses long histories and `HumanInTheLoopMiddleware` pauses before
sensitive tool calls.

## Structured responses

`response_format` accepts a Pydantic model. `ToolStrategy` asks the model to call a synthetic tool
whose arguments are the structured response; `ProviderStrategy` uses the provider's native
structured output. The final object is returned under the `structured_response` key.
