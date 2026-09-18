# LangGraph graph API

LangGraph models an application as a `StateGraph`: a shared state schema, nodes that read the state
and return partial updates, and edges that decide which node runs next.

## State and reducers

The state is usually a `TypedDict`. A field annotated with a reducer, for example
`Annotated[list, operator.add]`, accumulates updates instead of overwriting them. Nodes return
only the keys they change.

## Edges and conditional edges

`add_edge("a", "b")` always goes from a to b. `add_conditional_edges("grade", route_fn, {...})`
calls a routing function on the state and maps its return value to the next node. The special
nodes `START` and `END` mark entry and exit. Loops are allowed; the `recursion_limit` in the run
config caps the number of steps.

## Persistence and checkpointers

Compiling with a checkpointer, `graph.compile(checkpointer=SqliteSaver(conn))`, saves the state
after every step under the `thread_id` passed in `config={"configurable": {"thread_id": "t1"}}`.
Running again with the same thread id continues from the saved state, which gives conversation
memory and crash recovery.

## Human in the loop

Calling `interrupt(payload)` inside a node pauses the graph and surfaces the payload to the caller
under the `__interrupt__` key. The caller resumes with `graph.invoke(Command(resume=value), config)`
and the node receives `value` as the return value of `interrupt`. A checkpointer is required.

# Corrective RAG

Corrective RAG grades retrieved documents for relevance before generating. When too few documents
are relevant it rewrites the query and retrieves again, up to a small limit, and refuses when the
evidence is still weak. In LangGraph this is a loop built from a conditional edge.
