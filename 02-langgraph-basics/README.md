# Exercise 2 — LangGraph: the model wires it

The same Webex task as an explicit **`StateGraph`** — [`graph.py`](graph.py). Typed state
with an `add_messages` reducer, a model node, a `ToolNode`, and a conditional edge that
routes on what the model decided. The edge from `run_tools` back to `model` is the **cycle** —
the ReAct loop you hand-wrote in Lesson 8, now drawn as a graph.

Compare it to Exercise 1: the model chooses the steps, and you write less code for more
flexibility.

```bash
# with the shared server running (cd ../server && python server.py):
python graph.py
```
