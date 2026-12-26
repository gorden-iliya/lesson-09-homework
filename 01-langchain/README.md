# Exercise 1 — LangChain: you wire the workflow

The Webex task, two ways, both in LangChain:

- **[`chain.py`](chain.py)** — the whole workflow as a fixed LCEL pipeline
  (`extract → look up → RunnableBranch → file → answer`). You choose every step.
- **[`agent.py`](agent.py)** — the *same task* via `create_agent`: one call, the loop
  hidden. The bridge to Exercise 2 (what it returns is a graph).

The point: feel how much you wire by hand in the chain, and how `create_agent` trades that
control for brevity. Read the LCEL syntax; don't build your work on it.

```bash
# with the shared server running (cd ../server && python server.py):
python chain.py
python agent.py
```
