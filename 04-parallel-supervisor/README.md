# Exercise 4 — Multi-agent supervisor: a team of parallel agents

The strongest shape — [`graph.py`](graph.py). A **supervisor** decides which specialist
sub-agents a request needs (Knowledge / Records / Eligibility), dispatches the chosen ones
**in parallel** with `Send`, a reducer merges their findings, and a finalize step
synthesizes and files the request. Each specialist is itself a `create_agent` (Exercise 1)
with a focused prompt and a small toolset — so this exercise composes the whole lesson.

Watch which specialists it consults (it varies by request) and that they overlap in time.

**The honest part:** for this task it's overkill — one Exercise 2 agent already answers,
and two specialists redundantly call `get_employee`. Multi-agent pays off only when
subtasks are genuinely independent and each benefits from a focused prompt/toolset.

```bash
# with the shared server running (cd ../server && python server.py):
python graph.py
```
