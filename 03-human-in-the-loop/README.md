# Exercise 3 — Human-in-the-loop: pause for approval

Exercise 2's graph plus **one node** — [`graph.py`](graph.py). Reads run freely, but
before the **write** tool (`create_access_request`) fires, the graph `interrupt()`s,
suspending mid-run; a human approves or rejects, and `Command(resume=...)` continues from
that exact point. This needs a **checkpointer** (`InMemorySaver`) to make the pause
durable — the capability no chain or plain loop can offer.

It's interactive: you'll be prompted to approve. Try both answers.

```bash
# with the shared server running (cd ../server && python server.py):
python graph.py            # approve (y) → files the request
python graph.py            # reject (n) → the model explains the denial
```
