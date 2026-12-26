# Lesson 9 Homework: Task Summary with Code

Each task has a goal, the code to change, how to run it, and what "done" looks like.
Full instructions are in [README.md](README.md).

| # | Task | File | Key idea |
|---|------|------|----------|
| 1 | Version wall | `server/server_v2.py` (copy of `server.py`) | A framework caps your dependency versions |
| 2 | Reflection loop | `04-parallel-supervisor/graph.py` | Review the findings, retry at most once |
| 3 | Durable approvals | `03-human-in-the-loop/graph.py` | Checkpoint on disk instead of in RAM |
| 4 | Top-level router | `05-router/graph.py` (new) | One request, one handler |

Tasks 2-4 need the MCP server running in a second terminal, on `mcp` 1.x:

```powershell
cd server
python server.py
```

---

## Task 1: Feel the version wall

**Goal:** see that `langchain-mcp-adapters` works only with `mcp` 1.x, so using it blocks
the SDK upgrade.

**Code:** copy `server/server.py` to `server/server_v2.py` so the 1.x server stays available
for the other tasks. Change only the setup and the last line.

Before (1.x):

```python
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.server import Settings as _FastMCPSettings

_FastMCPSettings.model_rebuild()
mcp = FastMCP("novaops-assistant", host="127.0.0.1", port=9876)
# ... tools ...
mcp.run(transport="streamable-http")
```

After (2.x):

```python
from mcp.server import MCPServer

mcp = MCPServer("novaops-assistant")          # no host/port here any more
# ... every @mcp.tool() and docstring stays exactly the same ...
mcp.run(transport="streamable-http", host="127.0.0.1", port=9876)
```

Delete the `_FastMCPSettings` import and its `model_rebuild()` call; they are 1.x only.

**Run:** stop the server before each `pip install`.

```powershell
pip install "mcp>=2"      # pip warns about a conflict with langchain-mcp-adapters
python server/server_v2.py                  # terminal 1
python 02-langgraph-basics/graph.py         # terminal 2

pip install "mcp<2"       # restore the pin when finished
```

**Done when** you have seen all four results:

| | `server_v2.py` | `02-langgraph-basics/graph.py` |
|---|---|---|
| `mcp>=2` | runs | `ImportError: ... 'RequestContext'` |
| `mcp<2` | `ImportError: ... 'MCPServer'` | runs (with the original `server.py`) |

### Code explanation

The port changes only how the server is created and started. The six tools stay the same.

**1. Import.** In 2.0, `MCPServer` replaces `FastMCP`. Each import works on only one major
version, so one file written this way can't run on both.

```python
from mcp.server.fastmcp import FastMCP    # 1.x
from mcp.server import MCPServer          # 2.x
```

**2. Remove the settings workaround.** These lines only silence a pydantic warning caused by
`FastMCP`'s settings class. The import would fail on 2.x, so delete both.

```python
from mcp.server.fastmcp.server import Settings as _FastMCPSettings
_FastMCPSettings.model_rebuild()
```

**3. Create the server.** The constructor now describes what the server *is* (its name), not
where it listens. The variable is still called `mcp`, so every `@mcp.tool()` line keeps
working.

```python
mcp = FastMCP("novaops-assistant", host="127.0.0.1", port=9876)    # 1.x
mcp = MCPServer("novaops-assistant")                               # 2.x
```

**4. The tools: no change.** `@mcp.tool()` registers the function as a tool. The function name
becomes the tool name, the type hints become its input schema, and the docstring tells the
model when to use it. That's why the docstrings must stay as they are.

```python
@mcp.tool()
def get_employee(query: str) -> list[dict]:
    """Look up NovaOps employees by employee id, email, or (partial) name."""
    return db.get_employee(query)
```

**5. Start the server.** The host and port move here because they only matter for HTTP
transports; `stdio` has no port. The URL is still `http://127.0.0.1:9876/mcp`.

```python
mcp.run(transport="streamable-http")                                  # 1.x
mcp.run(transport="streamable-http", host="127.0.0.1", port=9876)     # 2.x
```

**Why the exercises still fail on 2.x.** The server isn't the problem. The failure is on the
client side, in this import chain:

```
graph.py -> common.py -> langchain_mcp_adapters -> from mcp.shared.context import RequestContext
```

2.0 removed `RequestContext` from that module, so Python stops with an `ImportError` before
`graph.py` contacts the server.

A virtualenv holds only one version of `mcp`, so the two halves can't share one. **That's the
lesson:** the adapter you depend on decides which SDK version you can use.

---

## Task 2: Give the supervisor a reflection loop

**Goal:** after the specialists report, check whether the evidence is sufficient. If not,
ask the same specialists a sharper question, once.

```
START -> plan -> worker(s) -> review -- enough ----> finalize -> END
                    ^            |
                    +- need_more-+   (two rounds in total)
```

**Code**, all in `04-parallel-supervisor/graph.py`.

1. Add the review prompt and schema, and two state fields:

```python
MAX_ROUNDS = 2

REVIEW_PROMPT = (
    "You review evidence gathered by a specialist team. Decide 'enough' if it is "
    "sufficient to answer the request, otherwise 'need_more'. For 'need_more', write a "
    "short follow-up instruction telling the specialists which facts to look up next. They "
    "can only search the knowledge base, employee records, subscriptions and policies; they "
    "cannot contact the employee, so never ask the employee for details."
)


class Review(BaseModel):
    decision: Literal["enough", "need_more"]
    follow_up_request: str = Field(
        default="", description="Sharper request for the team; empty when 'enough'."
    )


class SupervisorState(TypedDict):
    request: str
    plan: list[str]
    findings: Annotated[list, operator.add]
    round: int               # new: starts at 1
    follow_up_request: str   # new: non-empty means "run another round"
    answer: str
```

2. Inside `build_graph`, add the review node and its routing function:

```python
    async def review(state: SupervisorState) -> dict:
        """Decide whether the evidence is enough, or write a sharper request."""
        if state["round"] >= MAX_ROUNDS:
            trace("review", "round limit reached -> finalize")
            return {"follow_up_request": ""}

        evidence = "\n\n".join(f"[{f['agent']}]\n{f['summary']}" for f in state["findings"])
        verdict = await model.with_structured_output(Review).ainvoke([
            SystemMessage(REVIEW_PROMPT),
            HumanMessage(f"Request: {state['request']}\n\nEvidence:\n{evidence}"),
        ])
        trace("review", f"round {state['round']}: {verdict.decision}")
        if verdict.decision == "enough":
            return {"follow_up_request": ""}
        return {
            "round": state["round"] + 1,
            "follow_up_request": verdict.follow_up_request or "Gather the missing details.",
        }

    def after_review(state: SupervisorState) -> str | list[Send]:
        """Finalize, or send the follow-up to the SAME specialists."""
        if not state["follow_up_request"]:
            return "finalize"
        trace("review", f"asking the same team again: {state['follow_up_request']}")
        # Workers don't remember round one, so include the original request too.
        request = f"{state['request']}\n\nFollow-up: {state['follow_up_request']}"
        return [Send("worker", {"name": n, "request": request}) for n in state["plan"]]
```

3. Replace the `worker -> finalize` edge:

```python
    graph.add_node("review", review)
    graph.add_edge("worker", "review")       # was: worker -> finalize
    graph.add_conditional_edges("review", after_review, ["worker", "finalize"])
```

4. Set the starting values in `main()`:

```python
    initial = {"request": question, "plan": [], "findings": [],
               "round": 1, "follow_up_request": ""}
```

`findings` uses `operator.add`, so round two adds to round one's findings. The
"slowest one" timing line in `main()` assumed a single round; `graph.py` now adds up the
slowest specialist of each round.

**Run:**

```powershell
cd 04-parallel-supervisor
python graph.py "E010 is blocked from doing their job, please fix it"               # vague
python graph.py "I'm E010 and Webex says I'm not licensed - can you help?"          # clear
```

**Done when** the vague request shows two rounds and the clear one shows one. The model makes
this decision, so you may need to adjust the wording of the request or `REVIEW_PROMPT`.

---

## Task 3: Make approvals survive a restart

**Goal:** pause for approval, exit the program, and finish later from a new process.

```powershell
pip install langgraph-checkpoint-sqlite
```

**Code**, all in `03-human-in-the-loop/graph.py`.

1. Replace the `InMemorySaver` import and add the constants. You can also drop `import random`:

```python
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

DB_PATH = str(Path(__file__).with_name("checkpoints.db"))
THREAD_ID = "webex-access-E010"    # fixed, so `resume` can find the paused run
```

2. Pass the checkpointer into `build_graph`:

```python
def build_graph(tools: list, checkpointer):
    # ... nodes and edges unchanged ...
    return graph.compile(checkpointer=checkpointer)
```

3. Replace `run()` and `main()` with the two modes:

```python
async def start(app, config: dict, question: str) -> None:
    """Run until the approval interrupt, then exit."""
    if (await app.aget_state(config)).next:
        print("An approval is already pending. Run: python graph.py resume")
        return
    await app.checkpointer.adelete_thread(THREAD_ID)   # clear a previous finished run
    result = await app.ainvoke(
        {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]}, config=config
    )
    if result.get("__interrupt__"):
        await show_checkpoint(app, config)
        print("\nPaused for approval. Continue with: python graph.py resume")
    else:
        print(f"\nAssistant:\n{result['messages'][-1].content}")


async def resume(app, config: dict) -> None:
    """Reopen the saved checkpoint and continue with the human's decision."""
    pending = (await app.aget_state(config)).interrupts
    if not pending:
        print("Nothing to resume. Run: python graph.py start")
        return
    while pending:
        result = await app.ainvoke(Command(resume=ask_human(pending[0].value)), config=config)
        pending = result.get("__interrupt__")
    print(f"\nAssistant:\n{result['messages'][-1].content}")


async def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in {"start", "resume"}:
        sys.exit('Usage: python graph.py start ["question"] | resume')

    config = {"configurable": {"thread_id": THREAD_ID}}
    tools = await load_tools()
    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as saver:
        app = build_graph(tools, saver)
        if mode == "resume":
            await resume(app, config)
        else:
            question = (
                " ".join(sys.argv[2:]).strip()
                or "I'm E010 and Webex says I'm not licensed - can you help?"
            )
            await start(app, config, question)
```

Also fix the last `print` in `show_checkpoint()`, which still says "in RAM", and add
`checkpoints.db*` to `.gitignore`.

**Run:**

```powershell
cd 03-human-in-the-loop
python graph.py start      # prints the checkpoint and exits
python graph.py resume     # new process: asks for approval, then completes
```

**Done when** `resume` finishes the request that `start` left paused. If `start` answers
without pausing, the model never called `create_access_request`; ask for the request
explicitly.

---

## Task 4: A router for the whole assistant

**Goal:** classify any NovaOps request and send it to exactly one handler. No `Send`, no
reducers, no parallel work.

```
                    +-> policy_qa ------+
                    +-> it_ticket ------+
START -> classify --+-> access_request -+-> END
                    +-> lookup ---------+
                    +-> general --------+
```

**Code:** create `05-router/`, copy `common.py` into it from any exercise folder (they are
identical), and add `05-router/graph.py`:

```python
"""Top-level router: classify a NovaOps request and send it to one handler."""

import asyncio
import sys
from typing import Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from common import SYSTEM_PROMPT, get_model, load_tools

CLASSIFY_PROMPT = (
    "Classify the employee's request into exactly one category:\n"
    "- policy_qa: questions about company policies or rules\n"
    "- it_ticket: technical problems and how-to questions (password, VPN, MFA, laptop)\n"
    "- access_request: asking for access to, or a license for, software\n"
    "- lookup: facts about an employee or a software subscription\n"
    "- general: anything else"
)

# Each agent handler gets only the tools its category needs.
HANDLERS = {
    "policy_qa": {
        "tools": ["list_policies", "get_policy"],
        "prompt": "Answer from the relevant company policy and name the policy you used.",
    },
    "it_ticket": {
        "tools": ["search_knowledge_base"],
        "prompt": "Troubleshoot the problem using the IT knowledge base.",
    },
    "access_request": {
        "tools": ["get_employee", "check_software_subscription", "create_access_request"],
        "prompt": "Handle a software access request. If the employee id is missing, ask for "
                  "it. Never invent one. Confirm the employee before filing a request.",
    },
    "lookup": {
        "tools": ["get_employee", "check_software_subscription"],
        "prompt": "Look up the requested record and report the facts briefly.",
    },
}


class Route(BaseModel):
    category: Literal["policy_qa", "it_ticket", "access_request", "lookup", "general"] = Field(
        description="The one category that best fits the request."
    )


class RouterState(TypedDict):
    request: str
    category: str
    answer: str


def build_graph(tools: list):
    tools_by_name = {t.name: t for t in tools}
    model = get_model()

    async def classify(state: RouterState) -> dict:
        route = await model.with_structured_output(Route).ainvoke(
            [SystemMessage(CLASSIFY_PROMPT), HumanMessage(state["request"])]
        )
        print(f"  [classify] -> {route.category}")
        return {"category": route.category}

    def make_handler(name: str, spec: dict):
        agent = create_agent(
            model,
            [tools_by_name[t] for t in spec["tools"]],
            system_prompt=f"{SYSTEM_PROMPT}\n\n{spec['prompt']}",
        )

        async def handler(state: RouterState) -> dict:
            print(f"  [{name}] handling the request")
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": state["request"]}]}
            )
            return {"answer": result["messages"][-1].content}

        return handler

    def general(state: RouterState) -> dict:
        """Plain deterministic node: no agent needed."""
        print("  [general] handling the request")
        return {"answer": "I can help with company policies, IT problems, software access "
                          "requests, and employee or subscription lookups."}

    graph = StateGraph(RouterState)
    graph.add_node("classify", classify)
    graph.add_node("general", general)
    for name, spec in HANDLERS.items():
        graph.add_node(name, make_handler(name, spec))

    graph.add_edge(START, "classify")
    names = [*HANDLERS, "general"]
    graph.add_conditional_edges("classify", lambda state: state["category"], names)
    for name in names:
        graph.add_edge(name, END)
    return graph.compile()


async def main() -> None:
    app = build_graph(await load_tools())
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "What's the expense policy?",
        "I need Webex access",
        "Who is E010?",
    ]
    for question in questions:
        print(f"\nYou: {question}")
        result = await app.ainvoke({"request": question})
        print(f"Assistant:\n{result['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
```

**Run:**

```powershell
cd 05-router
python graph.py                                # the three README examples
python graph.py "My VPN keeps disconnecting"   # it_ticket
```

**Done when** the three example requests reach `policy_qa`, `access_request` and `lookup`.

Two limits to know about:

- The MCP server has no "create ticket" tool, so `it_ticket` only troubleshoots.
- `access_request` can write to the database without human approval. For the final project,
  use Task 3's approval graph as this handler.

### Code explanation

Example: "Who is E010?" goes through the graph like this.

```
{"request": "Who is E010?"}
  -> classify   adds category = "lookup"
  -> routing    reads category, picks the node named "lookup"
  -> lookup     its agent calls get_employee, adds answer = "E010 is Rachel Stein..."
  -> END
```

**1. `CLASSIFY_PROMPT` and `HANDLERS`: the configuration.** The prompt describes each category
to the model. `HANDLERS` gives each category its own tools and instructions. Only
`access_request` has `create_access_request`, so a policy question can never file a request.

**2. `Route`: the model's answer format.** `Literal[...]` allows only the five listed values.
Without it the model could reply "This looks like a policy question", which code can't route on.

**3. `RouterState`: the shared data.** `request` is the input, `classify` fills in `category`,
and the handler fills in `answer`. Only one handler runs, so no field needs a reducer.

**4. `classify`: pick a label.** `with_structured_output(Route)` makes the model return a
`Route` object instead of text. The node returns only `category`, and LangGraph merges it into
the state. It doesn't answer the question.

**5. `make_handler`: build one node per category.** It creates an agent, then returns an inner
`handler` function that uses it. The agent is built once, when the graph is built, not on every
request. A separate function is needed because each handler must remember its own `name` and
`agent`; if `handler` were defined directly in the `for` loop, all of them would use the last
one.

**6. `general`: a plain function.** The reply is always the same, so calling a model would only
add cost and delay.

**7. Wiring the graph.**

```python
names = [*HANDLERS, "general"]      # the four handler names plus "general"
graph.add_conditional_edges("classify", lambda state: state["category"], names)
```

After `classify`, LangGraph calls the lambda, gets a name such as `"lookup"`, and runs that node.
This works because the categories and the node names are the same strings. `names` lists the
allowed destinations. Every handler then has an edge to `END`.

**8. `main`.** It loads the MCP tools, builds the graph once, and runs either the question from
the command line or the three README examples. Each `ainvoke` is independent: there is no
checkpointer, so the router doesn't remember earlier questions.

**Adding a category** takes three changes: a line in `CLASSIFY_PROMPT`, a value in `Route`, and
an entry in `HANDLERS`. The graph wiring picks it up automatically.

---

## Optional stretch goals

- **Fresh team in round two (Task 2):** add a `workers` list to `Review` and return it as
  `plan` from the `review` node.
- **New specialist (Exercise 4):** add an entry to `WORKER_SPECS`, the `Plan` literal and
  `PLANNER_PROMPT`. It may need a new MCP tool.
- **Fan-out router (Task 4):** make `category` a list, return several `Send`s, and merge the
  answers with a reducer.
- **Stateful sub-agent (Exercise 4):** replace one worker's `create_agent` with your own
  compiled `StateGraph`.
