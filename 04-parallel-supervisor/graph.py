"""
Exercise 4 — a supervisor of parallel sub-agents. The strongest, most flexible shape.

Exercises 1–3 used ONE agent with ONE toolbox. Here a SUPERVISOR runs a team of
specialist sub-agents, each with its own reasoning loop and its own subset of tools,
and it decides — per request — which specialists to consult.

    plan (which specialists does THIS request need?)   ← dynamic, model-chosen
      │  Send to each chosen specialist
      ▼
    Knowledge · Records · Eligibility                  ← run in parallel, each a
      │  (each is its own create_agent — Exercise 1)     full ReAct loop with its
      │  reducer collects their findings                 own focused tools
      ▼
    finalize (synthesize, and file the request if warranted) → answer

This composes the whole lesson: each worker is a `create_agent` (Ex1); the supervisor
is an explicit graph with `Send` + a reducer (Ex2/Ex3). Same task, same result as
Lab 2 — but now the work is decomposed across a team.

**When is this worth it?** For THIS task, honestly, it isn't — one Ex2 agent already
answers correctly, and Records + Eligibility will BOTH call get_employee (redundant
work you pay for). Multi-agent earns its cost only when subtasks are genuinely
independent AND each benefits from a focused prompt and a smaller toolset. Reach for
it then; not by default.

Run (with the MCP server running in another terminal):
  python graph.py "I'm E010 and Webex says I'm not licensed — can you help?"
"""

import asyncio
import operator
import sys
import time
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from common import get_model, load_tools

# Each specialist gets a focused prompt and only the tools it needs. Some overlap is
# fine: Records and Eligibility both use get_employee, and we accept that cost.
# Keep every specialist lean: a focused prompt, a small toolset, and an instruction to
# make a few tool calls and then report briefly. Without that limit, a specialist will
# read every policy document and take a minute. Lean specialists are what make a team
# of agents practical rather than just slow.
WORKER_SPECS = {
    "knowledge": {
        "tools": ["search_knowledge_base"],
        "prompt": "You are the Knowledge specialist (RAG). Search the IT knowledge base ONCE "
                  "for what's relevant to the request and report the key facts in 2-3 "
                  "sentences. Do not make the final decision.",
    },
    "records": {
        "tools": ["get_employee", "check_software_subscription"],
        "prompt": "You are the Records specialist. Look up the employee and the software's "
                  "seat/subscription status, then report those facts in 2-3 sentences. Do not "
                  "make the final decision.",
    },
    "eligibility": {
        "tools": ["get_employee", "list_policies", "get_policy"],
        "prompt": "You are the Eligibility specialist. Look up the employee's role, then read "
                  "the SINGLE most relevant access/SaaS policy, and judge whether they may use "
                  "the software and who approves. Use at most three tool calls; answer in 2-3 "
                  "sentences.",
    },
}

PLANNER_PROMPT = (
    "You are the supervisor of a specialist team. Choose which specialists to consult "
    "for the employee's request — only the relevant ones:\n"
    "- knowledge: what the KB and policy documents say\n"
    "- records: factual system state (employee record, seat/subscription status)\n"
    "- eligibility: whether the employee is allowed the software, and the approval path"
)

FINALIZE_PROMPT = (
    "You are the NovaOps supervisor. Your team gathered the evidence below. Decide the "
    "outcome and answer the employee clearly. If they are eligible and the subscription "
    "is over its seat limit, file an access request with create_access_request before "
    "answering."
)

MAX_ROUNDS = 2

REVIEW_PROMPT = (
    "You review evidence gathered by a specialist team. Decide 'enough' if it is "
    "sufficient to answer the request, otherwise 'need_more'. For 'need_more', write a "
    "short follow-up instruction telling the specialists which facts to look up next. They "
    "can only search the knowledge base, employee_records, subscriptions and policies; they "
    "cannot contact the employee, so never ask the employee details."
)

class Review(BaseModel):
    decision: Literal["enough", "need_more"]
    follow_up_request: str = Field(
        default="",
        description="Sharper request for the team; empty when 'enough'."
    )

class SupervisorState(TypedDict):
    request: str
    plan: list[str]
    findings: Annotated[list, operator.add] # reducer: parallel workers append here
    round: int                              # new: starts at 1
    follow_up_request: str                  # new: non-empty means "run another round"
    answer: str

class Plan(BaseModel):
    workers: list[Literal["knowledge", "records", "eligibility"]] = Field(
        description="The specialists to consult for this request."
    )

def trace(node: str, message: str) -> None:
    """Same labelled tracing as Exercise 2, so the two shapes can be read side by side.

    Here the label matters more: the workers run in PARALLEL, so their lines interleave —
    the tag is how you tell whose line you are reading.
    """
    print(f"  [{node:11}] {message}")


def build_graph(tools: list):
    tools_by_name = {t.name: t for t in tools}
    model = get_model()

    # Build each specialist as its own create_agent (Exercise 1's abstraction, reused).
    workers = {
        name: create_agent(
            model,
            [tools_by_name[t] for t in spec["tools"]],
            system_prompt=spec["prompt"],
        )
        for name, spec in WORKER_SPECS.items()
    }

    async def plan(state: SupervisorState) -> dict:
        """Supervisor decides which specialists THIS request needs (the dynamic part)."""
        chooser = model.with_structured_output(Plan)
        picked = await chooser.ainvoke(
            [SystemMessage(PLANNER_PROMPT), HumanMessage(state["request"])]
        )
        chosen = picked.workers or list(WORKER_SPECS)  # fall back to the whole team
        trace("plan", f"picked the team: {', '.join(chosen)}  "
                      f"(out of {', '.join(WORKER_SPECS)})")
        # `plan` has no reducer, so this REPLACES the field — unlike findings below.
        trace("plan", f"state: plan = {chosen}")
        return {"plan": chosen}

    def dispatch(state: SupervisorState) -> list[Send]:
        """Fan out: one Send per chosen specialist → they run in one parallel superstep."""
        sends = [Send("worker", {"name": n, "request": state["request"]}) for n in state["plan"]]
        # A Send carries its OWN payload; the worker does NOT receive the supervisor state.
        trace("dispatch", f"sending the request to {len(sends)} specialists, all at once")
        return sends

    async def worker(payload: dict) -> dict:
        """Run one specialist sub-agent to completion (its own ReAct loop)."""
        name, started = payload["name"], time.perf_counter()
        trace(name, f"working ... (tools: {', '.join(WORKER_SPECS[name]['tools'])})")
        result = await workers[name].ainvoke(
            {"messages": [{"role": "user", "content": payload["request"]}]}
        )
        # Each specialist ran a FULL Exercise-2 loop of its own; these are its messages,
        # and they stay inside it — only the summary below reaches the supervisor.
        calls = sum(len(getattr(m, "tool_calls", None) or []) for m in result["messages"])
        trace(name, f"done in {time.perf_counter() - started:.1f}s "
                    f"({calls} tool calls of its own)  ->  adds 1 finding")
        # Carry the cost along with the finding, so main() can show that the fan-out cost
        # the SLOWEST specialist rather than the sum of them.
        return {"findings": [{"agent": name, "seconds": time.perf_counter() - started,
                              "summary": result["messages"][-1].content}]}

    async def finalize(state: SupervisorState) -> dict:
        """Fan-in: synthesize the findings and take the action, via an agent that can write."""
        # The ONLY place the parallel branches meet. findings arrives already merged —
        # nothing here concatenates it, operator.add did that as each branch finished.
        trace("finalize", f"state: findings = {[f['agent'] for f in state['findings']]}"
                          f"   <- the branches, merged for me")
        evidence = "\n\n".join(f"[{f['agent']}]\n{f['summary']}" for f in state["findings"])
        actor = create_agent(model, [tools_by_name["create_access_request"]], system_prompt=FINALIZE_PROMPT)
        result = await actor.ainvoke(
            {"messages": [{"role": "user",
                           "content": f"Request: {state['request']}\n\nEvidence:\n{evidence}"}]}
        )
        trace("finalize", "state: answer written")
        return {"answer": result["messages"][-1].content}

    async def review(state: SupervisorState) -> dict:
        """ Decide whether the evidence is enough, or write a sharper request. """
        if state["round"] >= MAX_ROUNDS:
            trace("review", "round limit reached -> finalize")
            return {"follow_up_request": ""}
        evidence = "\n\n".join(f"[{f['agent']}]\n{f['summary']}" for f in state['findings'])
        verdict = await model.with_structured_output(Review).ainvoke([
            SystemMessage(REVIEW_PROMPT),
            HumanMessage(f"Request: {state['request']}\n\nEvidence:\n{evidence}"),
        ])
        trace("review", f"round {state['request']}: {verdict.decision}")
        if verdict.decision == "enough":
            return {"follow_up_request": ""}
        return {
            "round": state["round"] + 1,
            "follow_up_request": verdict.follow_up_request or "Gather the missing details.",
        }

    def after_review(state: SupervisorState) -> str | list[Send]:
        """ Finalize, or send the follow-up to the SAME specialists. """
        if not state["follow_up_request"]:
            return "finalize"
        trace("review", f"asking the same team again: {state["follow_up_request"]}")
        # Workers don't remember round onem so include the original request too.
        request = f"{state['request']}\n\nFollow-up: {state['follow_up_request']}"
        # state["plan"] still holds the original team, which is how the same specialists run again.
        return [Send("worker", {"name": n, "request": request}) for n in state["plan"]]
    
    graph = StateGraph(SupervisorState)
    graph.add_node("plan", plan)
    graph.add_node("worker", worker)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", dispatch, ["worker"])
    # graph.add_edge("worker", "finalize")  # fan-in barrier: waits for every worker
    graph.add_node("review", review)
    graph.add_edge("worker", "review") # fan-in barrier: waits for every worker
    graph.add_conditional_edges("review", after_review, ["worker", "finalize"])
    graph.add_edge("finalize", END)
    return graph.compile()


async def main() -> None:
    tools = await load_tools()
    app = build_graph(tools)
    question = (
        " ".join(sys.argv[1:]).strip()
        or "I'm E010 and Webex says I'm not licensed — can you help?"
    )
    print(f"You: {question}\n")

    # findings starts empty: it is the accumulator operator.add appends into.
    initial = {"request": question, "plan": [], "findings": [],
               "round": 1, "follow_up_request": ""}
    trace("start", f"state: plan = {initial['plan']}   findings = {initial['findings']}")

    started = time.perf_counter()
    result = await app.ainvoke(initial)
    elapsed = time.perf_counter() - started
    # The point of the fan-out, stated as a number: running the specialists in one
    # parallel superstep costs the SLOWEST of them, not their sum.
    times = [f["seconds"] for f in result["findings"]]
    team = len(result["plan"]) # all the workers
    slowest = sum(max(times[i:i + team]) for i in range(0, len(times), team))
    trace("done", f"{result['round']} round(s): the specialists cost {slowest:.1f}s (the slowest "
          f"of each round), not {sum(times):.1f}s (all of them added up)")
    trace("done", f"{len(times)} findings merged, {elapsed:.1f}s total")
    trace("done", f"the specialists cost {max(times):.1f}s (the slowest one), "
                  f"not {sum(times):.1f}s (all of them added up)")
    print(f"\nAssistant:\n{result['answer']}")


if __name__ == "__main__":
    asyncio.run(main())
