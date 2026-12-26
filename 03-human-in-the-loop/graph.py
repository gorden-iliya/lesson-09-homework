"""
Exercise 3 — pause for a human, then resume. The first thing a plain loop can't do.

This is Exercise 2's graph with ONE node added: a human-approval gate in front of
the consequential tool. The agent reads freely (checking the subscription needs no
permission), but filing an access request CHANGES something — so before that write
runs, the graph stops and asks a person.

    START → model → (tool calls?) → review → run_tools → model → ... → END
                        │ no            │ approve ↑   │
                        └→ END          └ reject → model (tells the user it was denied)

`review` calls interrupt(), which *suspends the whole graph* and hands its payload
back to the caller. The run is frozen; a human decides; Command(resume=...) picks it
up exactly where it stopped. That only works because the graph has a CHECKPOINTER
(InMemorySaver) persisting state across the pause — this is the runtime capability
no amount of clever LCEL gives you. It's the same "propose, don't act" you saw in
chain.py's planning step, now with a real human between the plan and the action.

Run (with the MCP server running in another terminal):
  python graph.py "I'm E010 and Webex says I'm not licensed — can you help?"
"""

import asyncio
import random
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from common import SYSTEM_PROMPT, get_model, load_tools

# The one tool that changes state, so the one that needs a human's sign-off.
GATED_TOOL = "create_access_request"


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(tools: list):
    model = get_model().bind_tools(tools)

    def call_model(state: AgentState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    def should_continue(state: AgentState) -> str:
        return "review" if state["messages"][-1].tool_calls else END

    def human_review(state: AgentState) -> Command[Literal["run_tools", "model"]]:
        """Gate the write tool behind a human decision; let read tools pass through."""
        last = state["messages"][-1]
        gated = [c for c in last.tool_calls if c["name"] == GATED_TOOL]
        if not gated:
            return Command(goto="run_tools")  # only read tools requested — no approval needed

        # interrupt() suspends the graph HERE and surfaces this payload to the caller.
        # Execution resumes on this exact line when the caller sends Command(resume=...).
        decision = interrupt({"question": "Approve this access request?", "requests": [c["args"] for c in gated]})

        if decision.get("approved"):
            return Command(goto="run_tools")  # approved — let ToolNode run the write

        # Rejected: every tool_call still needs a result, so answer each with the denial,
        # then hand back to the model to explain the outcome to the user. (We assume the
        # model requested the write on its own turn, which Nova does in practice.)
        reason = decision.get("reason") or "no reason given"
        denials = [
            ToolMessage(content=f"DENIED by approver: {reason}", tool_call_id=c["id"])
            for c in last.tool_calls
        ]
        return Command(goto="model", update={"messages": denials})

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("review", human_review)
    graph.add_node("run_tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", should_continue, {"review": "review", END: END})
    graph.add_edge("run_tools", "model")
    # A checkpointer is REQUIRED for interrupt/resume — it's what makes the pause durable.
    return graph.compile(checkpointer=InMemorySaver())


def ask_human(payload: dict) -> dict:
    """Terminal prompt for one approval interrupt."""
    print("\n⏸  APPROVAL NEEDED —", payload["question"])
    for req in payload["requests"]:
        print(f"     {req}")
    answer = input("     approve? (y/n): ").strip().lower()
    if answer in {"y", "yes"}:
        return {"approved": True}
    return {"approved": False, "reason": input("     reason: ").strip()}


async def show_checkpoint(app, config: dict) -> None:
    """Print what the checkpointer just persisted — the thing that makes the pause work.

    interrupt() is only half the trick: the graph can stop because its state was WRITTEN
    somewhere first. This is exactly what a resume reads back — the transcript so far, and
    which node to pick up at — all filed under the thread_id.
    """
    snapshot = await app.aget_state(config)
    print("\n[checkpoint] saved — this is what a resume reads back:")
    print(f"      thread_id : {config['configurable']['thread_id']}   <- the key it is filed under")
    print(f"      state     : {len(snapshot.values.get('messages', []))} messages")
    print(f"      next node : {snapshot.next}   <- parked here, mid-run")
    print(f"      written   : {snapshot.created_at}")
    # InMemorySaver keeps this in RAM, so it dies with the process. Swap in a persistent
    # checkpointer and the same snapshot is still there next week (homework task 3).
    print(f"      storage   : {type(app.checkpointer).__name__} (in RAM — gone when this process exits)")


async def run(app, question: str, thread_id: str) -> dict:
    """Drive the graph, pausing for a human whenever it interrupts."""
    config = {"configurable": {"thread_id": thread_id}}
    payload = {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]}
    while True:
        result = await app.ainvoke(payload, config=config)
        interrupts = result.get("__interrupt__")
        if not interrupts:
            return result
        await show_checkpoint(app, config)
        payload = Command(resume=ask_human(interrupts[0].value))


async def main() -> None:
    tools = await load_tools()
    app = build_graph(tools)
    question = (
        " ".join(sys.argv[1:]).strip()
        or "I'm E010 and Webex says I'm not licensed — can you help?"
    )
    print(f"You: {question}")

    # The thread_id names this conversation, and it is the ONLY way back to a paused run:
    # the checkpointer files everything under it, so a resume must already know it. A
    # random uuid works here because InMemorySaver dies with the process — but give it a
    # shape you could actually look up later (a case number, a ticket id), because the
    # moment the checkpoint outlives the process (homework task 3) an id nobody recorded
    # is a workflow nobody can finish.
    result = await run(app, question, thread_id=f"agent_case_{random.randint(0, 99)}")
    print(f"\nAssistant:\n{result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
