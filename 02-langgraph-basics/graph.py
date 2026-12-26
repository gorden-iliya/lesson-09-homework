"""
Exercise 2 — the same agent, as an explicit LangGraph graph.

Exercise 1's `create_agent` built a graph for you and hid it. Here you build it
yourself, and the loop you could no longer see becomes the thing on screen:

    START → model → (tool calls?) → run_tools → model → ... → END
                        │ no
                        └────────────→ END

Three pieces make a LangGraph agent, and they're all visible below:
  1. State     — what flows between nodes (here: the message list, with a reducer)
  2. Nodes     — functions that read state and return updates (model, tools)
  3. Edges     — the wiring, including one CONDITIONAL edge that routes on what the
                 model just decided (call a tool, or finish)

The edge from run_tools back to model is what makes this a CYCLE, not a straight line —
that cycle is exactly the ReAct loop you hand-wrote in Lesson 8.

END is a SENTINEL, not a node. Nothing runs there and LangGraph writes nothing: the
final answer is just the last message the MODEL node appended, on the pass where it
asked for no tools. Reaching END only stops the loop.

Every node prints what it is doing, tagged with WHERE it came from, so you can watch
the loop go round instead of inferring it from the final answer:

    [model    ]  the reasoning node — decides, but never executes
    [router   ]  the conditional edge — picks the next node
    [run_tools]  the ToolNode — the only thing that actually calls the MCP server

Each node also reports the state it received and the update it returns. That is the
LangGraph model in one line: a node never mutates state, it RETURNS a partial update,
and the reducer merges it. Because `add_messages` appends, one trip round the loop adds
two messages — the model's request, then the tool's result — which is why the count
climbs 2 → 4 → 6. (A turn where the model asks for two tools at once adds three.)

Run (with the MCP server running in another terminal):
  python graph.py "How do I recover my password?"
  python graph.py "I'm E010 and Webex says I'm not licensed — can you help?"
"""

import asyncio
import sys
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from common import SYSTEM_PROMPT, get_model, load_tools


# 1. STATE. `messages` accumulates across the loop. `add_messages` is a *reducer*:
#    when a node returns {"messages": [...]}, LangGraph APPENDS rather than
#    overwrites — so each turn adds to the transcript instead of replacing it.
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


def trace(node: str, message: str) -> None:
    """One labelled line of the graph's execution. The label is the point: it tells you
    which node produced the line, so the order you read IS the path through the graph."""
    print(f"  [{node:9}] {message}")


def trace_block(text) -> None:
    """A tool result, printed in FULL and indented.

    Deliberately not truncated: this exact text is appended to the state and is what the
    model reads on its next turn. Shortening it would hide the thing the loop runs on.
    """
    for line in str(text).splitlines() or [""]:
        print(f"              {line}")


def build_graph(tools: list):
    model = get_model().bind_tools(tools)  # bind_tools = advertise the schemas to the LLM
    tool_node = ToolNode(tools)            # runs every tool_call in the latest message

    # 2. NODES. Each takes the state and returns a partial update to it.
    def call_model(state: AgentState) -> dict:
        """The reasoning node: ask the model what to do next given the transcript.

        Note what this node does NOT do: it never runs a tool. It only produces a
        REQUEST to run one — which is why a human gate can sit between it and the
        run_tools node (Exercise 3), with nothing yet having happened.
        """
        # The whole state goes back every time — the loop keeps nothing of its own, so
        # this growing message list is the agent's entire memory.
        before = len(state["messages"])
        reply = model.invoke(state["messages"])
        for call in reply.tool_calls:
            # The args are the real decision; the short id is how you match this request
            # to the result that comes back below.
            trace("model", f"wants a tool: {call['name']}({call['args']})  #{call['id'][-4:]}")
        if not reply.tool_calls:
            # Nothing downstream writes the answer: the model produced it HERE, as the
            # content of this very message. END only stops the loop.
            trace("model", "no tools this time — this message is the answer")
        # A node returns an UPDATE, it never mutates state; add_messages then appends it.
        trace("model", f"messages {before} -> {before + 1}")
        return {"messages": [reply]}

    async def call_tools(state: AgentState) -> dict:
        """A thin wrapper around the prebuilt ToolNode, so you can watch it work.

        A node is a unit of work: it takes the state and returns an update. ToolNode is
        a node too, so wrapping it costs nothing and keeps the execution visible. The
        tools are the functions it runs, and this is the ONLY node that touches the
        MCP server.

        It has to be `async def` + `ainvoke`: the MCP tools are async-only, so the sync
        path raises "StructuredTool does not support sync invocation". Handing ToolNode
        straight to add_node hides that, because LangGraph then picks the async path for
        you — wrapping it makes the choice yours to get right.
        """
        before = len(state["messages"])
        result = await tool_node.ainvoke(state)
        for message in result["messages"]:
            trace("run_tools", f"ran {message.name}  #{message.tool_call_id[-4:]}, it returned:")
            trace_block(message.content)
        added = len(result["messages"])          # one per tool_call the model made
        trace("run_tools", f"messages {before} -> {before + added}")
        return result

    # 3. THE ROUTING DECISION. This is the conditional edge's function: look at the
    #    model's latest message and decide where to go. If it asked for tools, run
    #    them; otherwise the model has already written its answer, so stop.
    #    END is a SENTINEL, not a node — returning it ends the run and nothing else
    #    executes. There is no "generate the answer" step after this.
    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        destination = "run_tools" if last.tool_calls else END
        trace("router", "it asked for a tool, so -> run_tools" if last.tool_calls
                        else "nothing pending, so -> END")
        return destination

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("run_tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", should_continue, {"run_tools": "run_tools", END: END})
    graph.add_edge("run_tools", "model")  # the cycle: feed tool results back and re-ask
    return graph.compile()


async def main() -> None:
    tools = await load_tools()
    app = build_graph(tools)

    question = (
        " ".join(sys.argv[1:]).strip()
        or "I'm E010 and Webex says I'm not licensed — can you help?"
    )
    print(f"You: {question}\n")

    # The graph does not start empty: we seed the state with the system prompt and the
    # question, which is why the model node reports 2 messages on its first pass.
    initial = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    trace("start", f"messages = {len(initial)}  (the system prompt + the question)")

    # The nodes narrate themselves as the graph runs (see trace()), so what prints
    # between these two markers IS the path taken — read it top to bottom.
    result = await app.ainvoke({"messages": initial})
    # END is just a stop sign. The answer is simply the last message the model node
    # appended — we read it off the final state; nothing was written on the way out.
    trace("done", f"messages = {len(result['messages'])}  (the last one is the answer)")

    print(f"\nAssistant (= messages[-1], written by the model node):\n"
          f"{result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
