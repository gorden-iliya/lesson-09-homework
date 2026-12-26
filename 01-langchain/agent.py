"""
Exercise 1 — Lesson 8's agent, rebuilt in LangChain.

In Lesson 8 you hand-wrote the whole tool-use loop: call Converse, check for a
toolUse block, run the tool over MCP, append the result, repeat. `create_agent`
is that entire loop in one call. You give it a model and a list of tools; it
builds a ReAct agent (reason → act → observe → repeat) and runs it for you.

That's the trade-off this exercise is here to show: you write almost nothing, and
in exchange the loop — the control flow you could step through in Lesson 8 — is now
inside the framework. Read it, run it, and note what you can no longer see.

Run (with the MCP server running in another terminal):
  python agent.py "How do I recover my password?"
  python agent.py "I'm E010 and Webex says I'm not licensed — can you help?"
"""

import asyncio
import sys

from langchain.agents import create_agent

from common import SYSTEM_PROMPT, get_model, load_tools


async def main() -> None:
    tools = await load_tools()
    # The whole Lesson 8 agent loop, replaced by one call. `create_agent` returns a
    # compiled LangGraph graph under the hood — which is the bridge to Exercise 2,
    # where we build that graph ourselves instead of letting the framework hide it.
    agent = create_agent(get_model(), tools, system_prompt=SYSTEM_PROMPT)

    question = (
        " ".join(sys.argv[1:]).strip()
        or "I'm E010 and Webex says I'm not licensed — can you help?"
    )
    print(f"You: {question}\n")

    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})

    # chain.py narrated itself step by step because you wrote the steps. Here the loop
    # ran INSIDE create_agent, so we read the tool calls back off the finished message
    # list. That is this script being simple, not a hard limit: what create_agent returns
    # is a compiled LangGraph graph whose nodes are `model` and `tools` (Exercise 2's
    # graph, prebuilt), so `agent.astream(..., stream_mode="updates")` would show every
    # step live. What you DON'T get is control over the loop's shape — to gate one
    # specific tool, or add a node, you build the graph yourself. That is Exercises 2-3.
    print("  (tool calls read back from the finished messages — the loop ran inside create_agent)")
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  → tool: {call['name']}({call['args']})")
    print(f"\nAssistant:\n{result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
