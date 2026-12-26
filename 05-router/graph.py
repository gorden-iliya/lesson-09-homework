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
        "prompt": "Answer from the relevant company policy and name the policy you used",
    },
    "it_ticket": {
        "tools": ["search_knowledge_base"],
        "prompt": "Troubleshoot the problem using the IT knowledge base."
    },
    "access_request": {
        "tools": ["get_employee", "check_software_subscription", "create_access_request"],
        "prompt": "Handle a software access request. If the employee id is missing, ask for "
                  "it. Never invent one. Confirm the employee before filing a request. "
                  "Never suggest sharing accounts or credentials."
    },
    "lookup":{
        "tools": ["get_employee", "check_software_subscription"],
        "prompt": "Look up the requested record and report the facts briefly."
    },
}

class Route(BaseModel):
    category: Literal["policy_qa", "it_ticket", "access_request", "lookup", "general"] = Field(
        description = "The one category that best fits the request."
    )
class RouterState(TypedDict):
    request:str
    category: str
    answer: str

def build_graph(tools: list):
    tools_by_name = {t.name: t for t in tools}
    model = get_model()

    async def classify(state: RouterState) -> dict:
        route = await model.with_structured_output(Route).ainvoke(
            [SystemMessage(CLASSIFY_PROMPT), HumanMessage(state["request"])]
        )
        print(f"    [classify] -> {route.category}")
        return {"category": route.category}
    
    def make_handler(name: str, spec: dict):
        agent = create_agent(
            model,
            [tools_by_name[t] for t in spec["tools"] ],
            system_prompt=f"{SYSTEM_PROMPT}\n\n{spec['prompt']}"
        )
        async def handler(state: RouterState) -> dict:
            print(f"    [{name}] handling the request")
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": state["request"]}]}
            )
            return {"answer": result["messages"][-1].content}

        return handler

    def general(state: RouterState) -> dict:
        """Plain deterministic node: no agent needed."""
        print("    [general] handling the request")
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
        "Who is E010?"
    ]

    for question in questions:
        print(f"\nYou: {question}")
        result = await app.ainvoke({"request": question})
        print(f"Assistant:\n{result['answer']}")

if __name__ == "__main__":
    asyncio.run(main())