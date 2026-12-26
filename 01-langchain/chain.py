"""
Exercise 1 — the Webex workflow as a LangChain chain (YOU wire every step).

This is the whole task done as a fixed pipeline. Read it top to bottom and you can
see every step and its order, because a developer — you — chose them:

    extract → look up employee + subscription → BRANCH on seats → (file?) → answer
      LLM             two tool calls              RunnableBranch    tool      LLM

That's the defining trait of a chain: the path is hard-wired. Same inputs, same
steps, every time. Contrast Exercise 2, where the model decides the steps itself and
you write far less code — the point of this exercise is to feel how much wiring the
chain costs you, and to read the LCEL (`|`) syntax you'll meet everywhere.

Note the two LLM calls chained around tool calls (extract, then answer) and the
`RunnableBranch` — chains CAN branch, but it's clunky next to a graph's edges.

Produces the SAME result as Exercise 2 (files the request when Webex is over limit).

Run (with the MCP server running in another terminal):
  python chain.py "I'm E010 and Webex says I'm not licensed — can you help?"
"""

import asyncio
import json
import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field

from common import get_model, load_tools


class RequestInfo(BaseModel):
    """What we pull out of the free-text message so the tools have clean inputs."""
    employee_id: str = Field(description="The employee id, e.g. 'E010'.")
    software: str = Field(description="The software or system, e.g. 'Webex'.")


def parse_result(raw):
    """MCP tool results arrive as a LIST of text content blocks — one block per item
    a tool returned — and each block's text is JSON. The frameworks (Ex2–4) hand this
    straight back to the model, but our chain reads the values itself, so we parse it
    to Python here. (This content-block shape is the same gotcha Lesson 8 flagged.)"""
    if isinstance(raw, list):
        return [json.loads(b["text"]) for b in raw if isinstance(b, dict) and b.get("type") == "text"]
    return raw


def trace(step: str, message: str) -> None:
    """Same labelled tracing as Exercises 2 and 4, so the three can be read side by side.

    The difference is what the labels ARE: here they are the steps *you* wired, in the
    order you wired them. Run this twice and the labels never change — that is what
    "the path is hard-wired" looks like at runtime.
    """
    print(f"  [{step:8}] {message}")


async def build_chain():
    tools = {t.name: t for t in await load_tools()}
    model = get_model()

    # STEP 1 (LLM). with_structured_output forces the model to return a RequestInfo
    # object — the first prompt in the chain, turning messy text into clean fields.
    structured = model.with_structured_output(RequestInfo)

    async def extract_info(question: str) -> RequestInfo:
        info = await structured.ainvoke(question)
        trace("extract", f"LLM #1 pulled out employee_id={info.employee_id!r} "
                         f"software={info.software!r}")
        return info

    # STEP 2 (tools). Two independent lookups, wired in by hand. Returns a context
    # dict that the rest of the chain reads from.
    async def look_up(info: RequestInfo) -> dict:
        employee = parse_result(await tools["get_employee"].ainvoke({"query": info.employee_id}))
        trace("look_up", f"get_employee({info.employee_id!r}) -> "
                         f"{employee[0]['full_name'] if employee else 'no match'}")
        subscription = parse_result(await tools["check_software_subscription"].ainvoke({"software": info.software}))
        sub = subscription[0] if subscription else {}
        trace("look_up", f"check_software_subscription({info.software!r}) -> "
                         f"{sub.get('active_seats')}/{sub.get('seat_limit')} seats, "
                         f"over_limit={sub.get('over_limit')}")
        # Both lookups always run, in this order, because a developer wrote them here —
        # nothing decided that at runtime.
        return {"info": info, "employee": employee, "subscription": subscription}

    # STEP 4 (LLM). The final prompt: given everything gathered, write the answer.
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are the NovaOps assistant. Tell the employee what you found "
                       "and what happens next, in a few sentences."),
            ("human", "Request: {info}\nEmployee: {employee}\nSubscription: {subscription}\n"
                      "Action taken: {action}"),
        ]
    )
    answer = answer_prompt | model | StrOutputParser()

    async def file_request(ctx: dict) -> dict:
        """The over-limit branch: file the access request, then fall through to answer."""
        filed = await tools["create_access_request"].ainvoke(
            {
                "employee_id": ctx["info"].employee_id,
                "software": ctx["info"].software,
                "business_justification": "Employee reports being unlicensed; subscription is over its seat limit.",
            }
        )
        trace("branch", "over_limit is True -> file the request "
                        "(the other path would have done nothing)")
        record = parse_result(filed)
        trace("file", f"create_access_request -> "
                      f"{record[0].get('request_id') if record else filed} "
                      f"({record[0].get('status') if record else ''})")
        return {**ctx, "action": f"Filed access request: {filed}"}

    def seats_available(ctx: dict) -> dict:
        trace("branch", "over_limit is False -> no action needed")
        return {**ctx, "action": "No action needed — seats are available."}

    # STEP 3 (branch). RunnableBranch is LCEL's if/else: first matching predicate wins,
    # last entry is the default. This is where a chain strains — a graph would express
    # this as two edges. We branch on the over_limit flag the subscription tool computed.
    branch = RunnableBranch(
        (lambda ctx: bool(ctx["subscription"]) and ctx["subscription"][0]["over_limit"],
         RunnableLambda(file_request)),
        RunnableLambda(seats_available),
    )

    async def write_answer(ctx: dict) -> str:
        trace("answer", "LLM #2 turns everything gathered into the reply")
        return await answer.ainvoke(ctx)

    # The whole fixed pipeline, composed with `|`:
    return RunnableLambda(extract_info) | RunnableLambda(look_up) | branch | RunnableLambda(write_answer)


async def main() -> None:
    chain = await build_chain()
    question = (
        " ".join(sys.argv[1:]).strip()
        or "I'm E010 and Webex says I'm not licensed — can you help?"
    )
    print(f"You: {question}\n")
    # Four steps, always these four, always in this order — you can read them off
    # build_chain() before running anything. Compare with Exercise 2, where the model
    # picks the steps and the trace differs run to run.
    trace("start", "fixed pipeline: extract -> look_up -> branch -> answer")
    reply = await chain.ainvoke(question)
    trace("done", "pipeline finished — the same path every run")
    print(f"\nAssistant:\n{reply}")


if __name__ == "__main__":
    asyncio.run(main())
