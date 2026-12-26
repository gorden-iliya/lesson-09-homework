"""
Shared wiring — identical in every exercise folder of this lesson.

The tools and the model never change across the four exercises; only the
orchestration around them does. Keeping this file constant is the whole point of
the lesson: when you diff one exercise's agent against the next, every difference
you see is the *framework*, not the plumbing.

Two things live here:
  - get_model()  : the one provider seam (Bedrock today; swap this to move providers)
  - load_tools() : discover Lesson 8's MCP tools and hand them to the framework
"""

import os

from dotenv import find_dotenv, load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv(find_dotenv())

# Lesson 8's server, unchanged. Start it in another terminal first (see the README).
MCP_SERVER_URL = os.environ.get("MCP_SERVER_URL", "http://127.0.0.1:9876/mcp")
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "us.amazon.nova-2-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "us-east-1")

SYSTEM_PROMPT = (
    "You are the NovaOps internal assistant. Answer employee questions using the "
    "tools available to you. Prefer calling a tool over guessing, and ground every "
    "answer in what the tools return."
)


def get_model() -> ChatBedrockConverse:
    """The single provider-specific line in the whole lab.

    ChatBedrockConverse is LangChain's wrapper over the Bedrock Converse API — the
    same API you called by hand in Lesson 8, now behind a LangChain chat model so
    the frameworks can drive it. Swap this one line for ChatOpenAI / ChatAnthropic
    and every graph in this lesson would run unchanged.
    """
    return ChatBedrockConverse(model=MODEL_ID, region_name=REGION)


async def load_tools() -> list:
    """Discover the NovaOps tools from the MCP server as LangChain tools.

    langchain-mcp-adapters does the bridging Lesson 8's mcp_tools_to_bedrock() did
    by hand — it connects over the same streamable-HTTP transport, calls list_tools,
    and wraps each MCP tool as a LangChain tool the frameworks understand. This is
    the seam that keeps the tool layer provider- and framework-neutral.
    """
    client = MultiServerMCPClient(
        {"novaops": {"url": MCP_SERVER_URL, "transport": "streamable_http"}}
    )
    return await client.get_tools()
