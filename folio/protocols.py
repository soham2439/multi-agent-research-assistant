"""The planner delegates to an A2A peer which invokes the paper search MCP tool.

The default transports are ASGI and MCP memory streams, so a laptop needs no
open ports for agents. Both servers can also be deployed independently.
"""

import json
import os
from typing import Literal

import httpx
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from a2a.utils import new_agent_text_message
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from pydantic import BaseModel, Field

from .models import Paper, new_id
from .search import search_papers

mcp = FastMCP("Folio paper index")


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    source: Literal["local", "live"]


class Matches(BaseModel):
    papers: list[Paper] = Field(max_length=8)


@mcp.tool()
async def find_papers(query: str, source: Literal["local", "live"] = "local") -> Matches:
    """Search curated benchmark notes or arXiv abstracts by topic and model."""
    request = Search(query=query, source=source)
    return Matches(papers=await search_papers(request.query, request.source))


async def call_search(request: Search) -> Matches:
    async with create_connected_server_and_client_session(mcp) as client:
        result = await client.call_tool("find_papers", request.model_dump())
        if result.isError or not result.structuredContent:
            error = True
        else:
            error = False
            payload = result.structuredContent
    if error:
        raise RuntimeError("Paper search failed")
    return Matches.model_validate(payload)


class Librarian(AgentExecutor):
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        try:
            request = Search.model_validate_json(context.get_user_input())
            result = await call_search(request)
            message = result.model_dump_json()
        except (RuntimeError, ValueError):
            message = json.dumps({"error": "Paper search failed"})
        await event_queue.enqueue_event(new_agent_text_message(message))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        from a2a.types import UnsupportedOperationError
        from a2a.utils.errors import ServerError

        raise ServerError(error=UnsupportedOperationError())


def build_agent():
    card = AgentCard(
        name="Folio librarian",
        version="1.0.0",
        description="Rank papers with lexical and vector retrieval through MCP.",
        url=os.getenv("FOLIO_CARD_URL", "http://127.0.0.1:8000/agent/"),
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[
            AgentSkill(
                id="search",
                name="Search academic papers",
                description="Send JSON text with query and source (local or live).",
                tags=["arxiv", "papers"],
                examples=['{"query":"BERT","source":"local"}'],
            )
        ],
    )
    handler = DefaultRequestHandler(agent_executor=Librarian(), task_store=InMemoryTaskStore())
    return A2AStarletteApplication(agent_card=card, http_handler=handler).build()


agent = build_agent()


class SearchFailure(Exception):
    """A peer or upstream search service could not complete the request."""


async def delegate(query: str, source: str) -> list[Paper]:
    remote = os.getenv("FOLIO_A2A_URL")
    transport = None if remote else httpx.ASGITransport(app=agent)
    request = Search(query=query, source=source)
    message = {
        "messageId": new_id(),
        "role": "user",
        "kind": "message",
        "parts": [{"kind": "text", "text": request.model_dump_json()}],
    }
    payload = {
        "jsonrpc": "2.0",
        "method": "message/send",
        "id": new_id(),
        "params": {"message": message},
    }
    try:
        async with httpx.AsyncClient(transport=transport, timeout=45) as client:
            response = await client.post(remote or "http://librarian/", json=payload)
            response.raise_for_status()
        data = response.json()
        if data.get("id") != payload["id"]:
            raise ValueError("Unmatched JSON-RPC id")
        return Matches.model_validate_json(data["result"]["parts"][0]["text"]).papers
    except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as error:
        raise SearchFailure(
            "The paper search service is unavailable. Try again or use the local library."
        ) from error


if __name__ == "__main__":
    mcp.run(transport="stdio")
