import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from folio import extraction, protocols
from folio.library import LIBRARY
from folio.models import Results


@pytest.mark.asyncio
@pytest.mark.parametrize("omitted", [False, True])
async def test_pydantic_ai_openai_chat_contract(monkeypatch, omitted):
    """Exercise the actual Pydantic AI provider. Only the HTTP response is simulated."""
    paper = next(p for p in LIBRARY if p.id == "1706.03762")
    expected = extraction.rule_results(paper)
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            data = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "benchmark-extractor",
                    "created": 1,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": Results(
                                    results=expected[:1] if omitted else expected
                                ).model_dump_json(),
                            },
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("FOLIO_MODEL_URL", f"http://127.0.0.1:{server.server_port}/v1")
        extraction.extractor.cache_clear()
        try:
            results, mode = await extraction.extract(paper)
        finally:
            extraction.extractor.cache_clear()
            server.shutdown()
            thread.join()
    assert mode == ("Pydantic AI + local parser" if omitted else "Pydantic AI")
    assert results == expected
    assert captured[0]["response_format"]["type"] == "json_schema"
    assert captured[0]["messages"][-1]["content"] == paper.abstract


def test_langfuse_scoring(monkeypatch):
    import langfuse

    client = MagicMock()
    span = MagicMock()

    @contextmanager
    def observe(**kwargs):
        yield span

    client.start_as_current_observation = observe
    monkeypatch.setattr(langfuse, "get_client", lambda: client)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "local")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "local")
    paper = next(p for p in LIBRARY if p.id == "1706.03762")
    result = extraction.rule_results(paper)[0]
    extraction.audit(
        "demo",
        [
            extraction.verify(result, paper),
            extraction.verify(result.model_copy(update={"value": 0.1}), paper),
        ],
    )
    assert [args.kwargs["value"] for args in span.score.call_args_list] == [1, 0]
    assert all("quote" not in args.kwargs for args in span.score.call_args_list)


@pytest.mark.asyncio
async def test_retry_an_abstention_with_individual_sentences(monkeypatch):
    rows = ["On Atlas, Vega scored 72.5 F1.", "Vega scored 55.1 BLEU on Sumatra."]
    paper = LIBRARY[0].model_copy(update={"abstract": " ".join(rows)})
    expected = extraction.rule_results(paper)
    calls = []

    async def predict(text):
        calls.append(text)
        return SimpleNamespace(output=Results(results=[c for c in expected if c.quote == text]))

    monkeypatch.setenv("FOLIO_MODEL_URL", "http://localhost")
    monkeypatch.setattr(extraction, "extractor", lambda *args: SimpleNamespace(run=predict))
    found, mode = await extraction.extract(paper)
    assert calls == [paper.abstract, *rows]
    assert len(found) == 2 and found == expected and "retry" in mode
    assert all(extraction.verify(c, paper).status == "supported" for c in found)


@pytest.mark.asyncio
async def test_mcp_failed_tool(monkeypatch):
    async def fail(*args):
        raise RuntimeError("Untrusted service response")

    monkeypatch.setattr(protocols, "search_papers", fail)
    with pytest.raises(protocols.SearchFailure) as error:
        await protocols.delegate("bert", "live")
    assert "Untrusted" not in str(error.value)


@pytest.mark.asyncio
async def test_mcp_tool_catalog():
    async with protocols.create_connected_server_and_client_session(protocols.mcp) as client:
        tools = await client.list_tools()
        assert "find_papers" in [t.name for t in tools.tools]
