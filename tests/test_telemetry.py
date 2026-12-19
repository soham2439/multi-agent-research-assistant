"""Collect the real Langfuse SDK traffic on loopback, without cloud credentials."""

import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from folio.extraction import audit, rule_results, verify
from folio.library import LIBRARY


def test_langfuse_wire_format(monkeypatch):
    import langfuse

    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if data.startswith(b"\x1f\x8b"):
                data = gzip.decompress(data)
            received.append(data)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"successes":[],"errors":[]}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
        monkeypatch.setenv("LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_port}")
        client = langfuse.Langfuse(
            public_key="pk-lf-test",
            secret_key="sk-lf-test",
            base_url=f"http://127.0.0.1:{server.server_port}",
        )
        monkeypatch.setattr(langfuse, "get_client", lambda: client)
        paper = next(p for p in LIBRARY if p.id == "1706.03762")
        example = rule_results(paper)[0]
        checked = verify(example, paper)
        try:
            audit("demo", [checked])
            client.flush()
        finally:
            client.shutdown()
            server.shutdown()
            thread.join()
    events = b"\n".join(received)
    assert b"citation-supported" in events
    assert checked.id.encode() in events
    assert example.quote.encode() not in events
