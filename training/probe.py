"""Probe the running adapter through its chat endpoint with a held-out fixture."""

import json
import os
from urllib.request import Request, urlopen

from .task import MODEL_NAME, PORT, TOKENS, examples, score


def main():
    endpoint = os.getenv("FOLIO_MODEL_URL", f"http://127.0.0.1:{PORT}/v1").rstrip("/")
    fixture = next(examples("test"))
    payload = {
        "model": os.getenv("FOLIO_MODEL", MODEL_NAME),
        "messages": fixture[:-1],
        "temperature": 0,
        "max_tokens": TOKENS,
    }
    request = Request(
        endpoint + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    candidate = result["choices"][0]["message"]["content"].strip()
    checks = score(candidate, fixture)
    print(
        json.dumps({"model": result["model"], "prediction": candidate, "checks": checks}, indent=2)
    )
    if not checks["exact_result"]:
        raise SystemExit("The adapter responded but its prediction did not pass the fixture check.")


if __name__ == "__main__":
    main()
