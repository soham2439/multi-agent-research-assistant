"""Single-worker loopback chat service for trying a trained adapter locally."""

import argparse
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import BASE, Generator, default_adapter
from .task import MODEL_NAME, PORT, TOKENS


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str = Field(max_length=24000)


class Request(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=12)
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)


def create_app(generator: Generator) -> FastAPI:
    app = FastAPI(title=f"Local {MODEL_NAME} adapter")
    device = Lock()

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
        }

    @app.post("/v1/chat/completions")
    def completions(body: Request):
        if body.model != MODEL_NAME:
            raise HTTPException(404, f"Only {MODEL_NAME} is loaded")
        if body.stream:
            raise HTTPException(400, "Streaming is unavailable in the local test server")
        messages = [message.model_dump() for message in body.messages]
        for item in messages:
            if item["role"] == "developer":
                item["role"] = "system"
        maximum = min(TOKENS, body.max_completion_tokens or body.max_tokens or TOKENS)
        try:
            with device:
                text, inputs, outputs = generator.generate(messages, maximum)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "model": MODEL_NAME,
            "created": int(time.time()),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "length" if outputs == maximum else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": inputs,
                "completion_tokens": outputs,
                "total_tokens": inputs + outputs,
            },
        }

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--adapter", type=Path, default=default_adapter())
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true", help="Use float32 CPU inference")
    device.add_argument(
        "--cpu-bf16", action="store_true", help="Load dense weights in bfloat16 on CPU"
    )
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    app = create_app(
        Generator(args.base, args.adapter, args.cpu or args.cpu_bf16, cpu_bf16=args.cpu_bf16)
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
