"""FastAPI entry point for Folio."""

import asyncio
import os
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Header, Query
from fastapi import Request as HTTPRequest
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .graph import investigate
from .models import Request, Review, Run
from .protocols import SearchFailure, agent
from .store import Conflict, History, Missing

STATIC = Path(__file__).resolve().parents[1] / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.history = History()
    app.state.capacity = asyncio.Semaphore(3)
    try:
        yield
    finally:
        app.state.history.close()


app = FastAPI(title="Folio", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/agent", agent)


@app.middleware("http")
async def headers(request: HTTPRequest, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path == "/":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(Missing)
async def missing(request, exc):
    return JSONResponse({"detail": "Run or claim not found."}, status_code=404)


@app.exception_handler(Conflict)
async def conflict(request, exc):
    return JSONResponse(
        {"detail": "This run has changed. Reload it before reviewing."}, status_code=409
    )


@app.exception_handler(SearchFailure)
async def unavailable(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=502)


def session(x_session_id: Annotated[UUID, Header()]) -> str:
    return sha256(x_session_id.bytes).hexdigest()


Owner = Annotated[str, Depends(session)]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "sources": ["local", "live"],
        "model": os.getenv("FOLIO_MODEL", "benchmark-extractor")
        if os.getenv("FOLIO_MODEL_URL")
        else "Local parser",
        "memory": "Redis + SQL" if app.state.history.cache else "SQL",
    }


@app.get("/api/runs")
def history(
    owner: Owner,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Run]:
    return app.state.history.list(owner, limit, offset)


@app.get("/api/runs/{run_id}")
def get_run(run_id: UUID, owner: Owner) -> Run:
    return app.state.history.get(owner, str(run_id))


@app.post("/api/runs", status_code=201)
async def submit(body: Request, owner: Owner) -> Run:
    store = app.state.history
    parent = str(body.parent_id) if body.parent_id else None
    context = await asyncio.to_thread(store.context, owner, parent) if parent else ""
    run = Run(query=body.query, source=body.source, parent_id=parent)
    async with app.state.capacity:
        result = await investigate(run, context)
        await asyncio.to_thread(store.save, owner, result)
    return result


@app.post("/api/runs/{run_id}/review")
def review(run_id: UUID, body: Review, owner: Owner) -> Run:
    return app.state.history.review(owner, str(run_id), body)


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: UUID, owner: Owner):
    app.state.history.delete(owner, str(run_id))
