"""Bounded plan → act → observe → reflect loops using LangGraph."""

import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from . import extraction, protocols
from .models import Run, Step
from .search import SYNONYMS, expand, terms


class State(TypedDict):
    run: Run
    context: str
    focus: str
    search: str
    attempts: int
    retry: bool


def plan(state: State):
    run = state["run"]
    context = state.get("context", "")
    focus = (run.query + " " + context).strip()[:500]
    run.plan = [
        f"Find papers about {focus} in "
        + ("the local library." if run.source == "local" else "arXiv."),
        "Rank candidates with BM25 and FAISS, then check whether the search needs a second pass.",
        "Extract benchmark values and match each one to a source sentence.",
    ]
    if context:
        run.steps.append(
            Step(
                agent="Planner",
                action="Recall",
                detail="Follow-up context from the selected run: " + context,
            )
        )
    words = terms(focus)
    search = " ".join(dict.fromkeys(words))[:500] or focus
    run.steps.append(Step(agent="Planner", action="Plan", detail="Search terms: " + search))
    return {"run": run, "focus": focus, "search": search, "attempts": 0}


async def act(state: State):
    run = state["run"]
    candidates = await protocols.delegate(state["search"], run.source)
    run.steps.append(
        Step(
            agent="Librarian",
            action="Search",
            detail=(f"A2A → MCP · {state['search']} · {len(candidates)} ranked papers"),
        )
    )
    previous = {p.id: p for p in run.papers}
    previous.update({p.id: p for p in candidates})
    run.papers = list(previous.values())[:8]
    return {"run": run, "attempts": state["attempts"] + 1}


def observe(state: State):
    run = state["run"]
    keywords = set(terms(state["focus"]))
    observed = set(terms(" ".join(p.title + " " + p.abstract for p in run.papers)))
    covered = len(keywords & observed) / max(1, len(keywords))
    weak = (
        not run.papers or covered < 0.5 or (len(keywords) == 1 and bool(keywords & SYNONYMS.keys()))
    )
    refined = expand(state["focus"])
    if run.source == "live":
        # arXiv uses AND semantics, so retry with a shorter phrase.
        words = terms(state["focus"])
        refined = " ".join(words[:2]) if len(words) > 2 else SYNONYMS.get(" ".join(words), "")
    retry = weak and state["attempts"] < 2 and bool(refined) and refined != state["search"]
    if retry:
        detail = f"Only {len(keywords & observed)} of {len(keywords)} terms covered or topic too broad. Retrying with {refined}."
    else:
        detail = f"{len(run.papers)} sources available after {state['attempts']} search attempts."
    run.steps.append(Step(agent="Critic", action="Refine" if retry else "Reflect", detail=detail))
    return {"run": run, "retry": retry, "search": refined if retry else state["search"]}


async def extract(state: State):
    run = state["run"]
    proposed = []
    for paper in run.papers:
        results, mode = await extraction.extract(paper)
        run.steps.append(
            Step(
                agent="Extractor",
                action=mode,
                detail=f"{paper.id} · {len(results)} candidate results",
            )
        )
        proposed.extend(extraction.verify(r, paper) for r in results)
    filtered = extraction.relevant(proposed, state["focus"])
    unique = {}
    for claim in filtered:
        key = (claim.model, claim.dataset, claim.metric, claim.value, claim.paper_id)
        if key not in unique or claim.status == "supported":
            unique[key] = claim
    run.claims = list(unique.values())
    return {"run": run}


async def check(state: State):
    run = state["run"]
    run.summary = extraction.summary(run.claims, run.papers)
    count = sum(c.status == "supported" for c in run.claims)
    run.steps.append(
        Step(
            agent="Verifier",
            action="Check citations",
            detail=f"{count} supported · {len(run.claims) - count} held for review",
        )
    )
    await asyncio.to_thread(extraction.audit, run.id, run.claims)
    return {"run": run}


def build():
    graph = StateGraph(State)
    for node in (plan, act, observe, extract, check):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "observe")
    graph.add_conditional_edges(
        "observe", lambda s: "act" if s["retry"] else "extract", ["act", "extract"]
    )
    graph.add_edge("extract", "check")
    graph.add_edge("check", END)
    return graph.compile()


workflow = build()


async def investigate(run: Run, context: str = "") -> Run:
    # Global LangSmith settings must not silently export a research history.
    with tracing_context(enabled=False):
        output = await workflow.ainvoke({"run": run, "context": context})
    return output["run"]
