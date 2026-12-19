from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


def new_id() -> str:
    return str(uuid4())


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=500)
    source: Literal["local", "live"] = "local"
    parent_id: UUID | None = None


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim_id: UUID
    decision: Literal["accepted", "rejected"]
    note: str = Field(min_length=1, max_length=1000)


class Paper(BaseModel):
    id: str = Field(pattern=r"^[\w./-]{1,90}$")
    title: str = Field(min_length=1, max_length=500)
    authors: list[str] = Field(max_length=100)
    year: int | None
    url: str = Field(pattern=r"^https://arxiv\.org/(pdf|abs)/[\w./-]+(#page=\d+)?$")
    abstract: str = Field(max_length=12000)


class Benchmark(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    model: str = Field(min_length=1, max_length=100)
    dataset: str = Field(min_length=1, max_length=100)
    metric: str = Field(min_length=1, max_length=80)
    value: FiniteFloat
    quote: str = Field(min_length=1, max_length=1000)


class Results(BaseModel):
    results: list[Benchmark] = Field(max_length=20)


class Claim(Benchmark):
    id: str = Field(default_factory=new_id)
    paper_id: str
    status: Literal["supported", "needs_review", "accepted", "rejected"]
    reason: str
    note: str = ""


class Step(BaseModel):
    agent: str
    action: str
    detail: str


class Run(BaseModel):
    id: str = Field(default_factory=new_id)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    query: str
    source: Literal["local", "live"]
    parent_id: str | None = None
    summary: str = ""
    plan: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    papers: list[Paper] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
