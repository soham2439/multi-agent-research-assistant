"""SQL is authoritative. Redis keeps short-lived context for selected parents."""

import logging
import os
from datetime import datetime

from redis import Redis, RedisError
from sqlalchemy import DateTime, Index, String, Text, create_engine, delete, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from .extraction import summary
from .models import Review, Run, Step


class Base(DeclarativeBase):
    pass


class Entry(Base):
    __tablename__ = "research_runs"
    __table_args__ = (Index("history", "owner", "created_at"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    owner: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    body: Mapped[str] = mapped_column(Text)
    version: Mapped[int] = mapped_column(default=1)


class Missing(Exception):
    pass


class Conflict(Exception):
    pass


class History:
    def __init__(self):
        url = os.getenv("DATABASE_URL", "sqlite:///folio.db")
        options = {}
        if url.startswith("sqlite"):
            options["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url:
                options["poolclass"] = StaticPool
        self.engine = create_engine(url, pool_pre_ping=True, **options)
        Base.metadata.create_all(self.engine)
        redis = os.getenv("REDIS_URL")
        self.cache = (
            Redis.from_url(redis, decode_responses=True, socket_connect_timeout=1, socket_timeout=1)
            if redis
            else None
        )

    def close(self):
        self.engine.dispose()
        if self.cache:
            self.cache.close()

    def list(self, owner: str, limit: int, offset: int) -> list[Run]:
        with Session(self.engine) as db:
            query = select(Entry.body).where(Entry.owner == owner).order_by(Entry.created_at.desc())
            return [
                Run.model_validate_json(body)
                for body in db.scalars(query.limit(limit).offset(offset))
            ]

    def _row(self, db, owner, run_id):
        row = db.scalar(select(Entry).where(Entry.id == run_id, Entry.owner == owner))
        if not row:
            raise Missing
        return row

    def get(self, owner, run_id):
        with Session(self.engine) as db:
            return Run.model_validate_json(self._row(db, owner, run_id).body)

    def _memory(self, action, *args):
        if self.cache:
            try:
                return getattr(self.cache, action)(*args)
            except RedisError:
                logging.getLogger(__name__).warning("Redis unavailable, using SQL memory")
        return None

    def context(self, owner, run_id):
        # Recheck ownership and current version even on a Redis hit.
        with Session(self.engine) as db:
            version = db.scalar(
                select(Entry.version).where(Entry.id == run_id, Entry.owner == owner)
            )
            if version is None:
                raise Missing
        key = f"folio:{owner}:{run_id}:{version}"
        cached = self._memory("get", key)
        if cached:
            return cached
        parent = self.get(owner, run_id)
        models = list(
            dict.fromkeys(c.model for c in parent.claims if c.status in {"supported", "accepted"})
        )
        context = " ".join(models[:3]) or parent.query[:200]
        self._memory("setex", key, 86400, context)
        return context

    def save(self, owner, run):
        with Session(self.engine) as db, db.begin():
            db.add(
                Entry(id=run.id, owner=owner, created_at=run.created_at, body=run.model_dump_json())
            )

    def review(self, owner, run_id, review: Review):
        with Session(self.engine) as db, db.begin():
            row = self._row(db, owner, run_id)
            run = Run.model_validate_json(row.body)
            claim = next((c for c in run.claims if c.id == str(review.claim_id)), None)
            if not claim:
                raise Missing
            if claim.status != "needs_review":
                raise Conflict
            claim.status = review.decision
            claim.note = review.note
            run.steps.append(
                Step(
                    agent="Reviewer",
                    action=claim.status.capitalize(),
                    detail=f"{claim.model} · {claim.note}",
                )
            )
            run.summary = summary(run.claims, run.papers)
            version = row.version
            changed = db.execute(
                update(Entry)
                .where(Entry.owner == owner, Entry.id == run_id, Entry.version == version)
                .values(body=run.model_dump_json(), version=version + 1)
            )
            if changed.rowcount != 1:
                raise Conflict
        self._memory("delete", f"folio:{owner}:{run_id}:{version}")
        return run

    def delete(self, owner, run_id):
        with Session(self.engine) as db, db.begin():
            version = self._row(db, owner, run_id).version
            result = db.execute(
                delete(Entry).where(
                    Entry.id == run_id, Entry.owner == owner, Entry.version == version
                )
            )
            if result.rowcount != 1:
                raise Conflict
        self._memory("delete", f"folio:{owner}:{run_id}:{version}")
