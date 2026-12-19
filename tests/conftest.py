import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from folio.app import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "DATABASE_URL", os.getenv("FOLIO_TEST_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    )
    for key in (
        "REDIS_URL",
        "FOLIO_MODEL_URL",
        "FOLIO_A2A_URL",
        "FOLIO_EMBEDDINGS",
        "LANGFUSE_SECRET_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    if os.getenv("FOLIO_TEST_REDIS_URL"):
        monkeypatch.setenv("REDIS_URL", os.environ["FOLIO_TEST_REDIS_URL"])
    with TestClient(app, headers={"X-Session-ID": str(uuid4())}) as c:
        yield c
