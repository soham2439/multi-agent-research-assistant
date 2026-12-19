from uuid import uuid4

import pytest

from folio import protocols
from folio.models import Benchmark


def ask(client, query, **kwargs):
    response = client.post("/api/runs", json={"query": query, **kwargs})
    assert response.status_code == 201, response.text
    return response.json()


def test_home_and_agent_card(client):
    assert "Folio" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/agent/.well-known/agent-card.json").json()["skills"][0]["id"] == "search"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("How does BERT perform on SQuAD?", {83.1, 93.2}),
        ("Compare ImageNet top-1 accuracy for ResNet and EfficientNet", {84.3, 76, 77.1, 77.8}),
        ("What BLEU scores did the Transformer achieve on WMT 2014?", {28.4, 41.8}),
        ("DETR on COCO", {42, 43.3, 44.9}),
        ("QLoRA Vicuna", {99.3, 97.8}),
        ("RAG TriviaQA", {55.8, 54.8}),
        ("BERT on ImageNet", set()),
        ("ResNet50", {76}),
        ("EfficientNetB7", {84.3}),
        ("DETRDC5", {43.3}),
        ("CIFAR10", {99.5}),
        ("CIFAR100", set()),
        ("EfficientNet-B6 on ImageNet", set()),
        ("BERT SQuAD v3.0", set()),
        ("nonexistent-topic-xxx", set()),
    ],
)
def test_end_to_end(client, query, expected):
    run = ask(client, query)
    assert {c["value"] for c in run["claims"]} == expected, run
    for claim in run["claims"]:
        assert claim["status"] == "supported"
        paper = next(p for p in run["papers"] if p["id"] == claim["paper_id"])
        assert claim["quote"] in paper["abstract"]
    assert run["steps"][-1]["action"] == "Check citations"


def test_reflection(client):
    run = ask(client, "QA")
    assert [s["action"] for s in run["steps"]].count("Search") == 2
    assert any(c["model"] == "BERT" for c in run["claims"])


def test_followup_and_isolation(client):
    parent = ask(client, "BERT on SQuAD")
    follow = ask(client, "And on GLUE?", parent_id=parent["id"])
    assert [c["value"] for c in follow["claims"]] == [80.5]
    assert client.get("/api/runs?limit=1&offset=1").json()[0]["id"] == parent["id"]
    # A second follow-up exercises cached context when Redis is enabled.
    again = ask(client, "And on MultiNLI?", parent_id=parent["id"])
    assert [c["value"] for c in again["claims"]] == [86.7]
    endpoint = "/api/runs/" + parent["id"]
    assert client.get(endpoint).json() == parent
    outsider = {"X-Session-ID": str(uuid4())}
    assert client.get("/api/runs", headers=outsider).json() == []
    assert client.get(endpoint, headers=outsider).status_code == 404
    assert client.delete(endpoint, headers=outsider).status_code == 404
    assert (
        client.post(
            "/api/runs", headers=outsider, json={"query": "GLUE", "parent_id": parent["id"]}
        ).status_code
        == 404
    )
    assert client.delete(endpoint).status_code == 204
    assert client.get(endpoint).status_code == 404


@pytest.mark.parametrize("decision", ["accepted", "rejected"])
def test_review_is_final_and_private(client, decision):
    run = ask(client, "ResNet ensemble ImageNet error")
    assert len(run["claims"]) == 1
    claim = run["claims"][0]
    assert claim["status"] == "needs_review"
    assert "3.57" not in run["summary"]
    endpoint = f"/api/runs/{run['id']}/review"
    data = {
        "claim_id": claim["id"],
        "decision": decision,
        "note": "Checked abstract, ensemble result.",
    }
    assert (
        client.post(endpoint, json=data, headers={"X-Session-ID": str(uuid4())}).status_code == 404
    )
    response = client.post(endpoint, json=data)
    assert response.status_code == 200
    updated = response.json()
    assert updated["claims"][0]["status"] == decision
    assert ("3.57" in updated["summary"]) == (decision == "accepted")
    assert client.post(endpoint, json=data).status_code == 409


def test_untrusted_model_held_for_review(client, monkeypatch):
    async def bad_extractor(paper):
        return [
            Benchmark(model="BERT", dataset="SQuAD", metric="F1", value=99, quote="made up")
        ], "test"

    monkeypatch.setattr("folio.extraction.extract", bad_extractor)
    run = ask(client, "BERT SQuAD")
    assert run["claims"][0]["status"] == "needs_review"
    assert "99" not in run["summary"]


def test_upstream_error(client, monkeypatch):
    async def error(*args):
        raise protocols.SearchFailure("Paper search failed")

    monkeypatch.setattr(protocols, "delegate", error)
    assert client.post("/api/runs", json={"query": "NLP"}).status_code == 502
    assert client.get("/api/runs").json() == []


@pytest.mark.parametrize(
    "bad",
    [
        {"query": "   "},
        {"query": "x" * 501},
        {"query": "QA", "source": "file"},
        {"query": "QA", "owner": "arbitrary"},
    ],
)
def test_validation(client, bad):
    assert client.post("/api/runs", json=bad).status_code == 422
