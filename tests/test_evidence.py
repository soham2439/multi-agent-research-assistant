import pytest
from pydantic import ValidationError

from folio.extraction import rule_results, verify
from folio.library import LIBRARY
from folio.models import Paper
from folio.search import parse_feed, rank


@pytest.mark.parametrize(
    "field,value",
    [
        ("value", 9.3),
        ("dataset", "Other"),
        ("metric", "precision"),
        ("model", "Other"),
        ("quote", "irrelevant"),
        ("quote", "BERT scored 93.2 Test F1 on SQuAD v1."),
    ],
)
def test_reject_mutated_claim(field, value):
    paper = next(p for p in LIBRARY if p.id == "1810.04805")
    claim = rule_results(paper)[0]
    assert verify(claim, paper).status == "supported"
    assert verify(claim.model_copy(update={field: value}), paper).status == "needs_review"


def test_local_retrieval():
    assert rank(LIBRARY, "transformer bleu")[0].id == "1706.03762"
    assert rank(LIBRARY, "nonsenseword") == []
    assert not rank([], "test")


def test_remote_format():
    raw = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>http://arxiv.org/abs/1234.00001v1</id><published>2020-10-09T12:00:00Z</published>
    <author><name>Example</name></author><title>Sample</title>
    <summary>DemoNet achieves 91.7% accuracy on DemoSet.</summary>
    </entry></feed>"""
    paper = parse_feed(raw)[0]
    assert paper.url == "https://arxiv.org/abs/1234.00001v1"
    assert paper.year == 2020
    assert verify(rule_results(paper)[0], paper).status == "supported"
    with pytest.raises(ValidationError):
        Paper.model_validate({**paper.model_dump(), "url": "javascript:example"})
    with pytest.raises(ValueError):
        parse_feed(b"<!DOCTYPE html><html/>")
