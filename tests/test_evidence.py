import pytest
from pydantic import ValidationError

from folio.extraction import relevant, rule_results, verify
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


@pytest.mark.parametrize(
    "query,expected",
    [
        ("EfficientNet-B6 ImageNet", set()),
        ("GPT-4 SQuAD", set()),
        ("BERT SQuAD v3.0", set()),
        ("ResNet-101 on ImageNet", set()),
        ("ResNet50 on ImageNet", {76.0}),
        ("ResNet-50 vs EfficientNet-B7 on ImageNet", {76.0, 84.3}),
        ("BERT Test F1 SQuAD v2.0", {83.1}),
        ("BERT F1-score SQuAD v1.1", {93.2}),
    ],
)
def test_explicit_identifiers_cannot_be_replaced_by_a_related_result(query, expected):
    claims = [verify(row, paper) for paper in LIBRARY for row in rule_results(paper)]
    assert {c.value for c in relevant(claims, query)} == expected


@pytest.mark.parametrize(
    "sentence,status",
    [
        ("DemoNet scored 35 training runs on ImageNet.", "needs_review"),
        ("DemoNet scored 175% accuracy on DemoSet.", "needs_review"),
        ("DemoNet obtained 102 relative score (%) on DemoSet.", "supported"),
        ("PineLite achieved 81.4 accuracy on Canopy.", "supported"),
    ],
)
def test_citation_checks_metric_and_scale(sentence, status):
    paper = LIBRARY[0].model_copy(update={"abstract": sentence})
    (row,) = rule_results(paper)
    assert verify(row, paper).status == status


def test_one_bad_abstract_row_does_not_hide_valid_evidence():
    oversized = "D" * 101
    text = (
        f"{oversized} scored 10 BLEU on DemoSet. "
        f"We measured accuracy of 89% on {oversized}. "
        "DemoNet achieved 91.7% accuracy on DemoSet."
    )
    paper = LIBRARY[0].model_copy(update={"abstract": text})
    (valid,) = rule_results(paper)
    assert valid.model == "DemoNet"
    assert verify(valid, paper).status == "supported"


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
