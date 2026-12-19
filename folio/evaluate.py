"""Small, reproducible regression set for the local pipeline. No live queries."""

import asyncio
import json
import logging
import os

from .graph import investigate
from .models import Run

# Each case fixes an expected paper, verified numeric values and review count.
# This is a functional regression set, not a generalization benchmark.
CASES = [
    ("BERT SQuAD", "1810.04805", [93.2, 83.1], 0),
    ("BERT SQuAD v2.0", "1810.04805", [83.1], 0),
    ("BERT GLUE", "1810.04805", [80.5], 0),
    ("Transformer WMT English-to-French BLEU", "1706.03762", [41.8], 0),
    ("EfficientNet-B7 ImageNet", "1905.11946", [84.3], 0),
    ("ResNet-50 top-1 accuracy on ImageNet", "1905.11946", [76.0], 0),
    ("ResNet ensemble error on ImageNet", "1512.03385", [], 1),
    ("DETR COCO AP", "2005.12872", [42.0, 43.3, 44.9], 0),
    ("ViT CIFAR-10", "2010.11929", [99.5], 0),
    ("RAG-Sequence TriviaQA", "2005.11401", [55.8], 0),
    ("QLoRA Vicuna", "2305.14314", [99.3, 97.8], 0),
    ("BERT on ImageNet", None, [], 0),
    ("unrelated oceanography", None, [], 0),
]


async def evaluate():
    ranks = []
    rows = []
    for query, paper, expected, reviews in CASES:
        run = await investigate(Run(query=query, source="local"))
        papers = [p.id for p in run.papers]
        if paper:
            ranks.append(1 / (papers.index(paper) + 1) if paper in papers else 0)
        values = sorted(c.value for c in run.claims if c.status == "supported")
        pending = sum(c.status == "needs_review" for c in run.claims)
        rows.append(
            {
                "query": query,
                "paper_rank": papers.index(paper) + 1 if paper in papers else None,
                "values": values,
                "pending": pending,
                "pass": (not paper or paper in papers)
                and sorted(expected) == values
                and pending == reviews,
            }
        )
    return {
        "cases": len(rows),
        "passed": sum(row["pass"] for row in rows),
        "mean_reciprocal_rank": round(sum(ranks) / len(ranks), 4),
        "ranked_queries": len(ranks),
        "results": rows,
    }


if __name__ == "__main__":
    for option in ("FOLIO_A2A_URL", "FOLIO_MODEL_URL", "LANGFUSE_SECRET_KEY"):
        os.environ.pop(option, None)
    logging.disable(logging.INFO)
    report = asyncio.run(evaluate())
    print(json.dumps(report, indent=2))
    if report["passed"] != report["cases"]:
        raise SystemExit(1)
