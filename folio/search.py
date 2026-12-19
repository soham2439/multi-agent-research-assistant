"""Hybrid retrieval and controlled live paper discovery."""

import asyncio
import os
import re
import time
from datetime import datetime
from functools import lru_cache
from threading import Lock
from xml.etree import ElementTree

import faiss
import httpx
import numpy as np
from rank_bm25 import BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

from .library import LIBRARY
from .models import Paper

STOP = set(
    "a an by and are after about best can compare comparison dataset do does did during for from find get give has how in is it me models model of on or paper papers please perform performance report reported result results score scores show tell than that the their these they to using versus vs what when where which with would achieve achieved benchmark benchmarks".split()
)
SYNONYMS = {
    "qa": "question answering squad",
    "mt": "machine translation BLEU",
    "classification": "imagenet",
    "detection": "object coco",
    "translation": "wmt bleu",
    "vision": "image classification imagenet",
    "rag": "retrieval augmented generation",
    "nlp": "language understanding",
    "llm": "language models",
    "quantization": "QLoRA",
    "finetuning": "QLoRA",
    "adapter": "QLoRA",
    "cnn": "convolutional imagenet",
    "cnns": "convolutional imagenet",
    "vit": "vision transformer",
    "resnets": "resnet",
    "transformers": "transformer",
    "acc": "accuracy",
    "bert": "bidirectional language understanding",
}
_search_lock = Lock()
_next_request = 0.0


def terms(query: str) -> list[str]:
    # Normalize compact family names before both indexing and query expansion.
    normalized = re.sub(r"\b([a-z]+net)(?=b?\d+\b)", r"\1 ", query.lower())
    return [w for w in re.findall(r"[a-z]+[0-9]*|\d+", normalized) if w not in STOP]


def expand(query: str) -> str:
    tokens = terms(query)
    return " ".join(dict.fromkeys(tokens + [SYNONYMS[t] for t in tokens if t in SYNONYMS]))[:500]


def _pace():
    global _next_request
    with _search_lock:
        now = time.monotonic()
        delay = max(0.0, _next_request - now)
        _next_request = now + delay + 3.1
    return delay


async def arxiv(query: str) -> list[Paper]:
    keywords = list(dict.fromkeys(terms(query)))[:6]
    if not keywords:
        return []
    await asyncio.sleep(_pace())
    async with httpx.AsyncClient(timeout=15, headers={"User-Agent": "FolioResearch/1.0"}) as client:
        response = await client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": " AND ".join("all:" + term for term in keywords),
                "max_results": 8,
                "sortBy": "relevance",
            },
        )
        response.raise_for_status()
    return parse_feed(response.content)


def parse_feed(raw: bytes) -> list[Paper]:
    if len(raw) > 2_000_000 or b"<!DOCTYPE" in raw.upper():
        raise ValueError("Unexpected arXiv feed")
    root = ElementTree.fromstring(raw)
    ns = "{http://www.w3.org/2005/Atom}"
    papers = []
    for entry in root.findall(ns + "entry")[:8]:

        def field(name):
            return " ".join(entry.findtext(ns + name, default="").split())

        ref = field("id").partition("/abs/")[2]
        if not ref or not field("summary") or not re.fullmatch(r"[\w./-]+", ref):
            continue
        papers.append(
            Paper(
                id=ref,
                title=field("title")[:500],
                authors=[
                    a.findtext(ns + "name", default="") for a in entry.findall(ns + "author")[:100]
                ],
                year=datetime.fromisoformat(field("published")).year,
                url="https://arxiv.org/abs/" + ref,
                abstract=field("summary")[:12000],
            )
        )
    return papers


@lru_cache(maxsize=1)
def encoder():
    name = os.getenv("FOLIO_EMBEDDINGS", "")
    if not name:
        return None
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu", local_files_only=True, trust_remote_code=False)


def embed(texts: list[str], query: str):
    model = encoder()
    if model is not None:
        return model.encode(texts + [query], normalize_embeddings=True, convert_to_numpy=True)
    # Fit a small latent semantic space on the current documents. This requires
    # no pretrained checkpoint and adapts to new papers on every live search.
    import torch

    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=8192, dtype=np.float32
    )
    matrix = torch.from_numpy(vectorizer.fit_transform(texts).toarray())
    vector = torch.from_numpy(vectorizer.transform([query]).toarray())
    with torch.inference_mode():
        _, singular, vt = torch.linalg.svd(matrix, full_matrices=False)
        k = max(1, min(48, int((singular > 1e-6).sum())))
        features = torch.cat([matrix, vector]) @ vt[:k].T
        return torch.nn.functional.normalize(features).contiguous().numpy()


def rank(papers: list[Paper], query: str, limit: int = 5) -> list[Paper]:
    if not papers or not terms(query):
        return []
    texts = [p.title + " " + p.abstract for p in papers]
    # Index the compact spelling of numbered names such as DETR-DC5 and
    # CIFAR-10. Keep the original text for the encoder and citation checks.
    corpus = []
    for text in texts:
        aliases = re.findall(r"\b[a-z]+(?:-[a-z]*\d+)+\b", text.lower())
        corpus.append(terms(text) + [a.replace("-", "") for a in aliases] or ["_"])
    keywords = set(terms(query))
    sparse = BM25Plus(corpus, delta=0).get_scores(list(keywords))
    vectors = np.ascontiguousarray(embed(texts, query), dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors[:-1])
    sims, idx = index.search(vectors[-1:], len(papers))
    dense = dict(zip(idx[0], sims[0]))
    fused = np.zeros(len(papers))
    for order in (idx[0], np.argsort(-sparse)):
        for place, i in enumerate(order):
            fused[i] += 1 / (60 + place + 1)
    # Require real evidence of a match. Top k alone would return papers for
    # nonsense queries, particularly on a tiny local corpus.
    ranked = sorted(range(len(papers)), key=lambda i: (-fused[i], -sparse[i], i))
    return [
        papers[i]
        for i in ranked
        if (sparse[i] > 0 and sparse[i] >= 0.24 * max(sparse))
        or (encoder() is not None and dense[i] > 0.54)
    ][:limit]


async def search_papers(query: str, source: str) -> list[Paper]:
    candidates = LIBRARY if source == "local" else await arxiv(query)
    return await asyncio.to_thread(rank, candidates, query)
