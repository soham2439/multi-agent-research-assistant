"""Check the Pydantic AI path with one sourced result absent from training."""

import asyncio
import os

from .extraction import extract, verify
from .library import LIBRARY
from .models import Benchmark


async def main():
    os.environ.setdefault("FOLIO_MODEL_URL", "http://127.0.0.1:8001/v1")
    source = next(p for p in LIBRARY if p.id == "1905.11946")
    note = source.abstract.splitlines()[1]
    paper = source.model_copy(update={"abstract": note})
    expected = Benchmark(
        model="EfficientNet-B7",
        dataset="ImageNet",
        metric="top-1 accuracy (%)",
        value=84.3,
        quote=note,
    )
    proposals, mode = await extract(paper)
    if mode != "Pydantic AI":
        raise SystemExit(f"Model verification failed. Received {mode}.")
    claims = [verify(result, paper) for result in proposals]
    if proposals != [expected] or not all(c.status == "supported" for c in claims):
        raise SystemExit(f"Model responded but missed the expected claim. Received {claims!r}")
    print(f"{mode} returned {claims[0].quote} Citation check passed.")


if __name__ == "__main__":
    asyncio.run(main())
