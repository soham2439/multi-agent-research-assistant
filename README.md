# Folio · Multi-agent research assistant

Ask a benchmark question, inspect the papers behind each number and review the proposals that the verifier holds back. The default installation works without credentials, paid APIs or pretrained weights.

![Folio research workspace](docs/workspace.png)

[See a cited result on mobile](docs/mobile-findings.png)

## Run locally

On Windows with Python 3.12 installed, double-click [run.bat](run.bat). For a manual install, run these commands in PowerShell from the repository root. On macOS or Linux substitute `.venv/bin/python` for the Windows interpreter path.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn folio.app:app --port 8000
```

Open [Folio](http://127.0.0.1:8000) or [the API explorer](http://127.0.0.1:8000/docs). For optional settings, copy `.env.example` to `.env`, uncomment the settings you need and add `--env-file .env` to uvicorn.

### Three things to try

1. Ask **How does BERT perform on SQuAD?** Follow up with **And on GLUE?** The second run uses the first run's model context.
2. Ask **Compare ImageNet top-1 accuracy for ResNet and EfficientNet**. Click a bar to inspect its evidence, then open the paper at Table 2.
3. Ask **What ImageNet error did the ResNet ensemble report?** The parser proposes 3.57%. Its evidence uses a different sentence structure, so the verifier requires a human decision. Check the source before accepting or rejecting it. The decision and note are saved with the run.

## Architecture

```mermaid
flowchart LR
    UI[Browser] --> API[FastAPI]
    API --> P[Planner]
    P --> A[Search action]
    A -->|A2A message/send| L[Librarian]
    L -->|MCP find_papers| R[BM25 and FAISS]
    R --> S[Local notes or arXiv]
    L --> C[Reflect on coverage]
    C -->|One retry| A
    C --> E[Extract benchmarks]
    E -->|Optional| M[Pydantic AI and vLLM]
    M --> V[Verify citations]
    E --> V
    V --> H[Human review]
    V --> T[Langfuse scores]
    H --> D[SQL history and Redis memory]
    D --> P
```

| Component | Implementation and design choice |
| --- | --- |
| [LangGraph workflow](folio/graph.py) | A bounded ReAct loop chooses a search action, observes retrieved evidence and revises a weak query once. The planner logs actions, terms and coverage. |
| [Discovery](folio/protocols.py) | The planner sends a JSON-RPC A2A message to a separate librarian agent. Its MCP client calls a typed FastMCP tool. ASGI and in-memory transports allow single-process use. |
| [Hybrid retrieval](folio/search.py) | Reciprocal rank fusion combines BM25+ matches and FAISS inner products. The offline encoder uses character TF-IDF and PyTorch SVD. Cached MiniLM embeddings are optional. |
| [Structured extraction](folio/extraction.py) | The baseline handles explicit metric statements. With a local model enabled, Pydantic AI requests JSON Schema output. A service or validation failure is visible in the research log and falls back to the parser. |
| [Guardrails](folio/extraction.py) | An independent parser checks a complete source sentence against the model, dataset, value and metric. Unsupported candidates stay outside the summary pending review. |
| [Persistence](folio/store.py) | SQLAlchemy stores versioned runs. Updates test the previous version to prevent conflicting reviews. Redis caches parent context for 24 hours. SQL remains available during a cache outage. |

## Data and citations

**Local library** uses [curated evidence notes](folio/library.py) with direct links to arXiv PDF pages. Quotes in local results reproduce those notes. They are transcriptions of reported metrics, with original descriptions written for this project. The sources include [BERT](https://arxiv.org/abs/1810.04805), [the Transformer](https://arxiv.org/abs/1706.03762), [ResNet](https://arxiv.org/abs/1512.03385), [EfficientNet](https://arxiv.org/pdf/1905.11946#page=6), [DETR](https://arxiv.org/pdf/2005.12872#page=9), [ViT](https://arxiv.org/pdf/2010.11929#page=6), [RAG](https://arxiv.org/pdf/2005.11401#page=8) and [QLoRA](https://arxiv.org/pdf/2305.14314#page=10).

**Live arXiv** sends search terms, including follow-up context, to arXiv. The tool retrieves up to eight abstracts per search, spaces outbound requests and ranks the results locally. It does not parse arbitrary PDF tables. Many abstracts contain no explicit metric. A run can therefore return relevant papers with no supported scores.

A successful citation check establishes a match to the retrieved text. Check experimental setup, versions, data splits and uncertainty before comparing papers. A reviewer can accept a proposal that the automatic check could not resolve. That decision remains visible.

## Optional services

### Benchmark extraction with QLoRA

The [bundled adapter](training/adapter/) adds 1,081,344 trained parameters to Qwen2.5-0.5B-Instruct. Both runs used greedy decoding on an NVIDIA GTX 1650. The seven held-out inputs consist of four single results, one combined passage and two abstentions.

| Raw output check | Base | QLoRA |
| --- | ---: | ---: |
| Valid result schema | 0/7 | 7/7 |
| Evidence present for positive inputs and absent for negatives | 0/7 | 6/7 |
| Exact result list, including quotes | 0/7 | 6/7 |

The base frequently wrapped arrays in Markdown and missed the required JSON object. The adapter missed a passage with two benchmarks. Folio now retries individual sentences after an empty multi-result response and supplements missing, verifiable rows with the local parser. These measurements are from raw model responses, before retries or parser assistance. This small synthetic evaluation cannot establish general accuracy on scientific papers.

Inspect [base predictions](docs/evaluation/baseline.json), [adapter predictions](docs/evaluation/evaluation.json) and [the training record](docs/evaluation/run.json).

### Configuration

- **PostgreSQL and Redis.** Choose a strong URL-safe `POSTGRES_PASSWORD` in `.env` and run `docker compose up --build`. Only the app port is published on loopback. Use `docker compose down` to stop. The named PostgreSQL volume keeps history. For host processes set `DATABASE_URL` and `REDIS_URL` explicitly.
- **Local QLoRA.** Follow the [training and evaluation guide](training/README.md). It covers NF4 training, held-out metrics, a Transformers development server and vLLM serving with paged attention. Configure `FOLIO_MODEL_URL=http://127.0.0.1:8001/v1` in the app environment. A containerized app needs an endpoint reachable from its network. The server receives paper passages, never review notes.
- **Sentence embeddings.** Install `sentence-transformers`, cache a compatible model and set `FOLIO_EMBEDDINGS` to its local path or cached identifier. Loading runs on CPU with remote code disabled.
- **Langfuse.** Configure `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` for your deployment. The optional integration records a binary `citation-supported` score per proposal and logs IDs and verifier reasons. It omits the user's query, source text and review notes from the score payload.
- **Separate agents.** Inspect the [A2A card](http://127.0.0.1:8000/agent/.well-known/agent-card.json). Start a separate worker with `python -m uvicorn folio.protocols:agent --port 8081`, set its `FOLIO_CARD_URL` to its own URL, and set `FOLIO_A2A_URL=http://127.0.0.1:8081/` on the planner. For a standalone MCP stdio service, configure the client to run `python -m folio.protocols` from the project root.

## API and privacy

The browser creates a random UUID and sends it as `X-Session-ID`. It functions as a bearer secret. Anyone with the UUID can access the corresponding history. Losing the UUID removes access from the browser. Delete individual runs from history. This app is for local use. Add authentication, TLS and request limits before sharing it across a network. The standalone agent route is unauthenticated.

```powershell
$headers = @{"X-Session-ID" = [guid]::NewGuid().ToString()}
$body = @{query = "BERT on SQuAD"; source = "local"} | ConvertTo-Json
$run = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/runs -Headers $headers -ContentType application/json -Body $body
$run.claims | Format-Table model,dataset,metric,value,status
```

## Verify

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m folio.evaluate
.\.venv\Scripts\ruff.exe check folio tests
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe tests/browser_smoke.py
```

The last command expects the default server to be running. [GitHub Actions](.github/workflows/checks.yml) runs the API suite against SQLite and against isolated PostgreSQL and Redis services. The test model endpoint simulates the HTTP response. Evaluate actual adapters with the commands in the training guide.

### Local retrieval evaluation

[`python -m folio.evaluate`](folio/evaluate.py) checks 13 hand-written questions against the eight bundled papers. Using the default encoder and parser, the local run passed all 13 cases. The expected paper ranked first for each of the 11 in-library questions, giving a mean reciprocal rank of 1.0. The remaining two cases check that an unrelated topic and a mismatched model and dataset produce no approved scores. The test also checks the ResNet ensemble review flag. These results describe the bundled examples only. They do not measure accuracy on new papers or the trained model.
