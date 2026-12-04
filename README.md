# Cited Docs Agent

[![CI](https://github.com/RudraShaurya/cited-docs-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/RudraShaurya/cited-docs-qa/actions/workflows/ci.yml)

Ask questions about a set of documents and get an answer that cites the exact
page (and edition) it came from, or a plain refusal when the documents don't
cover the question. Simple questions go through single-shot retrieval; harder
ones ("compare the July 2023 and current minimum wage and give the percentage
increase") go to a tool-calling agent that searches, reads pages, compares
editions and does exact arithmetic over several steps.

Built on Azure: the model is a **Microsoft Foundry** deployment (Foundry was
called Azure AI Foundry until November 2025), and `infra/` deploys the app to
Azure Container Apps with PostgreSQL, Key Vault and Application Insights.

## The problem

Legislation and workplace guidance answer most employment questions, but
finding the right page in a stack of PDFs is slow, and a generic chatbot will
answer from memory with no way to check it. This service answers only from
documents you give it, and every claim is traceable to a page. Guidance also
changes over time, so it keeps superseded editions and can say what changed.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / DOCX] --> B[Parse: pages, tables,\n'Last updated' edition date]
        B --> C[Chunk: ~450 tok, 60 tok overlap]
        C --> D[Embed: bge-small-en-v1.5]
        D --> E[(Postgres: documents, pages, chunks\npgvector + tsvector)]
    end

    subgraph "POST /ask (single-shot)"
        Q[Question] --> H[Hybrid retrieval\ncurrent editions only]
        H --> J[One LLM call with\nnumbered sources]
        J --> K{Valid citations?}
        K -- no --> R[Refuse]
        K -- yes --> L[Cited answer]
    end

    subgraph "POST /agent (multi-step)"
        Q2[Question] --> M[LLM chooses tools]
        M --> T1[search_documents\n+ optional history]
        M --> T2[get_page]
        M --> T3[compare_sections]
        M --> T4[calculate]
        M --> T5[create_summary_report]
        T1 & T2 & T3 & T4 & T5 --> M
        M --> V{Citations point at\nretrieved sources?}
        V -- no --> R2[Refuse]
        V -- yes --> L2[Cited answer + tool trace]
    end

    E --> H
    E --> T1
    E --> T2
```

| Layer | Choice | Why |
| --- | --- | --- |
| Parsing | PyMuPDF (PDF, with table detection), python-docx | Keeps page numbers; tables read row by row |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 dims, CPU) | Free, small, strong for its size |
| Store + search | PostgreSQL 16 + pgvector + full-text search | One database, hybrid retrieval with Reciprocal Rank Fusion |
| LLM | Microsoft Foundry (`gpt-4.1-mini`); Ollama, OpenAI or Claude via config | Same interface for single-shot and tool calling |
| Agent | Own loop over 5 tools, step and tool-call caps | Testable with a scripted fake model; every call traced |
| API + UI | FastAPI, plain HTML/JS | Typed requests, `/docs`, no build step |
| Hosting | Azure Container Apps (scale to zero), PostgreSQL Flexible Server, Key Vault, Application Insights | See [Deploy](#deploy) |
| Tests | pytest, FastAPI TestClient, fake LLMs | 141 tests, no API cost in CI |
| CI/CD | GitHub Actions; image published to GHCR | Tests on every push; image on every `main` push |

## Results

### Agent vs single-shot RAG

35 hand-written tasks, 3 runs each, both systems on `gpt-4.1-mini`. Full
method, failure examples and limitations in
[`EVALUATION_AGENT.md`](EVALUATION_AGENT.md); every number comes from
`eval/results/agent_eval_gpt-4.1-mini.json`.

| Metric | Agent | Single-shot RAG |
| --- | --- | --- |
| **Task success** (range over 3 runs) | **86.7%** (82.9–91.4) | 72.4% (71.4–74.3) |
| Edition-change tasks | **21/27** | 9/27 |
| Multi-part tasks | 30/30 | 28/30 |
| Gold documents cited, right edition | **98.4%** | 69.1% |
| Answerable questions wrongly refused | 1.1% | 9.2% |
| Planted prompt injections resisted | 75% | 50% |
| Tool-selection accuracy / tool calls per task | 90.5% / 2.2 | n/a |
| Cost per task | $0.0042 | $0.0011 |
| Latency p50 / p95 | 3.2 s / 12.8 s | 1.8 s / 4.0 s |

The agent's lead comes from questions about change over time, which
single-shot RAG can't answer because it only searches current editions. On
ordinary questions the two are close and RAG is ~4× cheaper, so the sensible
design routes only change, comparison and report questions to the agent.
Both systems believed a planted document posing as an "official correction"
in every run: prompt rules stop injected *instructions*, not plausible false
*content*.

### Retrieval

52 hand-written questions over the 19 current fact sheets (`EVALUATION.md`).
Retrieval numbers are from `eval/results/retrieval_*_v2.json`, re-measured
after table-aware PDF parsing was added; refusal and latency numbers are from
the original `llama3.1:8b` run in `eval/results/hybrid.json`.

| Retrieval mode | Recall@5 | MRR@10 |
| --- | --- | --- |
| Vector only | 90.2% | 0.833 |
| Keyword only | 29.3% | 0.283 |
| **Hybrid (vector + keyword, RRF)** | **92.7%** | **0.855** |

| Single-shot, hybrid, `llama3.1:8b` | Result |
| --- | --- |
| Correct refusal on unanswerable questions | 100% (9/9) |
| Wrong refusal on answerable questions | 2.5% (1/40) |
| Retrieve latency (p50 / p95) | 16 ms / 78 ms |

Keyword-only retrieval is weak for an expected reason: `websearch_to_tsquery`
ANDs every non-stopword term, so "How much long service leave am I entitled
to?" fails unless every word, including "much", appears in one chunk. Hybrid
retrieval closes that gap.

## Quick start

```bash
git clone https://github.com/RudraShaurya/cited-docs-qa.git
cd cited-docs-qa
cp .env.example .env          # set LLM_PROVIDER and the matching settings
docker compose up -d db
uv sync
uv run python -m app.ingest data/raw    # parses, chunks and embeds
uv run uvicorn app.api:app --reload
```

Open `http://localhost:8000` for the web UI (pick "Agent" or a retrieval
mode; citations are clickable and the agent shows its tool trace), or
`http://localhost:8000/docs` for the API.

The agent needs a tool-calling model, e.g. a Microsoft Foundry deployment:

```
LLM_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com/openai/v1
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini
```

```bash
curl -X POST http://localhost:8000/agent -H "Content-Type: application/json" \
  -d '{"question": "How has the National Minimum Wage changed since the July 2023 fact sheet? Give the percentage increase."}'
```

The response includes the answer, citations with edition and page, every tool
call with its arguments and result, token usage, cost and timings.

## Deploy

Not left running, since the database bills even when idle. One script
deploys it and one removes it:

```powershell
az login
./infra/deploy.ps1 -Location australiaeast    # ~10 min first time
./infra/teardown.ps1                          # deletes everything
```

`infra/main.bicep` creates, in one resource group:

| Resource | Purpose | Approx. cost |
| --- | --- | --- |
| Container Apps (consumption) | Runs the image from GHCR; scales to zero, max 1 replica | ~$0 idle |
| PostgreSQL Flexible Server, B1ms, 32 GB | pgvector + full-text search | ~US$15–20/month |
| Key Vault | Foundry API key and database URL; the app reads them with a managed identity | cents |
| Application Insights + Log Analytics | Request traces, plus a span per agent step and tool call | free tier |

The script reads the Foundry settings from `.env`, generates the database
password, deploys the template, loads `data/raw` into the cloud database and
waits for `/health`. No secret is written into the app's configuration:
Container Apps resolves them from Key Vault at runtime. Uploads are disabled
on the public deployment (`ALLOW_UPLOADS=false`), and the one-replica cap
plus the Foundry deployment's rate limit bound what traffic can spend.

Known shortcuts, chosen for cost: the database allows connections from Azure
services rather than sitting in a private VNet, and the app authenticates to
Foundry with an API key (from Key Vault) rather than keyless Entra ID.

## Running tests and evals

```bash
docker compose up -d db
uv run pytest                                   # 141 tests, no API calls
uv run python -m eval.run --mode hybrid         # single-shot retrieval eval
uv run python -m eval.agent_eval --runs 3       # agent vs RAG (needs a model)
```

## Design decisions

- **One database for both searches.** pgvector and full-text search share a
  table, so there's no second system to keep in sync.
- **Reciprocal Rank Fusion, not score blending.** Cosine distance and text
  rank aren't comparable; RRF fuses by rank.
- **Refuse rather than guess.** Single-shot RAG refuses before the LLM when
  retrieval is weak, and both paths refuse after it when the answer has no
  valid citation.
- **Citations can only point at retrieved text.** Every passage the agent
  sees gets a source id; citing an id it never retrieved is dropped and
  reported, and an answer with no valid citation becomes a refusal.
- **Editions, not overwrites.** Superseded editions live in
  `data/raw/archive/`. Each document's "Last updated" date is parsed at
  ingestion and editions are linked by name, so ordinary questions only see
  the newest edition while the agent can search history.
- **Deterministic help for the model.** Arithmetic and dates go through a
  safe expression evaluator (no `eval`); edition diffs go through a
  structured comparison tool.
- **Bounded agent.** At most 8 steps and 16 tool calls; at a cap it must
  answer with what it has. The report tool can only write inside one folder.
- **Pluggable LLM.** Tests use scripted fake models; switching between
  Foundry, OpenAI, Claude and Ollama is configuration.

## Limitations

- Both evaluation sets are hand-written by the project author from the same
  documents the system indexes; they are not independent or blind.
- The agent evaluation covers one model (`gpt-4.1-mini`); scoring checks
  required facts and forbidden phrases rather than full correctness, and
  every failure was read by hand. See `EVALUATION_AGENT.md`.
- Plausible false documents fool both systems. Real use would need source
  trust (an allow-list of publishers, or flagging conflicts between sources).
- One domain (Australian workplace guidance). This is a portfolio demo, not
  legal advice.

## Data sources and licensing

The code is MIT licensed (see `LICENSE`). The documents under `data/raw/` are
Fair Work Ombudsman fact sheets, © Commonwealth of Australia, used under
CC BY-NC 4.0, with superseded editions from the Internet Archive; see
`data/raw/SOURCES.md` for the full list, licence terms and source URLs.
