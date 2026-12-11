# Cognify — Hallucination Confidence Labeler

A compliance-grade RAG system that **detects when an AI makes things up**. It retrieves evidence from your documents, verifies every generated claim with an NLI entailment model, and labels each answer **Certain**, **Uncertain**, or **Needs Verification** — with a full audit trail.

Built for the *Responsible Enterprise AI* theme (TCS Tech Day @ D J Sanghvi College of Engineering).

---

## Features

- **Hybrid retrieval** — dense embeddings (ChromaDB) + BM25 sparse search, fused with Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Claim-level verification** — each sentence is checked against its cited source passage using `cross-encoder/nli-deberta-v3-small` (entailment / neutral / contradiction).
- **Paraphrase stability** — optional rephrasing check to catch claims that only pass by luck.
- **Trust gate** — thresholded decision over faithfulness, citation precision, edition-conflict risk, and grounding rate.
- **Edition conflict detection** — flags when multiple editions of the same section disagree.
- **BRD compliance** — maps Business Requirement Document statements to regulatory sections and grades alignment.
- **Audit reports** — every decision is logged and retrievable as JSON.
- **Graceful fallback** — if no LLM API key is configured, the app still runs using extractive synthesis.
- **Single-page UI** — live gauges, scorecard bars, claim matrix, dark/light themes, drag-and-drop ingestion.

---

## Architecture

```
Ingestion → Hybrid RAG → Claim Extraction → NLI Verification → Trust Gate → Confidence Label → Audit Report
```

```
User query
   │
   ├─ Dense retrieval (Chroma / all-MiniLM-L6-v2)
   ├─ Sparse retrieval (BM25)
   │        └─ RRF fusion → cross-encoder rerank
   │
   ├─ LLM generation (Groq)  ── or ──  extractive fallback
   ├─ Parse claims + [PUB · EDITION · §SECTION] citations
   ├─ NLI entailment + paraphrase stability per claim
   ├─ Edition-conflict analysis
   ├─ Trust gate + RAGAS-style scorecard
   └─ Audit report (session JSON)
```

---

## Project Structure

```
CognifyAI/
├── app/
│   ├── __init__.py            # Package metadata
│   ├── config.py              # Env loading, paths, model names
│   ├── main.py                # FastAPI app + API routes
│   ├── ingestion.py           # Parsing, chunking, embedding, upsert
│   ├── rag_pipeline.py        # Dense+BM25 retrieval, rerank, generation
│   ├── hallucination_detector.py  # NLI entailment + stability
│   ├── confidence_labeler.py  # Certain / Uncertain / Needs Verification
│   ├── trust_gate.py          # Scorecard, gating, audit report
│   ├── brd_engine.py          # BRD → section mapping & scoring
│   ├── sample_data.py         # Benchmark scenarios
│   └── web/
│       └── index.html         # Single-page UI
├── data/                      # Runtime (gitignored)
│   ├── chroma_db/             # Persistent vector store
│   └── uploads/               # Uploaded source documents
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd CognifyAI

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
# Windows:
copy .env.example .env
# macOS / Linux:
cp .env.example .env
# Then edit .env and add your GROQ_API_KEY

# 5. Run
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000**.

> The first run downloads the embedding, reranker, and NLI models (a few hundred MB). They are cached afterwards.
>
> No API key? The pipeline still works — generation falls back to extractive synthesis from retrieved passages.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GROQ_API_KEY` | No | — | Groq API key. Without it, extractive fallback is used. |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq chat model ID. |
| `GROQ_BASE_URL` | No | `https://api.groq.com/openai/v1` | OpenAI-compatible base URL. |
| `CHROMA_PERSIST_DIR` | No | `./data/chroma_db` | Vector store location. |
| `DATA_DIR` | No | `./data` | Base directory for runtime data. |
| `UPLOADS_DIR` | No | `./data/uploads` | Uploaded source documents. |

Backward compatibility: `GROK_API_KEY`, `GROK_MODEL`, and `GROK_BASE_URL` are still accepted if the `GROQ_*` variables are unset.

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the UI. |
| `GET` | `/health` | Health check. |
| `GET` | `/samples` | Benchmark Q&A scenarios. |
| `POST` | `/check` | Label a Q&A pair against source text. |
| `POST` | `/ingest` | Upload and index a PDF / DOCX / TXT. |
| `POST` | `/query` | Full RAG + verification + trust-gate pipeline. |
| `GET` | `/report/{session_id}` | Retrieve the audit report JSON. |
| `POST` | `/brd/validate` | Validate a BRD against the corpus. |
| `GET` | `/editions/conflicts` | List detected edition conflicts. |
| `GET` | `/corpus/stats` | Corpus statistics. |

### Example: check a Q&A pair

```bash
curl -X POST http://localhost:8000/check \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Who invented Python?",
    "answer": "Guido van Rossum invented Python.",
    "source_text": "Python is a high-level programming language created by Guido van Rossum and first released in 1991."
  }'
```

### Example: query the knowledge base

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Who created Python and who manages it?"}'
```

---

## Reliability Labels

| Label | Meaning | Typical signal |
|---|---|---|
| **Certain** | Strongly grounded in source evidence. | High entailment, low perplexity, no contradictions. |
| **Uncertain** | Partially supported, or mixes grounded and contradicted claims. | Medium faithfulness or mixed evidence. |
| **Needs Verification** | Unsupported, contradictory, or missing evidence. | Contradiction with source or no grounding. |

The trust gate uses these signals:

- **Faithfulness** — share of claims entailed by their source.
- **Citation precision** — share of claims citing a real retrieved passage.
- **Context relevance** — retrieved chunks free of edition conflicts.
- **Paraphrase stability** — claims survive rephrasing.
- **Edition-conflict risk** — claimed sections with multiple editions.
- **Source grounding rate** — lexical + numeric overlap between claim and source.

---

## Notes & Limitations

- The in-memory report store (`_reports`) is per-process; use Redis/DB for multi-worker deployments.
- The paraphrase model is optional and may be slow; failures degrade gracefully to `null` stability.
- The app calls Groq only when `GROQ_API_KEY` is set. All other processing is local.
- Default runtime data lives under `data/`, which is gitignored.

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| Embeddings | `sentence-transformers` · `all-MiniLM-L6-v2` |
| Sparse retrieval | `rank-bm25` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| NLI | `cross-encoder/nli-deberta-v3-small` |
| Vector store | ChromaDB (persistent, local) |
| LLM | Groq (OpenAI-compatible SDK) |
| Parsing | `pdfplumber`, `python-docx` |
| Frontend | Vanilla HTML / CSS / JS |
