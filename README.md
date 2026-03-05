# Cyber Ireland 2022 — Agentic Knowledge System

An autonomous intelligence system that transforms the **Cyber Ireland 2022 PDF Report** into dynamic, queryable knowledge. Goes beyond basic RAG by using a **ReAct agent** with specialized tools for semantic retrieval, table analysis, and mathematical computation.

---

## Architecture Overview

```
┌─────────────┐     ┌──────────────┐     ┌────────────────┐     ┌─────────────┐
│   PDF Doc   │────▶│ ETL Pipeline │────▶│   ChromaDB     │────▶│  ReAct Agent│
│ (39 pages)  │     │ PyMuPDF      │     │  Vector Store  │     │  (Gemini)   │
│             │     │ Text+Tables  │     │  77 chunks     │     │  2.5 Flash  │
└─────────────┘     └──────────────┘     └────────────────┘     └──────┬──────┘
                                                                       │
                                                              ┌────────┴────────┐
                                                              │ 4 Agent Tools   │
                                                              │ search_document │
                                                              │ search_tables   │
                                                              │ lookup_page     │
                                                              │ calculate       │
                                                              └────────┬────────┘
                                                                       │
                                                              ┌────────┴────────┐
                                                              │   FastAPI + UI  │
                                                              │  Web UI at /    │
                                                              │  API at /query  │
                                                              │  Docs at /docs  │
                                                              └─────────────────┘
```

### Components

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Extraction** | PyMuPDF (fitz) | Text via `get_text()` + tables via `find_tables()` with quality filtering |
| **Embeddings** | sentence-transformers (`all-MiniLM-L6-v2`) | Local embeddings — no API calls needed |
| **Vector Store** | ChromaDB (persistent, local) | Cosine similarity via HNSW with metadata filtering |
| **LLM** | Google Gemini 2.5 Flash (free tier) | Agent reasoning with native function calling |
| **Agent** | Custom ReAct loop | Plan → Act → Observe → Answer with full tracing |
| **API + UI** | FastAPI | Web UI at `/`, JSON API at `/query`, Swagger at `/docs` |

---

## Architecture Justification

### Why PyMuPDF for both text AND tables?
PyMuPDF's `find_tables()` API extracts structured table data (rows/columns as DataFrames) directly, while `get_text()` handles narrative text. Using a single library avoids dependency conflicts and gives consistent page numbering. Tables are quality-filtered (NaN ratio < 60%, ≥2 meaningful columns) to remove chart artifacts.

### Why a custom ReAct agent (not LangChain/LlamaIndex)?
- **Transparency**: Every reasoning step is traced and logged — no black-box orchestration
- **Debuggability**: Easy to see exactly why the agent made each decision
- **Lightweight**: No heavyweight framework dependencies, faster startup
- **Control**: Tool descriptions and system prompts are tuned for this specific report

### Why Gemini 2.5 Flash?
- **Free tier**: Available via Google AI Studio at no cost
- **Native function calling**: The model outputs structured tool calls (JSON), not fragile text-parsed "ACTION:" strings
- **Strong reasoning**: Handles multi-step retrieval and math delegation reliably

### Why separate `search_document` and `search_tables` tools?
Tables contain **authoritative, precise numbers** (e.g., 7,351 employment from Table 4.2), while narrative text often has rounded approximations. The agent is instructed to always search tables first for numerical queries, preventing hallucination from summary text.

### Why a `calculate` tool?
LLMs hallucinate math. A CAGR calculation, percentage comparison, or growth rate must be computed deterministically. The agent is instructed to *always* delegate math to this tool — never compute in-head.

---

## Setup & Execution

### Prerequisites
- Python 3.10–3.13 (Python 3.14 has compatibility issues with ChromaDB)
- Free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd patronus
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your Gemini API key:
# GEMINI_API_KEY=your_key_here
```

### 3. Place the PDF

Download the Cyber Ireland 2022 report PDF and place it in the `data/` folder:

```
data/State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf
```

### 4. Run ETL Pipeline

Extracts text + tables from the PDF, chunks them, and loads into ChromaDB:

```bash
python -m etl.pipeline
```

Expected output:
```
ETL PIPELINE - Cyber Ireland 2022 Report
--- Step 1: Extraction ---
[ETL] Extracted text from 39 pages
[ETL] Extracted 24 tables (PyMuPDF find_tables, quality-filtered)
--- Step 2: Chunking ---
[CHUNK] Created 77 chunks (53 text, 24 table)
--- Step 3: Loading into ChromaDB ---
[LOAD] Stored 77 chunks in ChromaDB
PIPELINE COMPLETE - 77 chunks in vector store
```

### 5. Run Evaluation Tests

Execute all 3 "Moments of Truth" test queries:

```bash
python run_tests.py
```

Outputs:
- Full reasoning traces to stdout
- `logs/traces.json` — structured JSON with every agent step

### 6. Start the Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Then:
- **Web UI**: http://localhost:8000 — type your question in a text box
- **Swagger UI**: http://localhost:8000/docs — interactive API docs
- **JSON API**: `POST /query` with `{"query": "your question"}`

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the total number of jobs reported?"}'
```

---

## Project Structure

```
patronus/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment template
├── .gitignore
├── data/
│   └── *.pdf                    # Source PDF (place here or project root)
├── etl/
│   ├── __init__.py
│   ├── extract.py               # PyMuPDF text + table extraction with quality filtering
│   ├── chunk.py                 # Overlapping text chunks + table-as-chunk with metadata
│   ├── load.py                  # Embedding + ChromaDB storage
│   └── pipeline.py              # Orchestrates extract → chunk → load
├── agent/
│   ├── __init__.py
│   ├── tools.py                 # 4 tools: search_document, search_tables, calculate, lookup_page
│   ├── prompts.py               # System prompt with data hierarchy rules
│   └── agent.py                 # ReAct loop with Gemini native function calling + retry logic
├── api/
│   ├── __init__.py
│   └── main.py                  # FastAPI app: Web UI at /, API at /query, health at /health
├── logs/
│   └── traces.json              # Execution traces from test runs
└── run_tests.py                 # Runs all 3 evaluation queries with trace saving
```

---

## Evaluation: Moments of Truth

### Test Results

| Test | Query | Agent Answer | Correct? |
|------|-------|-------------|----------|
| **1. Verification** | "Total number of jobs reported?" | **7,351** — Table 4.2, page 19 | ✅ |
| **2. Data Synthesis** | "Pure-Play firms: South-West vs National Average" | South-West **~25.16%** vs National **33%** | ✅ |
| **3. Forecasting** | "CAGR to hit 2030 job target?" | **~10.0%** (7,351→17,333 over 9 years) | ✅ |

### How Each Test Works

| Test | Agent Strategy |
|------|---------------|
| **1. Verification** | `search_tables("total number of jobs")` → finds Table 4.2 (page 19) with exact 7,351 → cites page number |
| **2. Data Synthesis** | `search_tables("Pure-Play firms South-West")` → finds regional breakdown (page 15) → `calculate("(37+3)/((37+92)+(3+27))*100")` for South-West % → compares to national 33% (page 19) |
| **3. Forecasting** | `search_tables("employment 2021 2030 projection")` → finds page 27 projection table → `calculate("((17333/7351)**(1/9)-1)*100")` → 10.0% CAGR |

### Key Design Decision: Tables-First Strategy

The PDF contains **two types of employment data** that can confuse a naive RAG system:
- **Summary text** (overview pages): rounded numbers like "employment increasing from 6,000 to 12,000"
- **Authoritative tables** (Table 4.2, page 19): precise figure **7,351**

The agent's system prompt enforces a **data hierarchy**: tables > detailed text > summary text. For any numerical query, the agent always calls `search_tables` first, ensuring it gets precise data, not rounded approximations.

---

## Limitations & Production Scaling

### Current Limitations
1. **Single PDF**: Designed for one document. Multi-doc would need collection-per-document routing.
2. **Table parsing**: PyMuPDF handles most tables well, but heavily merged cells or image-based tables may lose structure. Production could add a vision-based extraction step.
3. **Embedding model**: `all-MiniLM-L6-v2` is lightweight (384-dim). Production could use `bge-large` or Cohere embeddings for better retrieval.
4. **Rate limits**: Gemini free tier has daily quotas. Production would use a paid tier or self-hosted model.
5. **No re-ranking**: Results ranked by cosine similarity only. A cross-encoder re-ranker would improve precision.

### Production Scaling Path
- **Hybrid search**: Combine vector search with BM25 keyword search for better recall
- **Re-ranking**: Cross-encoder re-ranking stage after initial retrieval
- **Streaming**: WebSocket streaming for real-time reasoning display
- **Observability**: OpenTelemetry traces with Langfuse or Phoenix
- **Evaluation**: Integrate Patronus AI or RAGAS for automated answer quality scoring
- **Caching**: Cache frequent query embeddings and results
- **Multi-document**: Per-document collections with an intelligent routing layer
