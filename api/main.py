"""
FastAPI Application - Agentic Knowledge System for Cyber Ireland 2022 report.

Exposes:
  GET  /       - Simple web UI with text input for querying
  POST /query  - Submit a natural language query (JSON or plain text)
  GET  /health - Health check
"""

import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from agent.agent import run_agent

app = FastAPI(
    title="Cyber Ireland 2022 - Agentic Knowledge System",
    description=(
        "An autonomous intelligence system that transforms the Cyber Ireland 2022 "
        "report into dynamic, queryable knowledge using a ReAct agent with semantic "
        "retrieval, table parsing, and mathematical computation tools."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Simple Web UI ───────────────────────────────────────────────────────────

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Cyber Ireland 2022 - Knowledge Agent</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
           background: #0f172a; color: #e2e8f0; min-height: 100vh;
           display: flex; flex-direction: column; align-items: center; padding: 2rem; }
    h1 { font-size: 1.8rem; margin-bottom: 0.3rem; color: #38bdf8; }
    .subtitle { color: #94a3b8; margin-bottom: 2rem; font-size: 0.95rem; }
    .container { width: 100%; max-width: 750px; }
    .input-group { display: flex; gap: 0.5rem; margin-bottom: 1.5rem; }
    input[type="text"] { flex: 1; padding: 0.8rem 1rem; border-radius: 8px;
      border: 1px solid #334155; background: #1e293b; color: #f1f5f9;
      font-size: 1rem; outline: none; transition: border-color 0.2s; }
    input[type="text"]:focus { border-color: #38bdf8; }
    button { padding: 0.8rem 1.5rem; border-radius: 8px; border: none;
      background: #0ea5e9; color: white; font-size: 1rem; font-weight: 600;
      cursor: pointer; transition: background 0.2s; white-space: nowrap; }
    button:hover { background: #0284c7; }
    button:disabled { background: #475569; cursor: not-allowed; }
    .answer-box { background: #1e293b; border: 1px solid #334155; border-radius: 10px;
      padding: 1.5rem; white-space: pre-wrap; line-height: 1.6; min-height: 60px;
      display: none; }
    .answer-box.visible { display: block; }
    .meta { margin-top: 0.8rem; font-size: 0.8rem; color: #64748b; }
    .spinner { display: inline-block; width: 18px; height: 18px;
      border: 2.5px solid #475569; border-top-color: #38bdf8;
      border-radius: 50%; animation: spin 0.7s linear infinite;
      vertical-align: middle; margin-right: 8px; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .examples { margin-bottom: 1.5rem; }
    .examples span { display: inline-block; background: #1e293b; border: 1px solid #334155;
      border-radius: 6px; padding: 0.35rem 0.7rem; margin: 0.2rem;
      font-size: 0.85rem; cursor: pointer; transition: border-color 0.2s; }
    .examples span:hover { border-color: #38bdf8; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Cyber Ireland 2022 Knowledge Agent</h1>
    <p class="subtitle">Ask any question about the Cyber Ireland 2022 report</p>

    <div class="examples">
      <span onclick="setQ(this)">How many cybersecurity jobs were reported?</span>
      <span onclick="setQ(this)">Compare Pure-Play firms in Cork vs National Average</span>
      <span onclick="setQ(this)">What is the CAGR needed to reach 17,000 jobs by 2030?</span>
    </div>

    <div class="input-group">
      <input type="text" id="q" placeholder="Type your question here..." autofocus
             onkeydown="if(event.key==='Enter') ask()">
      <button id="btn" onclick="ask()">Ask</button>
    </div>

    <div class="answer-box" id="ans"></div>
    <div class="meta" id="meta"></div>
  </div>

  <script>
    function setQ(el) { document.getElementById('q').value = el.textContent; }

    async function ask() {
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      const btn = document.getElementById('btn');
      const ans = document.getElementById('ans');
      const meta = document.getElementById('meta');
      btn.disabled = true;
      btn.textContent = 'Thinking...';
      ans.className = 'answer-box visible';
      ans.innerHTML = '<span class="spinner"></span> Agent is reasoning...';
      meta.textContent = '';

      try {
        const res = await fetch('/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: q })
        });
        const data = await res.json();
        if (!res.ok) { ans.textContent = 'Error: ' + (data.detail || res.statusText); return; }
        ans.textContent = data.answer;
        meta.textContent = `Model: ${data.model} | Iterations: ${data.iterations} | Time: ${data.duration_seconds.toFixed(1)}s`;
      } catch (e) {
        ans.textContent = 'Request failed: ' + e.message;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Ask';
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the simple query UI."""
    return HTML_PAGE


class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language query about the Cyber Ireland 2022 report")
    verbose: bool = Field(default=False, description="Enable verbose logging to stdout")


class TraceStep(BaseModel):
    step: int
    type: str
    content: Optional[str] = None
    tool: Optional[str] = None
    args: Optional[dict] = None
    timestamp: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    trace: list[dict]
    iterations: int
    duration_seconds: float
    model: str
    timestamp: str


@app.get("/health")
def health():
    return {"status": "ok", "service": "cyber-ireland-agent"}


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):
    """
    Submit a query to the autonomous agent.

    The agent will:
    1. Analyze the query
    2. Plan retrieval and computation steps
    3. Execute tools (search, table lookup, math)
    4. Synthesize and return an answer with citations

    The full reasoning trace is included in the response.
    """
    try:
        result = run_agent(
            query=request.query,
            verbose=request.verbose,
        )
        return QueryResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
