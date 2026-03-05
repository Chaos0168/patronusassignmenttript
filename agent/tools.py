"""
Agent Tools - the capabilities the agent can invoke.

Tools:
  1. search_document  - semantic search over all chunks (text + tables)
  2. search_tables    - filtered search over only table chunks
  3. calculate        - safe math evaluation (compensates for LLM math weakness)
  4. lookup_page      - retrieve all content from a specific page
"""

import math
import os
import re
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import warnings
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
from sentence_transformers import SentenceTransformer
from etl.load import get_model_and_collection, EMBEDDING_MODEL

# Module-level cache
_model = None
_collection = None


def _ensure_loaded():
    global _model, _collection
    if _model is None or _collection is None:
        _model, _collection = get_model_and_collection()


def search_document(query: str, top_k: int = 12) -> list[dict]:
    """
    Semantic search over the entire document (text + tables).
    Returns top_k most relevant chunks with page numbers and content.
    """
    _ensure_loaded()
    query_embedding = _model.encode([query], normalize_embeddings=True)[0].tolist()

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for i in range(len(results["ids"][0])):
        output.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "chunk_type": results["metadatas"][0][i]["chunk_type"],
            "relevance_score": round(1 - results["distances"][0][i], 4),
        })
    return output


def search_tables(query: str, top_k: int = 10) -> list[dict]:
    """
    Semantic search filtered to only table chunks.
    Tables contain the AUTHORITATIVE numerical data. Best for finding
    specific data points, percentages, and regional statistics.
    """
    _ensure_loaded()
    query_embedding = _model.encode([query], normalize_embeddings=True)[0].tolist()

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"chunk_type": "table"},
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for i in range(len(results["ids"][0])):
        output.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "page_number": results["metadatas"][0][i]["page_number"],
            "chunk_type": "table",
            "relevance_score": round(1 - results["distances"][0][i], 4),
        })
    return output


def lookup_page(page_number: int) -> list[dict]:
    """
    Retrieve ALL chunks from a specific page number.
    Useful for verifying citations and getting full page context.
    """
    _ensure_loaded()

    results = _collection.get(
        where={"page_number": page_number},
        include=["documents", "metadatas"],
    )

    output = []
    for i in range(len(results["ids"])):
        output.append({
            "chunk_id": results["ids"][i],
            "text": results["documents"][i],
            "page_number": results["metadatas"][i]["page_number"],
            "chunk_type": results["metadatas"][i]["chunk_type"],
        })
    return output


def calculate(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression.
    Supports: +, -, *, /, **, (), sqrt, log, pow, round, abs, etc.

    Examples:
      calculate("(17000 / 6000) ** (1/8) - 1")  -> CAGR calculation
      calculate("25.5 - 18.3")                   -> simple subtraction
      calculate("round(0.1389 * 100, 2)")         -> percentage formatting
    """
    # Whitelist of allowed names for safe eval
    allowed_names = {
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "pow": pow,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pi": math.pi,
        "e": math.e,
    }

    # Sanitize: only allow digits, operators, parens, dots, and whitelisted names
    sanitized = expression.strip()

    # Block dangerous patterns
    dangerous = ["import", "exec", "eval", "open", "os.", "sys.", "__", "lambda"]
    for d in dangerous:
        if d in sanitized.lower():
            return {"error": f"Blocked dangerous pattern: {d}", "expression": expression}

    try:
        result = eval(sanitized, {"__builtins__": {}}, allowed_names)
        return {
            "expression": expression,
            "result": result,
            "formatted": str(round(result, 6)) if isinstance(result, float) else str(result),
        }
    except Exception as ex:
        return {
            "expression": expression,
            "error": str(ex),
        }


# Tool registry for the agent
TOOLS = {
    "search_document": {
        "function": search_document,
        "description": "Semantic search over the entire Cyber Ireland 2022 document (text and tables). Use this to find specific facts, figures, statements, and their page locations. Input: a search query string.",
        "parameters": {"query": "str", "top_k": "int (optional, default 8)"},
    },
    "search_tables": {
        "function": search_tables,
        "description": "Semantic search filtered to only TABLE data from the document. Use this when you need specific numbers, percentages, regional data, or comparative statistics from tables. Input: a search query string.",
        "parameters": {"query": "str", "top_k": "int (optional, default 6)"},
    },
    "lookup_page": {
        "function": lookup_page,
        "description": "Retrieve ALL content from a specific page number. Use this to verify a citation or get full context around a finding. Input: page number (integer).",
        "parameters": {"page_number": "int"},
    },
    "calculate": {
        "function": calculate,
        "description": "Safely evaluate a mathematical expression. Use this for ANY calculation — CAGR, percentages, comparisons, growth rates, etc. LLMs are bad at math, so ALWAYS use this tool for numerical computations. Input: a math expression string (e.g., '((17000/6000)**(1/8) - 1) * 100').",
        "parameters": {"expression": "str"},
    },
}
