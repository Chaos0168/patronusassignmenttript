"""
Test Runner - Execute the 3 evaluation queries and save full execution traces.

Runs each "Moment of Truth" test query, logs the agent's full reasoning trace,
and saves results to:
  - logs/traces.json      — structured JSON with every agent step (tool calls, results, reasoning)
  - logs/evaluation.log   — human-readable log of the full evaluation run
"""

import json
import sys
import os
import io
from pathlib import Path
from datetime import datetime, timezone
from contextlib import redirect_stdout

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from agent.agent import run_agent


TEST_QUERIES = [
    {
        "id": "test_1_verification",
        "name": "Test 1: The Verification Challenge",
        "query": "What is the total number of jobs reported, and where exactly is this stated?",
        "expected_behavior": (
            "The system must retrieve the correct integer AND return the exact page number "
            "and a verifiable citation from the document."
        ),
    },
    {
        "id": "test_2_data_synthesis",
        "name": "Test 2: The Data Synthesis Challenge",
        "query": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average.",
        "expected_behavior": (
            "The system must navigate regional tables, extract correct comparative metrics, "
            "and synthesize a mathematically accurate response."
        ),
    },
    {
        "id": "test_3_forecasting",
        "name": "Test 3: The Forecasting Challenge",
        "query": "Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?",
        "expected_behavior": (
            "The system must find the historical baseline and future target, recognize the "
            "need for a mathematical operation, and execute the CAGR calculation using a tool."
        ),
    },
]


def analyze_trace(trace: list[dict]) -> dict:
    """Analyze a trace to extract key metrics about the agent's behavior."""
    tools_used = []
    pages_cited = set()
    calculations_made = []
    search_queries = []
    chunks_retrieved_total = 0

    for step in trace:
        if step["type"] == "action":
            tools_used.append({
                "tool": step["tool"],
                "args": step.get("args", {}),
            })
            if step["tool"] in ("search_document", "search_tables"):
                search_queries.append(step["args"].get("query", ""))
            if step["tool"] == "calculate":
                calculations_made.append(step["args"].get("expression", ""))
        elif step["type"] == "observation":
            if step.get("chunks_retrieved"):
                chunks_retrieved_total += len(step["chunks_retrieved"])
                for chunk in step["chunks_retrieved"]:
                    if chunk.get("page"):
                        pages_cited.add(chunk["page"])

    return {
        "tools_used_count": len(tools_used),
        "tools_used": tools_used,
        "unique_tools": list(set(t["tool"] for t in tools_used)),
        "search_queries": search_queries,
        "calculations_made": calculations_made,
        "pages_referenced": sorted(pages_cited),
        "chunks_retrieved_total": chunks_retrieved_total,
    }


def run_all_tests(verbose: bool = True, delay_between: int = 5) -> list[dict]:
    """Run all 3 test queries and return results with analysis."""
    import time
    results = []

    header = f"""
{'='*70}
AGENTIC KNOWLEDGE SYSTEM - EVALUATION RUN
{'='*70}
Timestamp : {datetime.now(timezone.utc).isoformat()}
Model     : gemini-2.5-flash
Agent     : Custom ReAct with native function calling
Embedding : all-MiniLM-L6-v2 (local)
VectorDB  : ChromaDB (persistent, cosine similarity)
{'='*70}
"""
    print(header)

    for i, test in enumerate(TEST_QUERIES):
        print(f"\n{'─'*70}")
        print(f"📝 {test['name']}")
        print(f"   Query   : {test['query']}")
        print(f"   Expected: {test['expected_behavior']}")
        print(f"{'─'*70}")

        # Capture verbose output for the log file
        verbose_buffer = io.StringIO()
        
        # Run with verbose to both stdout and capture
        result = run_agent(query=test["query"], verbose=verbose)
        
        # Analyze the trace
        analysis = analyze_trace(result["trace"])
        result["trace_analysis"] = analysis
        
        result["test_id"] = test["id"]
        result["test_name"] = test["name"]
        result["expected_behavior"] = test["expected_behavior"]
        results.append(result)

        print(f"\n{'─'*70}")
        print(f"✅ DONE | {test['name']}")
        print(f"   Duration   : {result['duration_seconds']}s")
        print(f"   Iterations : {result['iterations']}")
        print(f"   Tools used : {', '.join(analysis['unique_tools'])}")
        print(f"   Searches   : {len(analysis['search_queries'])}")
        print(f"   Calculations: {len(analysis['calculations_made'])}")
        print(f"   Pages cited : {analysis['pages_referenced']}")
        print(f"   Chunks found: {analysis['chunks_retrieved_total']}")
        print(f"{'─'*70}")

        # Wait between tests to avoid rate limits
        if i < len(TEST_QUERIES) - 1:
            wait = delay_between
            print(f"\n⏳ Waiting {wait}s before next test (rate limit buffer)...")
            time.sleep(wait)

    return results


def save_results(results: list[dict], output_dir: str = None):
    """Save test results to JSON and a human-readable log."""
    if output_dir is None:
        output_dir = str(Path(__file__).parent / "logs")

    os.makedirs(output_dir, exist_ok=True)

    # --- 1. JSON traces (full detail) ---
    json_path = os.path.join(output_dir, "traces.json")
    output = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "system_config": {
            "model": "gemini-2.5-flash",
            "embedding_model": "all-MiniLM-L6-v2",
            "vector_store": "ChromaDB (cosine, HNSW)",
            "agent_type": "ReAct with native function calling",
            "temperature": 0.1,
            "max_iterations": 10,
        },
        "total_tests": len(results),
        "results": results,
    }
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n📁 JSON traces saved to {json_path}")

    # --- 2. Human-readable log ---
    log_path = os.path.join(output_dir, "evaluation.log")
    with open(log_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("AGENTIC KNOWLEDGE SYSTEM - EVALUATION LOG\n")
        f.write(f"Run at: {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"Model: gemini-2.5-flash | Embeddings: all-MiniLM-L6-v2 | VectorDB: ChromaDB\n")
        f.write("=" * 70 + "\n\n")

        for r in results:
            f.write("─" * 70 + "\n")
            f.write(f"TEST: {r['test_name']}\n")
            f.write(f"QUERY: {r['query']}\n")
            f.write(f"EXPECTED: {r['expected_behavior']}\n")
            f.write("─" * 70 + "\n\n")

            # Write full trace
            f.write("AGENT TRACE:\n")
            for step in r["trace"]:
                step_type = step["type"].upper()
                ts = step.get("timestamp", "")

                if step_type == "QUERY":
                    f.write(f"  [{ts}] QUERY: {step['content']}\n\n")
                elif step_type == "THINK":
                    f.write(f"  [{ts}] THINK:\n")
                    for line in step["content"].split("\n"):
                        f.write(f"    {line}\n")
                    f.write("\n")
                elif step_type == "ACTION":
                    args_str = json.dumps(step.get("args", {}))
                    f.write(f"  [{ts}] ACTION: {step['tool']}({args_str})\n\n")
                elif step_type == "OBSERVATION":
                    f.write(f"  [{ts}] OBSERVATION from {step['tool']}:\n")
                    # Write chunks summary if available
                    if step.get("chunks_retrieved"):
                        for chunk in step["chunks_retrieved"]:
                            f.write(f"    - Page {chunk['page']} ({chunk['type']}) score={chunk.get('score', 'N/A')}\n")
                            f.write(f"      {chunk['preview'][:150]}\n")
                    else:
                        # For calculate or other tools, show content
                        content = step.get("content", "")
                        try:
                            parsed = json.loads(content)
                            f.write(f"    Result: {json.dumps(parsed, indent=4)}\n")
                        except (json.JSONDecodeError, TypeError):
                            for line in content[:500].split("\n"):
                                f.write(f"    {line}\n")
                    f.write("\n")
                elif step_type == "ANSWER":
                    f.write(f"  [{ts}] FINAL ANSWER:\n")
                    for line in step["content"].split("\n"):
                        f.write(f"    {line}\n")
                    f.write("\n")
                elif step_type == "ERROR":
                    f.write(f"  [{ts}] ERROR: {step['content']}\n\n")

            # Analysis summary
            analysis = r.get("trace_analysis", {})
            f.write("TRACE ANALYSIS:\n")
            f.write(f"  Iterations      : {r['iterations']}\n")
            f.write(f"  Duration        : {r['duration_seconds']}s\n")
            f.write(f"  Tools used      : {', '.join(analysis.get('unique_tools', []))}\n")
            f.write(f"  Search queries  : {analysis.get('search_queries', [])}\n")
            f.write(f"  Calculations    : {analysis.get('calculations_made', [])}\n")
            f.write(f"  Pages referenced: {analysis.get('pages_referenced', [])}\n")
            f.write(f"  Total chunks    : {analysis.get('chunks_retrieved_total', 0)}\n")

            f.write(f"\nFINAL ANSWER:\n  {r['answer']}\n")
            f.write("\n" + "=" * 70 + "\n\n")

        # Overall summary
        f.write("\n" + "=" * 70 + "\n")
        f.write("OVERALL SUMMARY\n")
        f.write("=" * 70 + "\n")
        for r in results:
            f.write(f"  {r['test_name']} — {r['duration_seconds']}s, {r['iterations']} iterations\n")
        f.write("=" * 70 + "\n")

    print(f"📁 Evaluation log saved to {log_path}")
    return json_path, log_path


if __name__ == "__main__":
    # Check for API key
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key or api_key == "your_gemini_api_key_here":
        print("❌ ERROR: GEMINI_API_KEY not set in .env file")
        print("   Get a free key from https://aistudio.google.com/apikey")
        print("   Then add it to .env: GEMINI_API_KEY=your_key_here")
        sys.exit(1)

    results = run_all_tests(verbose=True, delay_between=10)
    save_results(results)

    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    for r in results:
        analysis = r.get("trace_analysis", {})
        print(f"✅ {r['test_name']}")
        print(f"   Answer   : {r['answer'][:200]}")
        print(f"   Duration : {r['duration_seconds']}s | Iterations: {r['iterations']}")
        print(f"   Tools    : {', '.join(analysis.get('unique_tools', []))}")
        print(f"   Searches : {analysis.get('search_queries', [])}")
        print(f"   Math     : {analysis.get('calculations_made', [])}")
        print(f"   Pages    : {analysis.get('pages_referenced', [])}")
        print()
    print("=" * 70)
    print(f"\nOutputs:")
    print(f"  logs/traces.json    — Full structured traces (JSON)")
    print(f"  logs/evaluation.log — Human-readable evaluation log")
    print("=" * 70)
