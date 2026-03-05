"""
ReAct Agent - Autonomous reasoning loop using Google Gemini.

Architecture:
  - ReAct (Reason + Act) pattern
  - The LLM plans steps, invokes tools, observes results, and iterates
  - Full tracing of every step for observability
  - Uses Gemini's native function calling for reliable tool invocation
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from dotenv import load_dotenv

from agent.tools import TOOLS, search_document, search_tables, lookup_page, calculate
from agent.prompts import SYSTEM_PROMPT

load_dotenv()

# Gemini client
_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY not set. Get a free key from https://aistudio.google.com/apikey "
                "and put it in your .env file."
            )
        _client = genai.Client(api_key=api_key)
    return _client


# Define tools as Gemini function declarations
GEMINI_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_document",
            description="Semantic search over the entire Cyber Ireland 2022 document (text and tables). Returns relevant chunks with page numbers and content. Use this to find narrative context, qualitative analysis, and supporting statements. NOTE: Summary pages may contain ROUNDED numbers — always verify against search_tables for precise figures.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(type="STRING", description="The search query to find relevant content"),
                    "top_k": types.Schema(type="INTEGER", description="Number of results to return (default 12)"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_tables",
            description="Search ONLY the authoritative data tables from the document. Tables contain PRECISE, EXACT numbers (e.g., employment=7,351 not rounded 12,000). ALWAYS use this FIRST for any query involving numbers, employment, revenue, GVA, firms, regional data, projections, or growth rates. The projection table on page 27 has year-by-year employment and GVA from 2021-2030.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "query": types.Schema(type="STRING", description="The search query to find relevant table data"),
                    "top_k": types.Schema(type="INTEGER", description="Number of results to return (default 10)"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="lookup_page",
            description="Retrieve ALL content from a specific page number. Use this to verify a citation, get full context around a finding, or read the complete page.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "page_number": types.Schema(type="INTEGER", description="The page number to retrieve (1-indexed)"),
                },
                required=["page_number"],
            ),
        ),
        types.FunctionDeclaration(
            name="calculate",
            description="Safely evaluate a mathematical expression. ALWAYS use this for ANY calculation — CAGR, percentages, comparisons, growth rates, etc. Never compute math in your head. Examples: '((17000/6000)**(1/8) - 1) * 100' for CAGR, '25.5 - 18.3' for difference.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "expression": types.Schema(type="STRING", description="The math expression to evaluate"),
                },
                required=["expression"],
            ),
        ),
    ]
)


def _execute_tool(name: str, args: dict) -> str:
    """Execute a tool by name and return JSON result."""
    if name == "search_document":
        result = search_document(query=args["query"], top_k=args.get("top_k", 12))
    elif name == "search_tables":
        result = search_tables(query=args["query"], top_k=args.get("top_k", 10))
    elif name == "lookup_page":
        result = lookup_page(page_number=int(args["page_number"]))
    elif name == "calculate":
        result = calculate(expression=args["expression"])
    else:
        result = {"error": f"Unknown tool: {name}"}

    return json.dumps(result, indent=2, default=str)


def run_agent(query: str, max_iterations: int = 10, verbose: bool = True) -> dict:
    """
    Run the ReAct agent loop for a given query.

    Returns a dict with:
      - answer: the final text answer
      - trace: list of every step (think/act/observe)
      - total_tokens: approximate token usage
      - duration_seconds: wall-clock time
    """
    client = _get_client()
    start_time = time.time()

    trace = []
    trace.append({
        "step": 0,
        "type": "query",
        "content": query,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    if verbose:
        print(f"\n{'='*60}")
        print(f"🔍 QUERY: {query}")
        print(f"{'='*60}")

    # Build conversation history
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=query)],
        ),
    ]

    final_answer = None
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        if verbose:
            print(f"\n--- Iteration {iteration} ---")

        # Call Gemini with tools (with retry for rate limits)
        response = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=[GEMINI_TOOLS],
                        temperature=0.1,  # Low temperature for factual accuracy
                    ),
                )
                break  # Success
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    wait_time = 30 * (attempt + 1)
                    if verbose:
                        print(f"⏳ Rate limited, waiting {wait_time}s (attempt {attempt + 1}/3)...")
                    time.sleep(wait_time)
                    continue
                else:
                    trace.append({
                        "step": iteration,
                        "type": "error",
                        "content": f"Gemini API error: {err_str}",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                    if verbose:
                        print(f"❌ API Error: {e}")
                    break

        if response is None:
            trace.append({
                "step": iteration,
                "type": "error",
                "content": "Failed after 3 retries (rate limited)",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            if verbose:
                print("❌ Failed after all retries")
            break

        # Process response parts
        has_function_call = False
        text_parts = []
        function_call_parts = []

        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    has_function_call = True
                    function_call_parts.append(part)
                elif part.text:
                    text_parts.append(part.text)

        # Log any text (thinking) from the model
        if text_parts:
            thinking_text = "\n".join(text_parts)
            trace.append({
                "step": iteration,
                "type": "think",
                "content": thinking_text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            if verbose:
                print(f"💭 THINK: {thinking_text[:300]}...")

        if has_function_call:
            # Add the model's response (with function calls) to conversation
            contents.append(response.candidates[0].content)

            # Execute each function call
            function_response_parts = []
            for part in function_call_parts:
                fc = part.function_call
                tool_name = fc.name
                tool_args = dict(fc.args) if fc.args else {}

                trace.append({
                    "step": iteration,
                    "type": "action",
                    "tool": tool_name,
                    "args": tool_args,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

                if verbose:
                    print(f"🔧 ACTION: {tool_name}({json.dumps(tool_args)})")

                # Execute tool
                tool_result = _execute_tool(tool_name, tool_args)

                # Parse chunks for structured trace
                chunks_summary = []
                try:
                    parsed = json.loads(tool_result)
                    if isinstance(parsed, list):
                        for chunk in parsed:
                            chunks_summary.append({
                                "page": chunk.get("page_number"),
                                "type": chunk.get("chunk_type", "unknown"),
                                "score": chunk.get("relevance_score"),
                                "preview": (chunk.get("text", "")[:200] + "...") if len(chunk.get("text", "")) > 200 else chunk.get("text", ""),
                            })
                except (json.JSONDecodeError, TypeError):
                    pass

                trace.append({
                    "step": iteration,
                    "type": "observation",
                    "tool": tool_name,
                    "content": tool_result,  # Full result for complete traceability
                    "chunks_retrieved": chunks_summary if chunks_summary else None,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

                if verbose:
                    print(f"📋 OBSERVATION: {tool_result[:500]}...")

                function_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": tool_result},
                    )
                )

            # Add all function responses back to conversation
            contents.append(
                types.Content(
                    role="user",
                    parts=function_response_parts,
                )
            )
        else:
            # No function call — this is the final answer
            if text_parts:
                final_answer = "\n".join(text_parts)
            else:
                final_answer = "I was unable to generate a response."

            trace.append({
                "step": iteration,
                "type": "answer",
                "content": final_answer,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

            if verbose:
                print(f"\n✅ ANSWER:\n{final_answer}")
            break

    duration = round(time.time() - start_time, 2)

    if final_answer is None:
        final_answer = "Agent reached maximum iterations without producing a final answer."
        trace.append({
            "step": iteration + 1,
            "type": "timeout",
            "content": final_answer,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    result = {
        "query": query,
        "answer": final_answer,
        "trace": trace,
        "iterations": iteration,
        "duration_seconds": duration,
        "model": "gemini-2.5-flash",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if verbose:
        print(f"\n⏱️  Completed in {duration}s ({iteration} iterations)")

    return result
