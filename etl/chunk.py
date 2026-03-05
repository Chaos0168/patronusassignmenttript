"""
Chunking module - splits extracted text into overlapping chunks with metadata.

Strategy:
  - Text pages: Split into ~500 token chunks with 100 token overlap
  - Tables: Each table is its own chunk (already structured, don't split)
  - Every chunk carries page_number and chunk_type metadata for filtered retrieval
"""

import re
from typing import Optional


def split_text_into_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """Split text into overlapping chunks by approximate word count."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - chunk_overlap
        if start >= len(words):
            break
    return chunks


def create_chunks(text_pages: list[dict], tables: list[dict]) -> list[dict]:
    """
    Create chunks from extracted text pages and tables.
    Returns a list of chunk dicts with keys:
      - id: unique chunk identifier
      - text: the chunk content
      - page_number: source page (1-indexed)
      - chunk_type: 'text' or 'table'
      - metadata: dict with additional info
    """
    chunks = []
    chunk_id = 0

    # Process text pages
    for page in text_pages:
        page_chunks = split_text_into_chunks(page["text"])
        for i, chunk_text in enumerate(page_chunks):
            # Add page context prefix for better retrieval
            prefixed_text = f"[Page {page['page_number']}] {chunk_text}"
            chunks.append({
                "id": f"text_p{page['page_number']}_{i}",
                "text": prefixed_text,
                "page_number": page["page_number"],
                "chunk_type": "text",
                "metadata": {
                    "source": "text",
                    "page_number": page["page_number"],
                    "chunk_index": i,
                    "total_chunks_in_page": len(page_chunks),
                },
            })
            chunk_id += 1

    # Process tables — each table is a single chunk with rich context
    for table in tables:
        header_cols = table.get("header", [])
        header_summary = ", ".join(h for h in header_cols if h and h != "")[:200]
        table_text = (
            f"[AUTHORITATIVE DATA TABLE on page {table['page_number']}] "
            f"Columns: {header_summary}\n"
            f"{table['text']}"
        )
        chunks.append({
            "id": f"table_p{table['page_number']}_{table.get('table_index', 0)}",
            "text": table_text,
            "page_number": table["page_number"],
            "chunk_type": "table",
            "metadata": {
                "source": "table",
                "page_number": table["page_number"],
                "table_index": table.get("table_index", 0),
                "header": header_cols,
            },
        })
        chunk_id += 1

    print(f"[CHUNK] Created {len(chunks)} chunks ({sum(1 for c in chunks if c['chunk_type'] == 'text')} text, {sum(1 for c in chunks if c['chunk_type'] == 'table')} table)")
    return chunks
