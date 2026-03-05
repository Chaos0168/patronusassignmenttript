"""
ETL Pipeline - Extract text and tables from the Cyber Ireland 2022 PDF.

Single-library strategy using PyMuPDF (fitz):
  1. page.get_text("text") for fast, accurate page-by-page text with page numbers
  2. page.find_tables() for structured table extraction preserving rows/columns
  3. pandas DataFrames for table normalization and quality filtering
"""

import fitz  # PyMuPDF
import pandas as pd
import json
import math
import os
import re
from pathlib import Path


def extract_text_by_page(pdf_path: str) -> list[dict]:
    """Extract raw text from each page using PyMuPDF, preserving page numbers."""
    pages = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page_number": page_num + 1,  # 1-indexed
                "text": text.strip(),
                "type": "text",
            })
    doc.close()
    return pages


def _is_quality_table(df: pd.DataFrame) -> bool:
    """
    Filter out low-quality tables (chart artifacts, mostly-NaN garbage).
    A quality table has:
      - At least 2 rows (header + 1 data row)
      - Less than 60% NaN values overall
      - At least 2 columns with meaningful data
    """
    if len(df) < 1:
        return False
    total_cells = df.shape[0] * df.shape[1]
    if total_cells == 0:
        return False
    nan_count = df.isna().sum().sum()
    nan_ratio = nan_count / total_cells
    if nan_ratio > 0.60:
        return False
    # At least 2 columns should have >40% non-NaN values
    non_null_cols = (df.notna().sum() / len(df) > 0.4).sum()
    if non_null_cols < 2:
        return False
    return True


def _clean_cell(val) -> str:
    """Clean a single cell value."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return str(val).strip().replace("\n", " ")


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a pandas DataFrame to a clean Markdown table string."""
    # Clean all headers
    headers = [_clean_cell(c) for c in df.columns]
    # If headers are generic (Col0, Col1...) try to use first row as header
    if all(re.match(r"^Col\d+$", h) for h in headers) and len(df) > 0:
        first_row = [_clean_cell(v) for v in df.iloc[0]]
        if any(first_row):
            headers = first_row
            df = df.iloc[1:].reset_index(drop=True)

    # Filter out empty/meaningless header columns
    keep_cols = [i for i, h in enumerate(headers) if h]
    if not keep_cols:
        keep_cols = list(range(len(headers)))
    headers = [headers[i] for i in keep_cols]
    df = df.iloc[:, keep_cols] if keep_cols else df

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for _, row in df.iterrows():
        cells = [_clean_cell(row.iloc[i]) if i < len(row) else "" for i in range(len(headers))]
        # Skip rows that are all empty
        if not any(cells):
            continue
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def extract_tables_by_page(pdf_path: str) -> list[dict]:
    """Extract tables from each page using PyMuPDF's find_tables(), preserving structure."""
    tables = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        try:
            tab_finder = page.find_tables()
        except Exception:
            continue

        for table_idx, table in enumerate(tab_finder.tables):
            try:
                df = table.to_pandas()
            except Exception:
                continue

            # Filter out garbage tables (chart artifacts, etc.)
            if not _is_quality_table(df):
                continue

            # Convert to clean Markdown format
            header = [_clean_cell(c) for c in df.columns]
            rows = []
            for _, row in df.iterrows():
                rows.append([_clean_cell(v) for v in row])

            table_text = _df_to_markdown(df)

            tables.append({
                "page_number": page_num + 1,
                "table_index": table_idx,
                "type": "table",
                "header": header,
                "rows": rows,
                "text": table_text,
            })

    doc.close()
    return tables


def extract_all(pdf_path: str) -> dict:
    """Run the full extraction pipeline."""
    print(f"[ETL] Extracting from: {pdf_path}")

    text_pages = extract_text_by_page(pdf_path)
    print(f"[ETL] Extracted text from {len(text_pages)} pages")

    tables = extract_tables_by_page(pdf_path)
    print(f"[ETL] Extracted {len(tables)} tables (PyMuPDF find_tables, quality-filtered)")

    return {
        "text_pages": text_pages,
        "tables": tables,
    }


if __name__ == "__main__":
    pdf_path = os.environ.get(
        "PDF_PATH",
        str(Path(__file__).parent.parent / "data" / "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"),
    )
    result = extract_all(pdf_path)

    # Save raw extraction for inspection
    output_path = Path(__file__).parent.parent / "data" / "extracted_raw.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[ETL] Saved raw extraction to {output_path}")
    print(f"[ETL] Sample text page 1: {result['text_pages'][0]['text'][:200]}...")
    if result["tables"]:
        print(f"[ETL] Sample table (page {result['tables'][0]['page_number']}):")
        print(result["tables"][0]["text"][:300])
