"""
Run the full ETL pipeline: Extract → Chunk → Load into ChromaDB.
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from etl.extract import extract_all
from etl.chunk import create_chunks
from etl.load import load_chunks_to_chroma


def run_pipeline(pdf_path: str = None, force_reload: bool = True):
    """Execute the complete ETL pipeline."""
    if pdf_path is None:
        pdf_path = os.environ.get(
            "PDF_PATH",
            str(Path(__file__).parent.parent / "data" / "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"),
        )

    print("=" * 60)
    print("ETL PIPELINE - Cyber Ireland 2022 Report")
    print("=" * 60)

    # Step 1: Extract
    print("\n--- Step 1: Extraction ---")
    raw = extract_all(pdf_path)

    # Step 2: Chunk
    print("\n--- Step 2: Chunking ---")
    chunks = create_chunks(raw["text_pages"], raw["tables"])

    # Step 3: Load
    print("\n--- Step 3: Loading into ChromaDB ---")
    collection = load_chunks_to_chroma(chunks, force_reload=force_reload)

    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE - {collection.count()} chunks in vector store")
    print("=" * 60)

    return collection


if __name__ == "__main__":
    run_pipeline()
