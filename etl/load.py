"""
Load module - embed chunks and store in ChromaDB.

Uses sentence-transformers (all-MiniLM-L6-v2) for local embeddings.
ChromaDB stores vectors + metadata for filtered retrieval.
"""

import os
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "0"
import warnings
warnings.filterwarnings("ignore", message=".*unauthenticated.*")
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
import logging
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path


CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", str(Path(__file__).parent.parent / "chroma_db"))
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME = "cyber_ireland_2022"


def get_embedding_model():
    """Load the sentence-transformer model."""
    print(f"[LOAD] Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    return model


def load_chunks_to_chroma(chunks: list[dict], force_reload: bool = False) -> chromadb.Collection:
    """Embed and store chunks in ChromaDB."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    # Delete existing collection if force reload
    if force_reload:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"[LOAD] Deleted existing collection: {COLLECTION_NAME}")
        except Exception:
            pass

    # Check if collection already exists and has data
    try:
        collection = client.get_collection(COLLECTION_NAME)
        if collection.count() > 0 and not force_reload:
            print(f"[LOAD] Collection already exists with {collection.count()} chunks. Skipping reload.")
            return collection
    except Exception:
        pass

    # Create collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed all chunks
    model = get_embedding_model()
    texts = [c["text"] for c in chunks]
    print(f"[LOAD] Embedding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    # Prepare for ChromaDB
    ids = [c["id"] for c in chunks]
    metadatas = []
    for c in chunks:
        metadatas.append({
            "page_number": c["page_number"],
            "chunk_type": c["chunk_type"],
            "source": c["metadata"].get("source", "unknown"),
        })

    # Add in batches (ChromaDB has batch size limits)
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=[e.tolist() for e in embeddings[i:end]],
            documents=texts[i:end],
            metadatas=metadatas[i:end],
        )

    print(f"[LOAD] Stored {collection.count()} chunks in ChromaDB at {CHROMA_PERSIST_DIR}")
    return collection


def get_collection() -> chromadb.Collection:
    """Get the existing ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return client.get_collection(COLLECTION_NAME)


def get_model_and_collection():
    """Get both the embedding model and collection (for query time)."""
    model = SentenceTransformer(EMBEDDING_MODEL)
    collection = get_collection()
    return model, collection
