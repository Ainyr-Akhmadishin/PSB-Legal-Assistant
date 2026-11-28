from pathlib import Path

from app.embeddings import embed_chunks
from app.ingest import load_docs




def build_index(root: Path) -> tuple[list[dict], list[list[float]]]:
    chunks = load_docs(root)
    if not chunks:
        return [], []
    vectors = embed_chunks(chunks)
    return chunks, vectors


