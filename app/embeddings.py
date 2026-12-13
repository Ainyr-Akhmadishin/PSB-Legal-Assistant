import os
from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.ingest import load_docs



EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-large")

model = SentenceTransformer(EMB_MODEL)


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    texts = [f"passage: {c['document']}\n{c['clause']}\n{c['text']}" for c in chunks]
    return model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()


def embed_query(question: str) -> list[float]:
    vector = model.encode(
        [f'query: {question}'],
        normalize_embeddings = True,
    )
    return vector[0].tolist()