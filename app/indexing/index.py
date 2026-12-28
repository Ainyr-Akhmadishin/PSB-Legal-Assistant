import hashlib
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from app.config import DOCUMENTS_DIR, QDRANT_COLLECTION, QDRANT_URL
from app.indexing.store import build_index


client = QdrantClient(url=QDRANT_URL)


def ensure_collection(dim: int) -> None:
    if client.collection_exists(QDRANT_COLLECTION):
        return

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.DOT),
    )


def get_points(chunks: list[dict], vectors: list[list[float]]) -> list[PointStruct]:
    if len(chunks) != len(vectors):
        raise ValueError(f"чанков {len(chunks)}, векторов {len(vectors)}")

    points = []

    for i, vector in enumerate(vectors):
        data = chunks[i]
        document_name = data.get("document", "unknown")
        path_name = data.get("path", "unknown")
        clause_name = data.get("clause", "unknown")
        text = data.get("text", "unknown")

        point = PointStruct(
            id=int(hashlib.sha256((document_name + str(i)).encode()).hexdigest()[:16], 16),
            vector=vector,
            payload= {
                "text": text,
                "document_name": document_name,
                "path_name": path_name, 
                "clause_name": clause_name
            }
        )
        points.append(point)
    return points


def save_to_vdb(root: Path = DOCUMENTS_DIR) -> int:
    root = Path(root)
    
    if not root.is_dir():
        raise NotADirectoryError(root)

    chunks, vectors = build_index(root)
    if not chunks:
        return 0

    ensure_collection(len(vectors[0]))

    client.upsert(
        collection_name=QDRANT_COLLECTION,
        wait=True,
        points=get_points(chunks, vectors),
    )

    return len(chunks)


def scroll_chunks() -> list[dict]:
    if not client.collection_exists(QDRANT_COLLECTION):
        return []

    chunks = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            data = point.payload
            chunks.append({
                "id": point.id,
                "text": data.get("text", ""),
                "document": data.get("document_name", ""),
                "path": data.get("path_name", ""),
                "clause": data.get("clause_name", ""),
            })

        if offset is None:
            break

    return chunks
