from app.config import QDRANT_COLLECTION
from app.indexing.embeddings import embed_query
from app.indexing.index import client

def search_vector(question: str, limit: int = 60):

    vector_question = embed_query(question)

    result = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=vector_question,
        limit = limit,
        with_payload=True

    )

    found = []

    for point in result.points:
        data = point.payload

        found.append({
            "id": point.id,
            "score": point.score,
            "text": data.get("text", ""),
            "document_name": data.get("document_name", ""),
            "path_name": data.get("path_name", ""),
            "clause_name": data.get("clause_name", "")
        })

    return found