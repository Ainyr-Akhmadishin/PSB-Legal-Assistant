from app.indexing.index import scroll_chunks
from app.search.bm25 import build_bm25, question_terms, search_lexical, words
from app.search.vector import search_vector
from app.search.fusion import fuse

TOP_K = 8
MIN_TERM_OVERLAP = 1
MIN_VECTOR_SCORE = 0.75


def find_chunks(question: str):
    chunks = scroll_chunks()

    if not chunks:
        return []

    model = build_bm25(chunks)

    lexical = []
    for i, score in search_lexical(model, question):
        lexical.append({
            "id": chunks[i]["id"],
            "score": score
        })

    semantic = search_vector(question, limit=60)

    fused = fuse(lexical, semantic)

    by_id = {chunk["id"]: chunk for chunk in chunks}
    vector_scores = {item["id"]: item["score"] for item in semantic}

    found = []
    for item in fused[:TOP_K]:
        chunk = by_id.get(item["id"])

        if chunk is None:
            continue

        found.append({
            "id": item["id"],
            "score": item["score"],
            "vector_score": vector_scores.get(item["id"], 0.0),
            "text": chunk["text"],
            "document_name": chunk["document"],
            "path_name": chunk["path"],
            "clause_name": chunk["clause"],
        })

    return found


def has_answer(question: str, found: list[dict]) -> bool:
    if not found:
        return False

    terms = question_terms(question)

    overlap = 0
    for item in found:
        text = item["document_name"] + " " + item["clause_name"] + " " + item["text"]
        common = terms.intersection(set(words(text)))
        if len(common) > overlap:
            overlap = len(common)

    max_vec = max(item["vector_score"] for item in found)

    if overlap < MIN_TERM_OVERLAP and max_vec < MIN_VECTOR_SCORE:
        return False

    return True