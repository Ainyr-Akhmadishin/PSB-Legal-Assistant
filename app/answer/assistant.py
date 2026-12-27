import re
from difflib import SequenceMatcher

from app.answer.prompts import SYSTEM_PROMPT, build_user_prompt
from app.answer.llm import ask_llm
from app.config import MIN_TERM_OVERLAP, MIN_VECTOR_SCORE, TOP_K
from app.indexing.index import scroll_chunks
from app.search.bm25 import build_bm25, question_terms, search_lexical, words
from app.search.vector import search_vector
from app.search.fusion import fuse


def is_duplicate(text: str, seen: list[str]) -> bool:
    for other in seen:
        if SequenceMatcher(None, text, other).ratio() >= 0.9:
            return True
    return False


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
    seen_texts = []

    for item in fused:
        if len(found) >= TOP_K:
            break

        chunk = by_id.get(item["id"])

        if chunk is None:
            continue

        text = " ".join(chunk["text"].lower().split())

        if is_duplicate(text, seen_texts):
            continue

        seen_texts.append(text)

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

def replace_citations(text: str, sources: list[dict]) -> str:

    by_id = {item["id"]: item for item in sources}

    def repl(match):
        key = "S" + match.group(1)
        source = by_id.get(key)
        if source is None:
            return match.group(0)
        return f"«{source['document']}», п. {source['clause']}"

    return re.sub(r"\[\s*S\s*(\d+)\s*\]", repl, text, flags=re.I)


def answer(question: str, history: list[dict] | None = None) -> dict:
    history = history or []

    search_query = question
    previous = next((m["content"] for m in reversed(history)
                     if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
    if previous and len(question) < 120:
        search_query = previous + "\n" + question

    found = find_chunks(question=search_query)

    if not has_answer(question=search_query, found=found):
        return {
            "answer": "В документах ответа нет",
            "sources": []
        }

    sources = [{
        "id": f"S{i}",
        "document": item["document_name"],
        "clause": item["clause_name"],
        "text": item["text"],
    }
    for i, item in enumerate(found, start = 1)
    ]

    text = ask_llm(SYSTEM_PROMPT, build_user_prompt(question=question, found=found), history=history)
    text = replace_citations(text, sources)

    return {
        "answer": text,
        "sources": sources
    }




    