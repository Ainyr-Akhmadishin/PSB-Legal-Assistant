from pathlib import Path
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", "; ", ", ", " "],
)

HEADINGS = [
    re.compile(r'^\s*(статья|ст\.|пункт|п\.|раздел|глава|часть|параграф|§|приложение|прил\.)\s*'
               r'[\dIVXLC]+(?:[.\-]\d+)*[.)]?(?:\s|$)', re.I),
    re.compile(r'^\s*(article|section|clause|part|chapter|annex|appendix)\s+'
               r'[\dIVXLC]+(?:[.\-]\d+)*[.)]?(?:\s|$)', re.I),
    re.compile(r'^\s*\d+[.)]\s+\S.*$'),
    re.compile(r'^\s*\d+(?:[.\-]\d+)+(?:[.)])?(?=\s|$)'),
    re.compile(r'^\s*(?:\(\d+(?:\.\d+)*\)|\d+\))(?=\s|$)'),
    re.compile(r'^\s*[IVXLC]+\.(?=\s|$)'),
    re.compile(r'^\s*[А-ЯA-Z]\.(?=\s|$)'),
]


def heading_of(line):
    for rx in HEADINGS:
        if m := rx.match(line):
            return m.group(0).strip(" .)")
    return None


def make_chunk(text: str):
    chunks, clause, buf = [], "общие положения", []

    def flush():
        if buf and (piece := "\n".join(buf).strip()):
            chunks.extend((clause, p) for p in splitter.split_text(piece))
        buf.clear()

    for line in text.splitlines():
        if (title := heading_of(line)):
            flush()
            clause = title
        buf.append(line)

    flush()
    return chunks


def load_docs(root: Path):
    if not root.exists():
        raise FileNotFoundError(root)

    chunks = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue

        documents = PyPDFLoader(str(path)).load()
        for document in documents:
            for clause, piece in make_chunk(document.page_content):
                chunks.append({
                    "document": path.stem,
                    "path": str(path),
                    "clause": clause,
                    "text": piece,
                })
    return chunks
