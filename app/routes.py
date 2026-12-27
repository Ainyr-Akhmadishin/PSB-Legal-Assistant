
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.answer.assistant import answer
from app.indexing.index import save_to_vdb

class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"

router = APIRouter()

@router.post('/chat')
def chat(request: ChatRequest) -> dict:
    return answer(request.question, request.history)

@router.post('/upload')
def upload(files: list[UploadFile] = File(...)):
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for file in files:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail=f"{file.filename}: только PDF")

        path = DOCUMENTS_DIR / Path(file.filename).name
        path.write_bytes(file.file.read())
        saved.append(path.name)

    chunks = save_to_vdb()

    return {"files": saved, "chunks": chunks}