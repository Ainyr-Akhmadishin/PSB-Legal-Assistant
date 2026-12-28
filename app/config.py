import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "standard/deepseek-v4.1-flash-1017")

EMB_MODEL = os.getenv("EMB_MODEL", "intfloat/multilingual-e5-large")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "test_collection")

TOP_K = 8
MIN_TERM_OVERLAP = 1
MIN_VECTOR_SCORE = 0.79

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
