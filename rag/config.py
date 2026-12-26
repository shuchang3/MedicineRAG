
import os
from pathlib import Path

from dotenv import load_dotenv

# 定位项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env", interpolate=False)

POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "127.0.0.1"),
    "port": int(os.getenv("POSTGRES_PORT", "5433")),
    "dbname": os.getenv("POSTGRES_DB", "medical_rag"),
    "user": os.getenv("POSTGRES_USER", "rag_admin"),
    "password": os.getenv("POSTGRES_PASSWORD"),
    "connect_timeout": 5,
}

EMBEDDING_MODEL_PATH = Path(
    os.getenv(
        "EMBEDDING_MODEL_PATH",
        str(Path.home() / "projects/medical-ai/models/bge-m3"),
    )
).expanduser()

EMBEDDING_DIM = 1024
MODEL_CPU_THREADS = 4
MODEL_BATCH_SIZE = 4
MODEL_MAX_LENGTH = 512

CHUNK_SIZE = 384
CHUNK_OVERLAP = 64

# 更换模型权重或编码方式后必须更新版本
MODEL_REVISION = os.getenv(
    "EMBEDDING_REVISION", "bge-m3-local-v1"
)

INDEX_VERSION = (
    f"{MODEL_REVISION}:fp32:normalized:"
    f"max{MODEL_MAX_LENGTH}:"
    f"chunk{CHUNK_SIZE}:overlap{CHUNK_OVERLAP}:v1"
)
# ==========================
# M4: RAG Generation
# ==========================

RAG_ENABLED = os.getenv("RAG_ENABLED", "0") == "1"

RAG_METHOD = os.getenv("RAG_METHOD", "hybrid")
RAG_TOP_K = 5
RAG_RERANK_N = 5

RAG_CONTEXT_MAX_CHARS = 3000

DEEPSEEK_MODEL = os.getenv(
    "DEEPSEEK_MODEL", "deepseek-flash"
)

DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    "https://api.deepseek.com"
)

RAG_ALLOW_FREE_TEXT = (
    os.getenv("RAG_ALLOW_FREE_TEXT", "0") == "1"
)
