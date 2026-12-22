import os
from pathlib import Path

APP_TITLE = "MedBrief RAG — Governed Clinical Context & Discharge Simplifier"
APP_VERSION = "2.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = BASE_DIR / "public"
# ChromaDB persistent storage directory
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "data" / "chroma_db")))

# LLM configuration (Groq via LangChain)
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
LLM_MODEL = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Hugging Face embedding model (multilingual by default)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_MODEL = os.getenv("HF_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
ENABLE_HF_EMBEDDINGS = os.getenv("ENABLE_HF_EMBEDDINGS", "true").lower() in {"1", "true", "yes"}

# Chunking & retrieval configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
TOP_K = int(os.getenv("TOP_K", "4"))
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "8"))
RRF_K = int(os.getenv("RRF_K", "60"))
MIN_SIMILARITY_THRESHOLD = float(os.getenv("MIN_SIMILARITY_THRESHOLD", "0.22"))

# Full-document care plan budget (characters)
MAX_CARE_PLAN_CHARS = int(os.getenv("MAX_CARE_PLAN_CHARS", "24000"))

# Safety & hardening limits
ENABLE_LLM_GUARDRAIL = os.getenv("ENABLE_LLM_GUARDRAIL", "true").lower() in {"1", "true", "yes"}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_FETCH_BYTES = int(os.getenv("MAX_FETCH_BYTES", str(3 * 1024 * 1024)))
FETCH_TIMEOUT_SEC = int(os.getenv("FETCH_TIMEOUT_SEC", "15"))
MAX_URL_CHUNKS_TEXT = int(os.getenv("MAX_URL_CHUNKS_TEXT", "120000"))

NOT_FOUND_MESSAGE = (
    "I could not find this information in the provided clinical document. "
    "Please check with your doctor."
)
