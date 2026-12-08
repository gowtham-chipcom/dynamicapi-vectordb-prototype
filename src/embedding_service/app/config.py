from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INTENTS_PATH = BASE_DIR / "data" / "intents.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_PATH = BASE_DIR / "models" / "bge-small-en-v1.5"
VECTOR_SIZE = 384

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "credit_union_intents"
DEFAULT_DOMAIN = "CREDIT_UNION_ELIGIBILITY"
DEFAULT_TOP_K = 5
