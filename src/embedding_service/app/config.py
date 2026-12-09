from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INTENTS_PATH = BASE_DIR / "data" / "intents.json"

# Dense embeddings
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_PATH = BASE_DIR / "models" / "bge-small-en-v1.5"
VECTOR_SIZE = 384
DENSE_VECTOR_NAME = "dense"

# Sparse embeddings
SPARSE_VECTOR_NAME = "sparse"
SPARSE_MODEL_NAME = "Qdrant/bm25"

# Qdrant
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "credit_union_intents"

DEFAULT_DOMAIN = "CREDIT_UNION_ELIGIBILITY"

# Search
DEFAULT_TOP_K = 5
DENSE_PREFETCH_LIMIT = 20
SPARSE_PREFETCH_LIMIT = 20