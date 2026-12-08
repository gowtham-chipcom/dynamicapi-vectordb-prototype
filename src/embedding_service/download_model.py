
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "bge-small-en-v1.5"

model = SentenceTransformer(MODEL_NAME, device="cpu")

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
model.save(str(MODEL_PATH))

print(f"Model saved successfully to: {MODEL_PATH}")
