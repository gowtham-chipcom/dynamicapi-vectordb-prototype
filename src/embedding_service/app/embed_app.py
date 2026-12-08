from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import MODEL_NAME, MODEL_PATH, VECTOR_SIZE


class EmbeddingService:
    """Generates normalized embeddings using the configured local SentenceTransformer model."""

    MODEL_NAME = MODEL_NAME
    DIMENSIONS = VECTOR_SIZE

    def __init__(self, model_path: Path | None = None):
        resolved_path = Path(model_path) if model_path is not None else MODEL_PATH
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Embedding model directory not found at '{resolved_path}'. "
                "Run download_model.py to download the model locally."
            )

        try:
            self.model = SentenceTransformer(str(resolved_path), device="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self.MODEL_NAME}' from '{resolved_path}': {exc}"
            ) from exc

        print("Local BGE model loaded successfully.")

    def generate_document_embeddings(self, documents: list[str]) -> np.ndarray:
        """Generate normalized document embeddings for a list of intent documents."""
        if not documents:
            raise ValueError("Cannot generate embeddings for an empty document list.")

        try:
            embeddings = self.model.encode(
                documents,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to generate document embeddings: {exc}") from exc

        if embeddings.ndim != 2 or embeddings.shape[1] != self.DIMENSIONS:
            raise ValueError(
                f"Unexpected document embedding shape {embeddings.shape}; "
                f"expected (*, {self.DIMENSIONS})."
            )
        return embeddings

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate a normalized embedding vector for a single search query."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        try:
            embedding = self.model.encode(
                query,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to generate query embedding: {exc}") from exc

        if embedding.ndim != 1 or embedding.shape[0] != self.DIMENSIONS:
            raise ValueError(
                f"Unexpected query embedding shape {embedding.shape}; "
                f"expected ({self.DIMENSIONS},)."
            )
        return embedding


if __name__ == "__main__":
    service = EmbeddingService()

    documents = [
        "Retrieve customer details using customer ID",
        "Get all orders placed by a customer",
        "Track the current delivery status of an order",
    ]

    document_vectors = service.generate_document_embeddings(documents)

    query = "Where is my recent purchase?"
    query_vector = service.generate_query_embedding(query)

    print("\nDocument embedding shape:", document_vectors.shape)
    print("Query embedding shape:", query_vector.shape)
    print("Vector dimensions:", len(query_vector))
