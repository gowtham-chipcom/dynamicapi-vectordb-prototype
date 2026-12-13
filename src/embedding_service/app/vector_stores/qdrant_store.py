
import uuid

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import (
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    DENSE_PREFETCH_LIMIT,
    DENSE_VECTOR_NAME,
    QDRANT_URL,
    SPARSE_MODEL_NAME,
    SPARSE_PREFETCH_LIMIT,
    SPARSE_VECTOR_NAME,
    VECTOR_SIZE,
)


class QdrantStore:
    """Manages dense, sparse, and hybrid intent retrieval."""

    COLLECTION_NAME = COLLECTION_NAME
    VECTOR_SIZE = VECTOR_SIZE
    DISTANCE = models.Distance.COSINE
    URL = QDRANT_URL

    def __init__(
        self,
        url: str = QDRANT_URL,
        collection_name: str = COLLECTION_NAME,
        vector_size: int = VECTOR_SIZE,
    ):
        self.url = url
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.client = QdrantClient(url=self.url)

    @staticmethod
    def generate_point_id(representation_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, representation_id))

    def _wrap_qdrant_call(self, action: str, func):
        try:
            return func()
        except (ResponseHandlingException, UnexpectedResponse, OSError) as exc:
            raise ConnectionError(
                f"Qdrant operation '{action}' failed at '{self.url}': {exc}"
            ) from exc

    def validate_collection_config(self) -> None:
        """Validate both named vector configurations."""

        info = self._wrap_qdrant_call(
            "get_collection",
            lambda: self.client.get_collection(
                collection_name=self.collection_name
            ),
        )

        vectors_config = info.config.params.vectors

        if not isinstance(vectors_config, dict):
            raise ValueError(
                "Collection must use named dense vectors."
            )

        dense_config = vectors_config.get(DENSE_VECTOR_NAME)

        if dense_config is None:
            raise ValueError(
                f"Missing dense vector '{DENSE_VECTOR_NAME}'."
            )

        if dense_config.size != self.vector_size:
            raise ValueError(
                f"Dense vector dimension mismatch: "
                f"expected {self.vector_size}, found {dense_config.size}."
            )

        if dense_config.distance != self.DISTANCE:
            raise ValueError(
                f"Dense distance mismatch: expected {self.DISTANCE.value}."
            )

        sparse_config = info.config.params.sparse_vectors or {}

        if SPARSE_VECTOR_NAME not in sparse_config:
            raise ValueError(
                f"Missing sparse vector '{SPARSE_VECTOR_NAME}'."
            )

        if (
            sparse_config[SPARSE_VECTOR_NAME].modifier
            != models.Modifier.IDF
        ):
            raise ValueError(
                "Sparse vector must use the IDF modifier for BM25."
            )

    def create_collection(self) -> bool:
        """Create collection with dense and sparse vector configurations."""

        exists = self._wrap_qdrant_call(
            "collection_exists",
            lambda: self.client.collection_exists(self.collection_name),
        )

        if exists:
            self.validate_collection_config()
            return False

        self._wrap_qdrant_call(
            "create_collection",
            lambda: self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.vector_size,
                        distance=self.DISTANCE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                },
            ),
        )

        print(
            f"Qdrant collection '{self.collection_name}' created "
            "with dense and sparse vectors."
        )
        return True

    def recreate_collection(self) -> None:
        """Delete and recreate the collection."""

        exists = self._wrap_qdrant_call(
            "collection_exists",
            lambda: self.client.collection_exists(self.collection_name),
        )

        if exists:
            self._wrap_qdrant_call(
                "delete_collection",
                lambda: self.client.delete_collection(self.collection_name),
            )

        self.create_collection()

    def ensure_collection(self, create_if_missing: bool = True) -> None:
        exists = self._wrap_qdrant_call(
            "collection_exists",
            lambda: self.client.collection_exists(self.collection_name),
        )

        if not exists:
            if create_if_missing:
                self.create_collection()
                return

            raise ValueError(
                f"Collection '{self.collection_name}' does not exist. "
                "Run ingestion first."
            )

        self.validate_collection_config()

    
    def upsert_intents(self, intents: list[dict]) -> tuple[int, int]:
        """Upsert independent dense and BM25 representations."""

        if not intents:
            return 0, 0

        self.ensure_collection(create_if_missing=True)

        points = []
        point_ids = []
        seen_ids = set()

        for intent in intents:
            embedding = intent["embedding"]
            document = intent["document"]
            representation_id = intent["representation_id"]

            if representation_id in seen_ids:
                raise ValueError(
                    f"Duplicate representation ID: '{representation_id}'."
                )
            seen_ids.add(representation_id)

            if len(embedding) != self.vector_size:
                raise ValueError(
                    f"Embedding dimension mismatch for "
                    f"'{representation_id}': "
                    f"expected {self.vector_size}, got {len(embedding)}."
                )

            point_id = self.generate_point_id(representation_id)
            point_ids.append(point_id)

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: embedding,
                        SPARSE_VECTOR_NAME: models.Document(
                            text=document,
                            model=SPARSE_MODEL_NAME,
                        ),
                    },
                    payload={
                        **intent["metadata"],
                        "intent_id": intent["intent_id"],
                        "intent_name": intent["intent_name"],
                        "representation_id": representation_id,
                        "representation_type": intent["representation_type"],
                        "representation_index": intent["representation_index"],
                        "text": document,
                        "document": document,
                    },
                )
            )

        existing_points = self._wrap_qdrant_call(
            "retrieve",
            lambda: self.client.retrieve(
                collection_name=self.collection_name,
                ids=point_ids,
                with_payload=False,
                with_vectors=False,
            ),
        )

        updated_count = len(existing_points)
        inserted_count = len(point_ids) - updated_count

        self._wrap_qdrant_call(
            "upsert",
            lambda: self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            ),
        )

        return inserted_count, updated_count

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

    @staticmethod
    def _format_results(points: list) -> list[dict]:
        return [
            {
                "intent_id": (point.payload or {}).get("intent_id", "UNKNOWN"),
                "intent_name": (point.payload or {}).get(
                    "intent_name", "Unknown Intent"
                ),
                "representation_id": (point.payload or {}).get(
                    "representation_id", ""
                ),
                "representation_type": (point.payload or {}).get(
                    "representation_type", ""
                ),
                "representation_index": (point.payload or {}).get(
                    "representation_index", 0
                ),
                "text": (point.payload or {}).get("text", ""),
                "document": (point.payload or {}).get("document", ""),
                "score": point.score,
            }
            for point in points
        ]

    
    @staticmethod
    def _get_representation_candidate_limit(top_k: int) -> int:
        """Retrieve extra representations before grouping into unique intents."""
        return top_k * 5

    @staticmethod
    def _group_results_by_intent(results: list[dict], top_k: int) -> list[dict]:
        """Group representation matches and rank intents by their best match."""

        grouped = {}

        for result in sorted(results,key=lambda item: item["score"],reverse=True ):
            intent_id = result["intent_id"]

            if intent_id not in grouped:
                grouped[intent_id] = {
                    "intent_id": intent_id,
                    "intent_name": result["intent_name"],
                    "score": result["score"],
                    "best_match": None,
                    "matched_representations": [],
                }

            representation = {
                "representation_id": result["representation_id"],
                "representation_type": result["representation_type"],
                "representation_index": result["representation_index"],
                "text": result["text"],
                "score": result["score"],
            }

            grouped[intent_id]["matched_representations"].append(representation)

            # Results arrive in descending score order.
            if grouped[intent_id]["best_match"] is None:
                grouped[intent_id]["best_match"] = representation

        ranked = sorted(
            grouped.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return ranked[:top_k]

    
    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """Dense semantic retrieval."""

        self._validate_top_k(top_k)
        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query embedding dimension mismatch: "
                f"expected {self.vector_size}, got {len(query_vector)}."
            )

        self.ensure_collection(create_if_missing=False)

        points = self._wrap_qdrant_call(
            "dense_search",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                limit=self._get_representation_candidate_limit(top_k),
                with_payload=True,
            ).points,
        )

        results = self._format_results(points)
        return self._group_results_by_intent(results, top_k)

    def search_sparse(
        self,
        query_text: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """BM25 keyword retrieval."""

        self._validate_top_k(top_k)
        if not query_text or not query_text.strip():
            raise ValueError("Search query cannot be empty.")

        self.ensure_collection(create_if_missing=False)

        points = self._wrap_qdrant_call(
            "sparse_search",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=models.Document(
                    text=query_text,
                    model=SPARSE_MODEL_NAME,
                ),
                using=SPARSE_VECTOR_NAME,
                limit=self._get_representation_candidate_limit(top_k),
                with_payload=True,
            ).points,
        )

        results = self._format_results(points)
        return self._group_results_by_intent(results, top_k)

    def hybrid_search(
        self,
        query_text: str,
        query_vector: list[float],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """Combine dense and sparse retrieval using RRF."""

        self._validate_top_k(top_k)
        if not query_text or not query_text.strip():
            raise ValueError("Search query cannot be empty.")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query embedding dimension mismatch: "
                f"expected {self.vector_size}, got {len(query_vector)}."
            )

        self.ensure_collection(create_if_missing=False)

        points = self._wrap_qdrant_call(
            "hybrid_search",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=query_vector,
                        using=DENSE_VECTOR_NAME,
                        limit=max(
                                DENSE_PREFETCH_LIMIT,
                                self._get_representation_candidate_limit(top_k),
                            ),
                    ),
                    models.Prefetch(
                        query=models.Document(
                            text=query_text,
                            model=SPARSE_MODEL_NAME,
                        ),
                        using=SPARSE_VECTOR_NAME,
                        limit=max(
                                SPARSE_PREFETCH_LIMIT,
                                self._get_representation_candidate_limit(top_k),
                            ),
                    ),
                ],
                query=models.FusionQuery(
                    fusion=models.Fusion.RRF
                ),
                limit=self._get_representation_candidate_limit(top_k),
                with_payload=True,
            ).points,
        )

        results = self._format_results(points)
        return self._group_results_by_intent(results, top_k)

    # Backward compatibility with the original dense search method.
    def search(
        self,
        query_vector: list[float],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        return self.search_dense(query_vector, top_k)

    def close(self) -> None:
        self.client.close()

