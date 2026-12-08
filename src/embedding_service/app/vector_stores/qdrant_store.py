import uuid

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import COLLECTION_NAME, DEFAULT_TOP_K, QDRANT_URL, VECTOR_SIZE


class QdrantStore:
    """Manages Qdrant collection validation, upsert ingestion, and semantic search."""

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
    def generate_point_id(intent_id: str) -> str:
        """Generate a deterministic UUIDv5 point ID from an intent_id."""
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, intent_id))

    def _wrap_qdrant_call(self, action: str, func):
        try:
            return func()
        except (ResponseHandlingException, UnexpectedResponse, OSError) as exc:
            raise ConnectionError(
                f"Qdrant operation '{action}' failed at '{self.url}': {exc}"
            ) from exc

    def validate_collection_config(self) -> None:
        """Verify that the existing Qdrant collection matches expected vector size and metric."""
        info = self._wrap_qdrant_call(
            "get_collection",
            lambda: self.client.get_collection(collection_name=self.collection_name),
        )
        vectors_config = info.config.params.vectors

        if isinstance(vectors_config, dict):
            if "" in vectors_config:
                vector_params = vectors_config[""]
            elif len(vectors_config) == 1:
                vector_params = next(iter(vectors_config.values()))
            else:
                raise ValueError(
                    f"Collection '{self.collection_name}' uses unsupported named vectors: "
                    f"{list(vectors_config.keys())}."
                )
        elif isinstance(vectors_config, models.VectorParams):
            vector_params = vectors_config
        else:
            raise ValueError(
                f"Collection '{self.collection_name}' has an unrecognized vector configuration."
            )

        if vector_params.size != self.vector_size:
            raise ValueError(
                f"Collection '{self.collection_name}' dimension mismatch: "
                f"expected {self.vector_size}, found {vector_params.size}."
            )

        if vector_params.distance != self.DISTANCE:
            raise ValueError(
                f"Collection '{self.collection_name}' distance metric mismatch: "
                f"expected {self.DISTANCE.value}, found {vector_params.distance.value}."
            )

    def create_collection(self) -> bool:
        """Create the Qdrant collection if it does not already exist. Returns True if created."""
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
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=self.DISTANCE,
                ),
            ),
        )
        print(f"Qdrant collection '{self.collection_name}' created.")
        return True

    def ensure_collection(self, create_if_missing: bool = True) -> None:
        """Ensure the collection exists and matches the expected configuration."""
        exists = self._wrap_qdrant_call(
            "collection_exists",
            lambda: self.client.collection_exists(self.collection_name),
        )
        if not exists:
            if create_if_missing:
                self.create_collection()
                return
            raise ValueError(
                f"Collection '{self.collection_name}' does not exist in Qdrant at '{self.url}'. "
                "Run 'python main.py ingest' first."
            )

        self.validate_collection_config()

    def upsert_intents(self, intents: list[dict]) -> tuple[int, int]:
        """Upsert intent vectors into Qdrant and return (inserted_count, updated_count)."""
        if not intents:
            return 0, 0

        self.ensure_collection(create_if_missing=True)

        points = []
        point_ids = []

        for intent in intents:
            vector = intent["embedding"]
            if len(vector) != self.vector_size:
                raise ValueError(
                    f"Embedding dimension mismatch for intent '{intent['intent_id']}': "
                    f"expected {self.vector_size}, got {len(vector)}."
                )

            point_id = self.generate_point_id(intent["intent_id"])
            point_ids.append(point_id)
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "intent_id": intent["intent_id"],
                        "intent_name": intent["intent_name"],
                        "document": intent["document"],
                        **intent["metadata"],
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

    def search(self, query_vector: list[float], top_k: int = DEFAULT_TOP_K) -> list[dict]:
        """Search Qdrant for the top_k most similar intents."""
        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self.vector_size}, got {len(query_vector)}."
            )

        results = self._wrap_qdrant_call(
            "query_points",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            ).points,
        )

        return [
            {
                "intent_id": (point.payload or {}).get("intent_id", "UNKNOWN"),
                "intent_name": (point.payload or {}).get("intent_name", "Unknown Intent"),
                "score": point.score,
            }
            for point in results
        ]

    def close(self) -> None:
        """Close the underlying Qdrant client."""
        self.client.close()
