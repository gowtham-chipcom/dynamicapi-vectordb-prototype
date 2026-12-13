"""Read-only smoke test against the developer's running Qdrant instance.

Run explicitly after installing requirements and starting Qdrant:
    RUN_LIVE_QDRANT=1 pytest -m integration -q
"""
import json
import os

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(os.getenv("RUN_LIVE_QDRANT") != "1", reason="set RUN_LIVE_QDRANT=1 to run live Qdrant smoke test")
def test_live_collection_supports_dense_sparse_and_hybrid_retrieval():
    from app.config import INTENTS_PATH
    from app.embed_app import EmbeddingService
    from app.vector_stores.qdrant_store import QdrantStore

    expected_intents = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))["intents"]
    expected_ids = {item["intent_id"] for item in expected_intents}

    embedder = EmbeddingService()
    store = QdrantStore()
    try:
        store.ensure_collection(create_if_missing=False)

        # Confirm every current source intent is represented in the live index.
        indexed_ids = set()
        offset = None
        while True:
            points, offset = store.client.scroll(
                collection_name=store.collection_name,
                limit=256,
                offset=offset,
                with_payload=["intent_id"],
                with_vectors=False,
            )
            indexed_ids.update(
                (point.payload or {}).get("intent_id")
                for point in points
                if (point.payload or {}).get("intent_id")
            )
            if offset is None:
                break

        missing_ids = expected_ids - indexed_ids
        assert not missing_ids, f"Current source intents missing from Qdrant: {sorted(missing_ids)}"

        query = "Can I become a member of this credit union?"
        vector = embedder.generate_query_embedding(query).tolist()

        dense = store.search_dense(vector, top_k=5)
        sparse = store.search_sparse(query, top_k=5)
        hybrid = store.hybrid_search(query, vector, top_k=5)

        for results in (dense, sparse, hybrid):
            assert isinstance(results, list)
            for item in results:
                assert isinstance(item.get("intent_id"), str) and item["intent_id"]
                assert isinstance(item.get("intent_name"), str) and item["intent_name"]
                assert isinstance(item.get("score"), (int, float))
    finally:
        store.close()
