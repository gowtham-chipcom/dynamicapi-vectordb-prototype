
from types import SimpleNamespace

import pytest

from app.vector_stores.qdrant_store import QdrantStore, models


class FakeClient:
    def __init__(self):
        self.calls = []
        self.retrieve_result = []
        self.query_result = []

    def retrieve(self, **kwargs):
        self.calls.append(("retrieve", kwargs))
        return self.retrieve_result

    def upsert(self, **kwargs):
        self.calls.append(("upsert", kwargs))
        return SimpleNamespace(status="completed")

    def query_points(self, **kwargs):
        self.calls.append(("query_points", kwargs))
        return SimpleNamespace(points=self.query_result)

    def close(self):
        self.calls.append(("close", {}))


def _store(monkeypatch):
    store = QdrantStore(
        url="http://qdrant.test:6333",
        collection_name="test_intents",
        vector_size=3,
    )
    store.client = FakeClient()
    monkeypatch.setattr(
        store,
        "ensure_collection",
        lambda create_if_missing=False: None,
    )
    return store


def _representation(
    representation_id="I.1::description",
    intent_id="I.1",
    embedding=None,
):
    text = "Intent: TestIntent\nDescription: test"

    return {
        "intent_id": intent_id,
        "intent_name": "TestIntent",
        "representation_id": representation_id,
        "representation_type": (
            "description"
            if representation_id.endswith("description")
            else "sample_utterance"
        ),
        "representation_index": 0,
        "text": text,
        "document": text,
        "embedding": embedding if embedding is not None else [0.1, 0.2, 0.3],
        "metadata": {"domain": "TEST", "status": "ACTIVE"},
    }


def test_point_id_is_deterministic_and_uuid_formatted():
    first = QdrantStore.generate_point_id("I.1::description")

    assert first == QdrantStore.generate_point_id("I.1::description")
    assert first != QdrantStore.generate_point_id("I.1::utterance::1")
    assert len(first) == 36


def test_upsert_returns_inserted_and_updated_counts(monkeypatch):
    store = _store(monkeypatch)
    store.client.retrieve_result = [SimpleNamespace(id="existing")]

    inserted, updated = store.upsert_intents([
        _representation(),
        _representation(
            representation_id="I.1::utterance::1",
        ),
    ])

    assert (inserted, updated) == (1, 1)

    retrieve_call = store.client.calls[0][1]
    assert retrieve_call["with_payload"] is False
    assert retrieve_call["with_vectors"] is False

    upsert_call = store.client.calls[1][1]
    assert upsert_call["wait"] is True
    assert len(upsert_call["points"]) == 2

    point = upsert_call["points"][0]
    assert point.payload["intent_id"] == "I.1"
    assert point.payload["representation_id"] == "I.1::description"
    assert point.payload["representation_type"] == "description"
    assert point.vector["dense"] == [0.1, 0.2, 0.3]
    assert point.vector["sparse"].text.startswith("Intent: TestIntent")


def test_upsert_empty_list_is_noop(monkeypatch):
    store = _store(monkeypatch)

    assert store.upsert_intents([]) == (0, 0)
    assert store.client.calls == []


def test_upsert_rejects_embedding_dimension_mismatch(monkeypatch):
    store = _store(monkeypatch)

    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        store.upsert_intents([
            _representation(embedding=[0.1, 0.2])
        ])


def test_dense_search_sends_named_dense_vector_and_formats_results(monkeypatch):
    store = _store(monkeypatch)

    store.client.query_result = [
        SimpleNamespace(
            payload={
                "intent_id": "I.1",
                "intent_name": "Name",
                "representation_id": "I.1::description",
                "representation_type": "description",
                "representation_index": 0,
                "text": "Test description",
                "document": "Test description",
            },
            score=0.91,
        )
    ]

    results = store.search_dense([0.1, 0.2, 0.3], top_k=4)

    assert results == [{
        "intent_id": "I.1",
        "intent_name": "Name",
        "representation_id": "I.1::description",
        "representation_type": "description",
        "representation_index": 0,
        "text": "Test description",
        "document": "Test description",
        "score": 0.91,
    }]

    call = store.client.calls[0][1]
    assert call["using"] == "dense"
    assert call["limit"] == 4


def test_dense_search_rejects_wrong_vector_dimension(monkeypatch):
    store = _store(monkeypatch)

    with pytest.raises(ValueError, match="Query embedding dimension mismatch"):
        store.search_dense([0.1, 0.2])


def test_sparse_search_rejects_empty_query(monkeypatch):
    store = _store(monkeypatch)

    with pytest.raises(ValueError, match="cannot be empty"):
        store.search_sparse("  ")


def test_sparse_search_uses_bm25_document(monkeypatch):
    store = _store(monkeypatch)

    store.search_sparse("membership eligibility", top_k=7)

    call = store.client.calls[0][1]
    assert call["using"] == "sparse"
    assert call["limit"] == 7
    assert isinstance(call["query"], models.Document)
    assert call["query"].text == "membership eligibility"


def test_hybrid_search_uses_dense_sparse_prefetch_and_rrf(monkeypatch):
    store = _store(monkeypatch)

    store.hybrid_search(
        "membership eligibility",
        [0.1, 0.2, 0.3],
        top_k=6,
    )

    call = store.client.calls[0][1]
    assert len(call["prefetch"]) == 2
    assert call["prefetch"][0].using == "dense"
    assert call["prefetch"][1].using == "sparse"
    assert isinstance(call["prefetch"][1].query, models.Document)
    assert call["query"].fusion == models.Fusion.RRF
    assert call["limit"] == 6


def test_hybrid_search_rejects_empty_query_and_wrong_vector(monkeypatch):
    store = _store(monkeypatch)

    with pytest.raises(ValueError, match="cannot be empty"):
        store.hybrid_search(" ", [0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="Query embedding dimension mismatch"):
        store.hybrid_search("hello", [0.1])


def test_format_results_uses_fallback_payload_values():
    points = [SimpleNamespace(payload=None, score=0.2)]

    assert QdrantStore._format_results(points) == [{
        "intent_id": "UNKNOWN",
        "intent_name": "Unknown Intent",
        "representation_id": "",
        "representation_type": "",
        "representation_index": 0,
        "text": "",
        "document": "",
        "score": 0.2,
    }]


def test_close_closes_client(monkeypatch):
    store = _store(monkeypatch)

    store.close()

    assert store.client.calls[-1][0] == "close"


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "5"])
def test_search_methods_reject_invalid_top_k(monkeypatch, top_k):
    store = _store(monkeypatch)

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        store.search_dense([0.1, 0.2, 0.3], top_k=top_k)

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        store.search_sparse("query", top_k=top_k)

    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        store.hybrid_search("query", [0.1, 0.2, 0.3], top_k=top_k)


def test_validate_collection_config_accepts_expected_named_vectors(monkeypatch):
    store = _store(monkeypatch)

    store.client.get_collection = lambda **kwargs: SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={
                    "dense": SimpleNamespace(
                        size=3,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors={
                    "sparse": SimpleNamespace(
                        modifier=models.Modifier.IDF,
                    )
                },
            )
        )
    )

    store.validate_collection_config()


def test_validate_collection_config_rejects_missing_sparse_vector(monkeypatch):
    store = _store(monkeypatch)

    store.client.get_collection = lambda **kwargs: SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={
                    "dense": SimpleNamespace(
                        size=3,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors={},
            )
        )
    )

    with pytest.raises(ValueError, match="Missing sparse vector"):
        store.validate_collection_config()


def test_upsert_reserved_payload_fields_cannot_be_overridden_by_metadata(monkeypatch):
    store = _store(monkeypatch)
    representation = _representation()

    representation["metadata"].update({
        "intent_id": "CORRUPTED",
        "intent_name": "CorruptedName",
        "document": "Corrupted document",
        "representation_id": "CORRUPTED",
    })

    store.upsert_intents([representation])

    payload = store.client.calls[1][1]["points"][0].payload

    assert payload["intent_id"] == "I.1"
    assert payload["intent_name"] == "TestIntent"
    assert payload["representation_id"] == "I.1::description"
    assert payload["document"].startswith("Intent: TestIntent")
