import numpy as np

from main import parse_args, run_search


def test_parse_args_ingest_defaults():
    args = parse_args(["ingest"])
    assert args.command == "ingest"
    assert args.recreate is False


def test_parse_args_search_top_k():
    args = parse_args(["search", "--top-k", "8"])
    assert args.command == "search"
    assert args.top_k == 8


def test_run_search_calls_all_three_retrieval_paths(monkeypatch, capsys):
    class FakeEmbeddingService:
        def generate_query_embedding(self, query):
            assert query == "Can I join?"
            return np.array([0.1, 0.2, 0.3])

    class FakeStore:
        def __init__(self):
            self.calls = []

        def ensure_collection(self, create_if_missing=False):
            self.calls.append(("ensure", create_if_missing))

        def search_dense(self, query_vector, top_k):
            self.calls.append(("dense", query_vector, top_k))
            return [{"intent_id": "A", "intent_name": "A", "score": 0.9}]

        def search_sparse(self, query_text, top_k):
            self.calls.append(("sparse", query_text, top_k))
            return [{"intent_id": "A", "intent_name": "A", "score": 3.0}]

        def hybrid_search(self, query_text, query_vector, top_k):
            self.calls.append(("hybrid", query_text, query_vector, top_k))
            return [{"intent_id": "A", "intent_name": "A", "score": 0.7}]

    store = FakeStore()
    inputs = iter(["Can I join?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    run_search(FakeEmbeddingService(), store, top_k=5)
    output = capsys.readouterr().out

    assert [call[0] for call in store.calls] == ["ensure", "dense", "sparse", "hybrid"]
    assert "DENSE MATCHING RESULTS" in output
    assert "SPARSE MATCHING RESULTS" in output
    assert "HYBRID RANKED RESULTS" in output
