import json
from pathlib import Path

from app.config import INTENTS_PATH
from scripts.evaluate_retrieval import load_test_queries

DATA_DIR = INTENTS_PATH.parent


def test_current_intent_dataset_has_unique_nonempty_ids_and_required_fields():
    data = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert isinstance(data.get("intents"), list)
    intents = data["intents"]
    assert intents

    ids = []
    for item in intents:
        assert isinstance(item, dict)
        for field in ("intent_id", "intent_name", "description"):
            assert isinstance(item.get(field), str) and item[field].strip()
        assert isinstance(item.get("sample_utterances"), list) and item["sample_utterances"]
        assert all(isinstance(x, str) and x.strip() for x in item["sample_utterances"])
        assert isinstance(item.get("metadata", {}), dict)
        ids.append(item["intent_id"])

    assert len(ids) == len(set(ids)), "intent_id values must be unique"


def test_all_test_query_expected_ids_exist_in_current_intent_dataset():
    intents = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))["intents"]
    known_ids = {item["intent_id"] for item in intents}
    queries = load_test_queries(DATA_DIR / "test_queries.json")
    assert queries
    missing = sorted({item["expected_intent_id"] for item in queries} - known_ids)
    assert not missing, f"Test queries reference unknown intent IDs: {missing}"


def test_test_query_ids_are_unique_and_queries_are_nonempty():
    queries = load_test_queries(DATA_DIR / "test_queries.json")
    query_ids = [item["query_id"] for item in queries]
    assert len(query_ids) == len(set(query_ids))
    assert all(item["query"].strip() for item in queries)


def test_test_query_loader_rejects_invalid_json_schema(tmp_path: Path):
    path = tmp_path / "bad_queries.json"
    path.write_text(json.dumps({"test_queries": [{"query_id": "Q1", "query": "hello"}]}))
    import pytest
    with pytest.raises(ValueError, match="Invalid test query"):
        load_test_queries(path)


def test_test_query_loader_rejects_empty_dataset(tmp_path: Path):
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"test_queries": []}))
    import pytest
    with pytest.raises(ValueError, match="non-empty"):
        load_test_queries(path)
