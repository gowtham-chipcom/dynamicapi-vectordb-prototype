import json
from pathlib import Path

import numpy as np
import pytest

from app.intent_document_builder import IntentDocumentBuilder


class FakeEmbeddingService:
    def __init__(self, dimensions=384):
        self.documents = None
        self.dimensions = dimensions

    def generate_document_embeddings(self, documents):
        self.documents = list(documents)
        return np.ones((len(documents), self.dimensions), dtype=np.float32)


def _write_dataset(path: Path, intents, domain="TEST_DOMAIN"):
    path.write_text(json.dumps({"domain": domain, "intents": intents}), encoding="utf-8")


def _intent(intent_id="INTENT.1", **overrides):
    record = {
        "intent_id": intent_id,
        "intent_name": "CheckEligibility",
        "description": "Check whether an applicant is eligible.",
        "sample_utterances": ["Am I eligible?", "Can I qualify?"],
        "metadata": {"status": "ACTIVE"},
    }
    record.update(overrides)
    return record


def test_builder_formats_document_and_preserves_metadata(tmp_path):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent()])
    embedder = FakeEmbeddingService()

    records, warnings = IntentDocumentBuilder(path, embedder).build_all_with_stats()

    assert warnings == []
    assert len(records) == 1
    assert records[0]["intent_id"] == "INTENT.1"
    assert records[0]["intent_name"] == "CheckEligibility"
    assert records[0]["document"] == (
        "Intent: CheckEligibility\n"
        "Description: Check whether an applicant is eligible.\n"
        "Sample questions:\n- Am I eligible?\n- Can I qualify?"
    )
    assert records[0]["metadata"] == {"domain": "TEST_DOMAIN", "status": "ACTIVE"}
    assert len(records[0]["embedding"]) == 384
    assert embedder.documents == [records[0]["document"]]


def test_builder_uses_default_domain_when_missing_or_blank(tmp_path):
    path = tmp_path / "intents.json"
    path.write_text(json.dumps({"intents": [_intent()]}), encoding="utf-8")
    records = IntentDocumentBuilder(path, FakeEmbeddingService()).build_all()
    assert records[0]["metadata"]["domain"] == "CREDIT_UNION_ELIGIBILITY"


def test_builder_skips_invalid_records_and_reports_warnings(tmp_path):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent(), None, _intent("INTENT.2", description=" ")])
    records, warnings = IntentDocumentBuilder(path, FakeEmbeddingService()).build_all_with_stats()
    assert [x["intent_id"] for x in records] == ["INTENT.1"]
    assert len(warnings) == 2
    assert "expected an object" in warnings[0]
    assert "description" in warnings[1]


def test_builder_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent(), _intent()])
    records, warnings = IntentDocumentBuilder(path, FakeEmbeddingService()).build_all_with_stats()
    assert len(records) == 1
    assert any("duplicate intent_id" in warning for warning in warnings)


@pytest.mark.parametrize("utterances", [None, [], ["valid", " "], [1, "valid"]])
def test_builder_rejects_invalid_utterances(tmp_path, utterances):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent(sample_utterances=utterances)])
    with pytest.raises(ValueError, match="No valid intent"):
        IntentDocumentBuilder(path, FakeEmbeddingService()).build_all_with_stats()


def test_builder_rejects_non_object_metadata(tmp_path):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent(metadata=["bad"])])
    with pytest.raises(ValueError, match="No valid intent"):
        IntentDocumentBuilder(path, FakeEmbeddingService()).build_all()


def test_builder_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        IntentDocumentBuilder(tmp_path / "missing.json", FakeEmbeddingService()).load_intents()


def test_builder_rejects_malformed_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        IntentDocumentBuilder(path, FakeEmbeddingService()).load_intents()


@pytest.mark.parametrize("payload", [[], {"intents": "not-a-list"}, {"wrong": []}])
def test_builder_rejects_invalid_root_schema(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid intents schema"):
        IntentDocumentBuilder(path, FakeEmbeddingService()).load_intents()


def test_builder_rejects_dataset_with_no_valid_intents(tmp_path):
    path = tmp_path / "empty_valid.json"
    _write_dataset(path, [None, {"intent_id": "x"}])
    with pytest.raises(ValueError, match="No valid intent"):
        IntentDocumentBuilder(path, FakeEmbeddingService()).load_intents()


def test_builder_rejects_embedding_count_or_shape_mismatch(tmp_path):
    path = tmp_path / "intents.json"
    _write_dataset(path, [_intent()])

    class BadEmbedder:
        def generate_document_embeddings(self, documents):
            return np.ones((0, 384))

    # A short embedding batch must not silently drop intents through zip().
    with pytest.raises(ValueError, match="Embedding count mismatch"):
        IntentDocumentBuilder(path, BadEmbedder()).build_all()


def test_current_project_dataset_builds_all_intents_with_expected_dimensions():
    from app.config import INTENTS_PATH

    class DatasetEmbedder:
        def generate_document_embeddings(self, documents):
            return np.ones((len(documents), 384), dtype=np.float32)

    records, warnings = IntentDocumentBuilder(INTENTS_PATH, DatasetEmbedder()).build_all_with_stats()
    source = json.loads(INTENTS_PATH.read_text(encoding="utf-8"))["intents"]

    assert len(records) == len(source) == 100
    assert warnings == []
    assert len({record["intent_id"] for record in records}) == 100
    assert all(len(record["embedding"]) == 384 for record in records)
    assert all(record["document"].startswith("Intent: ") for record in records)
