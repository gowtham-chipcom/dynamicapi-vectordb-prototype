import numpy as np
import pytest

from app import embed_app
from app.embed_app import EmbeddingService


class FakeModel:
    def __init__(self, output=None, error=None):
        self.output = output
        self.error = error
        self.calls = []

    def encode(self, value, **kwargs):
        self.calls.append((value, kwargs))
        if self.error:
            raise self.error
        return self.output


def _service_with_model(monkeypatch, tmp_path, model):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    service = EmbeddingService.__new__(EmbeddingService)
    service.model = model
    monkeypatch.setattr(embed_app, "MODEL_PATH", model_dir)
    return service


def test_document_embeddings_validate_shape_and_normalization_flags(monkeypatch, tmp_path):
    model = FakeModel(np.ones((2, 384), dtype=np.float32))
    service = _service_with_model(monkeypatch, tmp_path, model)
    result = service.generate_document_embeddings(["one", "two"])
    assert result.shape == (2, 384)
    assert model.calls[0][1] == {"normalize_embeddings": True, "convert_to_numpy": True}


def test_document_embeddings_reject_empty_list(monkeypatch, tmp_path):
    service = _service_with_model(monkeypatch, tmp_path, FakeModel())
    with pytest.raises(ValueError, match="empty document list"):
        service.generate_document_embeddings([])


@pytest.mark.parametrize("shape", [(384,), (1, 383), (1, 385)])
def test_document_embeddings_reject_wrong_shape(monkeypatch, tmp_path, shape):
    service = _service_with_model(monkeypatch, tmp_path, FakeModel(np.ones(shape)))
    with pytest.raises(ValueError, match="Unexpected document embedding shape"):
        service.generate_document_embeddings(["document"])


def test_query_embedding_validates_shape_and_input(monkeypatch, tmp_path):
    model = FakeModel(np.ones((384,), dtype=np.float32))
    service = _service_with_model(monkeypatch, tmp_path, model)
    result = service.generate_query_embedding("test query")
    assert result.shape == (384,)
    with pytest.raises(ValueError, match="cannot be empty"):
        service.generate_query_embedding("  ")


@pytest.mark.parametrize("shape", [(1, 384), (383,), (385,)])
def test_query_embedding_rejects_wrong_shape(monkeypatch, tmp_path, shape):
    service = _service_with_model(monkeypatch, tmp_path, FakeModel(np.ones(shape)))
    with pytest.raises(ValueError, match="Unexpected query embedding shape"):
        service.generate_query_embedding("test query")


def test_embedding_model_exception_is_wrapped(monkeypatch, tmp_path):
    service = _service_with_model(monkeypatch, tmp_path, FakeModel(error=RuntimeError("model failed")))
    with pytest.raises(RuntimeError, match="Failed to generate query embedding"):
        service.generate_query_embedding("test")
