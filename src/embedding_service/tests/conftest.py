"""Test-only dependency fallbacks for environments without optional ML/Qdrant packages.

When the real packages are installed, tests use them. The fallbacks let unit tests
exercise application logic without downloading models or connecting to Qdrant.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from enum import Enum


if importlib.util.find_spec("sentence_transformers") is None:
    sentence_transformers = types.ModuleType("sentence_transformers")

    class _UnavailableSentenceTransformer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("sentence-transformers is not installed in this test environment")

    sentence_transformers.SentenceTransformer = _UnavailableSentenceTransformer
    sys.modules["sentence_transformers"] = sentence_transformers


if importlib.util.find_spec("qdrant_client") is None:
    qdrant_client = types.ModuleType("qdrant_client")
    models = types.SimpleNamespace()

    class _Distance(Enum):
        COSINE = "Cosine"

    class _Modifier(Enum):
        IDF = "idf"

    class _Fusion(Enum):
        RRF = "rrf"

    @dataclass
    class _VectorParams:
        size: int
        distance: object

    @dataclass
    class _SparseVectorParams:
        modifier: object = None

    @dataclass
    class _Document:
        text: str
        model: str

    @dataclass
    class _PointStruct:
        id: str
        vector: dict
        payload: dict

    @dataclass
    class _Prefetch:
        query: object
        using: str
        limit: int

    @dataclass
    class _FusionQuery:
        fusion: object

    models.Distance = _Distance
    models.Modifier = _Modifier
    models.Fusion = _Fusion
    models.VectorParams = _VectorParams
    models.SparseVectorParams = _SparseVectorParams
    models.Document = _Document
    models.PointStruct = _PointStruct
    models.Prefetch = _Prefetch
    models.FusionQuery = _FusionQuery

    class _QdrantClient:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def close(self):
            pass

    qdrant_client.QdrantClient = _QdrantClient
    qdrant_client.models = models

    http = types.ModuleType("qdrant_client.http")
    exceptions = types.ModuleType("qdrant_client.http.exceptions")

    class ResponseHandlingException(Exception):
        pass

    class UnexpectedResponse(Exception):
        pass

    exceptions.ResponseHandlingException = ResponseHandlingException
    exceptions.UnexpectedResponse = UnexpectedResponse
    sys.modules["qdrant_client"] = qdrant_client
    sys.modules["qdrant_client.http"] = http
    sys.modules["qdrant_client.http.exceptions"] = exceptions
