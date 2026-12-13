# Intent Retrieval Prototype - Validation Guide

## 1. Install dependencies

Run from `src/embedding_service`:

```bash
python -m pip install -r requirements-dev.txt
```

The existing embedding model must already be downloaded to `models/bge-small-en-v1.5`.

## 2. Run the automated unit test suite

```bash
pytest -q
```

The unit tests do not require a running Qdrant service or downloading the embedding model. External dependencies are mocked where needed, so the suite focuses on application logic and request construction.

## 3. Run the live Qdrant smoke test

Start Qdrant with the repository's Docker Compose file, ensure the collection has been ingested, and make sure the local BGE model is available. Then run:

```bash
RUN_LIVE_QDRANT=1 pytest -m integration -q
```

PowerShell:

```powershell
$env:RUN_LIVE_QDRANT = "1"
pytest -m integration -q
```

This test is read-only. It checks that the configured collection accepts dense, sparse BM25, and hybrid RRF searches and that the result contract is valid.

## 4. Run dataset validation and retrieval evaluation

From `src/embedding_service`:

```bash
python app/evaluate_dataset.py
python scripts/evaluate_retrieval.py
```

The retrieval benchmark uses the live Qdrant collection and the local embedding model. It measures Qdrant retrieval latency separately from query-embedding latency.

## 5. Run the application manually

```bash
python main.py ingest --recreate
python main.py search --top-k 5
```

Use `--recreate` only when you intend to rebuild the collection from the current `data/intents.json` dataset.

## Test coverage and limitations

- Unit tests cover dataset contracts, document building, embedding service validation, Qdrant request construction, retrieval metrics, and the CLI retrieval flow.
- The live Qdrant smoke test checks connectivity and the three retrieval modes against the configured collection.
- The Qwen integration source/API contract was not included in the uploaded project. Its request/response behavior and full question-to-selected-intent flow cannot be tested until that integration code or contract is supplied.
- Performance numbers should be collected on the target machine with the actual Qdrant server and embedding model. Unit-test timings are not performance benchmarks.
