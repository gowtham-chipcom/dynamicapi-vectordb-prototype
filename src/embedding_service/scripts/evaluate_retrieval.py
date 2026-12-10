"""
Evaluate dense, sparse (BM25), and hybrid (RRF) intent retrieval.

Run from the embedding service project root:
    python scripts/evaluate_retrieval.py

Retrieval latency excludes query-embedding generation. It measures the Qdrant
search calls only, so the three retrieval methods can be compared fairly.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# Expected location: <project-root>/scripts/evaluate_retrieval.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import DEFAULT_TOP_K, INTENTS_PATH
from app.embed_app import EmbeddingService
from app.vector_stores.qdrant_store import QdrantStore


TEST_QUERIES_PATH = INTENTS_PATH.parent / "test_queries.json"
TOP_K = max(5, DEFAULT_TOP_K)
LATENCY_RUNS = 3
METHODS = ("Dense", "Sparse (BM25)", "Hybrid (RRF)")


def load_test_queries(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Test query dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    queries = data.get("test_queries") if isinstance(data, dict) else None
    if not isinstance(queries, list) or not queries:
        raise ValueError("Dataset must contain a non-empty 'test_queries' list.")

    required_fields = ("query_id", "query", "expected_intent_id")
    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict) or any(
            not isinstance(item.get(field), str) or not item[field].strip()
            for field in required_fields
        ):
            raise ValueError(
                f"Invalid test query at position {index}; required fields: "
                f"{', '.join(required_fields)}."
            )

    return queries


def calculate_metrics(
    queries: list[dict],
    results_by_query: list[list[dict]],
) -> dict:
    if not queries:
        raise ValueError("Cannot calculate retrieval metrics for an empty query set.")
    if len(queries) != len(results_by_query):
        raise ValueError(
            "Query/result count mismatch: "
            f"{len(queries)} queries but {len(results_by_query)} result sets."
        )

    total = len(queries)
    hits = {k: 0 for k in (1, 3, 5)}
    reciprocal_ranks = []
    misses = []

    for query, results in zip(queries, results_by_query):
        expected_id = query["expected_intent_id"]
        retrieved_ids = [item.get("intent_id") for item in results]

        rank = (
            retrieved_ids.index(expected_id) + 1
            if expected_id in retrieved_ids
            else None
        )

        for k in hits:
            if rank is not None and rank <= k:
                hits[k] += 1

        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

        if rank is None:
            misses.append({
                "query_id": query["query_id"],
                "expected_intent_id": expected_id,
                "retrieved_intents": retrieved_ids,
            })

    return {
        "recall@1": hits[1] / total,
        "recall@3": hits[3] / total,
        "recall@5": hits[5] / total,
        "mrr": statistics.mean(reciprocal_ranks),
        "misses": misses,
    }


def percentile_95(values: list[float]) -> float:
    # NumPy's linear percentile interpolation; values are milliseconds.
    if not values:
        raise ValueError("Cannot calculate P95 for an empty latency sample.")
    return float(np.percentile(values, 95))


def main() -> int:
    queries = load_test_queries(TEST_QUERIES_PATH)
    print(f"Loaded {len(queries)} test queries from: {TEST_QUERIES_PATH}")

    embedding_service = EmbeddingService()
    store = QdrantStore()

    try:
        store.ensure_collection(create_if_missing=False)

        # Generate each dense query embedding once, outside retrieval timing.
        prepared = []
        for item in queries:
            vector = embedding_service.generate_query_embedding(item["query"])
            prepared.append({
                "query": item["query"],
                "query_id": item["query_id"],
                "expected_intent_id": item["expected_intent_id"],
                "query_vector": vector.tolist(),
            })

        search_functions = {
            "Dense": lambda item: store.search_dense(
                query_vector=item["query_vector"],
                top_k=TOP_K,
            ),
            "Sparse (BM25)": lambda item: store.search_sparse(
                query_text=item["query"],
                top_k=TOP_K,
            ),
            "Hybrid (RRF)": lambda item: store.hybrid_search(
                query_text=item["query"],
                query_vector=item["query_vector"],
                top_k=TOP_K,
            ),
        }

        # Warm up each search path once; warm-up calls are excluded from timing.
        warmup_item = prepared[0]
        for search in search_functions.values():
            search(warmup_item)

        results_by_method = {name: [] for name in METHODS}
        latencies_by_method = {name: [] for name in METHODS}

        # Interleave methods per query/repetition to reduce ordering bias.
        for item in prepared:
            for repetition in range(LATENCY_RUNS):
                for method_name, search in search_functions.items():
                    start = time.perf_counter()
                    results = search(item)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                    latencies_by_method[method_name].append(elapsed_ms)

                    # First measured run supplies ranking metrics.
                    if repetition == 0:
                        results_by_method[method_name].append(results)

        metrics_by_method = {
            name: calculate_metrics(queries, results_by_method[name])
            for name in METHODS
        }

        print("\n========== RETRIEVAL EVALUATION ==========")
        print(f"Queries: {len(queries)} | Top-K: {TOP_K}")
        print(f"Latency repetitions per query: {LATENCY_RUNS}")
        print("Latency scope: Qdrant retrieval calls only (embedding excluded)\n")

        header = (
            f"{'Method':<17} {'R@1':>8} {'R@3':>8} {'R@5':>8} "
            f"{'MRR':>8} {'Avg ms':>10} {'P95 ms':>10}"
        )
        print(header)
        print("-" * len(header))

        for method_name in METHODS:
            metrics = metrics_by_method[method_name]
            latencies = latencies_by_method[method_name]
            print(
                f"{method_name:<17} "
                f"{metrics['recall@1'] * 100:>7.2f}% "
                f"{metrics['recall@3'] * 100:>7.2f}% "
                f"{metrics['recall@5'] * 100:>7.2f}% "
                f"{metrics['mrr']:>8.4f} "
                f"{statistics.mean(latencies):>10.2f} "
                f"{percentile_95(latencies):>10.2f}"
            )

        print("\n========== QUERIES WHERE EXPECTED INTENT WAS NOT IN TOP-K ==========")
        any_misses = False
        for method_name in METHODS:
            misses = metrics_by_method[method_name]["misses"]
            print(f"\n{method_name}: {len(misses)} miss(es)")
            for miss in misses:
                any_misses = True
                print(
                    f"  {miss['query_id']}: expected "
                    f"{miss['expected_intent_id']}; retrieved "
                    f"{miss['retrieved_intents']}"
                )

        if not any_misses:
            print("No misses: every expected intent appeared in the top-K.")

        print("\nEvaluation completed.")
        return 0

    finally:
        store.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, ConnectionError, RuntimeError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
