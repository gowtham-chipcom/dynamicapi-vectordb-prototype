"""
Evaluate dense, sparse (BM25), and hybrid (RRF) intent retrieval.

Run from the embedding service project root:
    python scripts/evaluate_retrieval.py

QdrantStore returns intent-level results: representation matches are grouped
by intent_id before they reach this evaluator. Therefore Recall@K and MRR are
measured over unique intents, not individual description/utterance points.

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
METRIC_CUTOFFS = (1, 3, 5)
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
    seen_query_ids = set()

    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict) or any(
            not isinstance(item.get(field), str) or not item[field].strip()
            for field in required_fields
        ):
            raise ValueError(
                f"Invalid test query at position {index}; required fields: "
                f"{', '.join(required_fields)}."
            )

        query_id = item["query_id"].strip()
        if query_id in seen_query_ids:
            raise ValueError(f"Duplicate query_id in test dataset: {query_id}")
        seen_query_ids.add(query_id)

    return queries


def validate_intent_results(results: list[dict], query_id: str, method_name: str) -> list[dict]:
    """Ensure each ranked result is one unique intent candidate."""
    if not isinstance(results, list):
        raise RuntimeError(
            f"{method_name} returned an invalid result for query {query_id}: expected a list."
        )

    seen_intent_ids = set()
    for rank, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            raise RuntimeError(
                f"{method_name} returned a non-object result at rank {rank} "
                f"for query {query_id}."
            )

        intent_id = item.get("intent_id")
        if not isinstance(intent_id, str) or not intent_id.strip():
            raise RuntimeError(
                f"{method_name} returned a result without a valid intent_id "
                f"at rank {rank} for query {query_id}."
            )

        if intent_id in seen_intent_ids:
            raise RuntimeError(
                f"{method_name} returned duplicate intent_id '{intent_id}' "
                f"for query {query_id}. QdrantStore must group representations by intent."
            )
        seen_intent_ids.add(intent_id)

    return results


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
    hits = {k: 0 for k in METRIC_CUTOFFS}
    reciprocal_ranks = []
    misses = []

    for query, results in zip(queries, results_by_query):
        expected_id = query["expected_intent_id"]
        retrieved_ids = [item["intent_id"] for item in results]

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
    if not values:
        raise ValueError("Cannot calculate P95 latency from an empty list.")
    # NumPy's linear percentile interpolation; values are milliseconds.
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

        # Each QdrantStore search method returns top-K unique intents after
        # grouping matching description/utterance representations by intent_id.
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
        for method_name, search in search_functions.items():
            warmup_results = search(warmup_item)
            validate_intent_results(
                warmup_results, warmup_item["query_id"], method_name
            )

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

                    results = validate_intent_results(
                        results, item["query_id"], method_name
                    )

                    # First measured run supplies ranking metrics.
                    if repetition == 0:
                        results_by_method[method_name].append(results)

        metrics_by_method = {
            name: calculate_metrics(queries, results_by_method[name])
            for name in METHODS
        }

        print("\n========== RETRIEVAL EVALUATION ==========")
        print(f"Queries: {len(queries)} | Unique-intent Top-K: {TOP_K}")
        print(f"Latency repetitions per query: {LATENCY_RUNS}")
        print("Ranking unit: unique intent_id (not individual representations)")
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
