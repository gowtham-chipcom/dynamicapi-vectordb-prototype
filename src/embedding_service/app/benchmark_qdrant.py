
import json
import time
import statistics
from pathlib import Path

from app.embed_app import EmbeddingService
from app.vector_stores.qdrant_store import QdrantStore

BASE_DIR = Path(__file__).absolute().parent.parent

QUERIES_PATH = BASE_DIR / "data" / "test_queries.json"
RESULTS_PATH = BASE_DIR / "data" / "qdrant_results.json"

with open(QUERIES_PATH, encoding="utf-8") as file:
    queries = json.load(file)["test_queries"]

embedding_service = EmbeddingService()
store = QdrantStore()

top_k = 5
ranks = []
latencies = []
benchmark_results = []

try:
    for item in queries:
        query_vector = embedding_service.generate_query_embedding(
            item["query"]
        )

        start = time.perf_counter()

        results = store.search(
            query_vector=query_vector.tolist(),
            top_k=top_k
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        expected_id = item["expected_intent_id"]

        rank = next(
            (
                index
                for index, result in enumerate(results, start=1)
                if result["intent_id"] == expected_id
            ),
            None
        )

        if rank is not None:
            ranks.append(rank)

        benchmark_results.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "expected_intent_id": expected_id,
            "retrieved_intents": results,
            "correct_rank": rank,
            "latency_ms": round(elapsed_ms, 3)
        })

finally:
    store.close()

total = len(queries)
recall_at_1 = sum(1 for rank in ranks if rank == 1) / total
recall_at_5 = len(ranks) / total
mrr = sum(1 / rank for rank in ranks) / total

summary = {
    "database": "Qdrant",
    "total_queries": total,
    "recall_at_1": round(recall_at_1, 4),
    "recall_at_5": round(recall_at_5, 4),
    "mrr": round(mrr, 4),
    "average_latency_ms": round(statistics.mean(latencies), 3),
    "p95_latency_ms": round(
        sorted(latencies)[int(0.95 * (total - 1))], 3
    )
}

output = {
    "summary": summary,
    "results": benchmark_results
}

with open(RESULTS_PATH, "w", encoding="utf-8") as file:
    json.dump(output, file, indent=2)

print("\nQDRANT BENCHMARK")
print("----------------")
for key, value in summary.items():
    print(f"{key}: {value}")

print(f"\nDetailed results saved to: {RESULTS_PATH}")
