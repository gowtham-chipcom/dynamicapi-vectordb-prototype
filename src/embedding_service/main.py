
import argparse
import sys
from pathlib import Path

from app.config import DEFAULT_TOP_K, INTENTS_PATH
from app.embed_app import EmbeddingService
from app.intent_document_builder import IntentDocumentBuilder
from app.qwen_intent_selector import QwenIntentSelector
from app.vector_stores.qdrant_store import QdrantStore


def run_ingest(
    embedding_service: EmbeddingService,
    store: QdrantStore,
    intents_path: Path = INTENTS_PATH,
    recreate: bool = False,
) -> None:
    """Load, validate, embed, and upsert intents into Qdrant."""

    if recreate:
        print("\nRecreating Qdrant collection...")
        store.recreate_collection()
    else:
        store.ensure_collection(create_if_missing=True)

    builder = IntentDocumentBuilder(
        data_path=intents_path,
        embedding_service=embedding_service,
    )

    records, warnings = builder.build_all_with_stats()

    if not records:
        raise ValueError("No valid intent representations were generated.")

    inserted_count, updated_count = store.upsert_intents(records)

    print("\n========== INTENT INGESTION ==========\n")

    for warning in warnings:
        print(f"Warning (skipped): {warning}")

    if warnings:
        print()

    unique_intents = len({record["intent_id"] for record in records})

    print(f"Total unique intents loaded: {unique_intents}")
    print(f"Total representations generated: {len(records)}")
    print(f"Dense embeddings generated: {len(records)}")
    print(f"Sparse BM25 documents indexed: {len(records)}")
    print(f"New points inserted: {inserted_count}")
    print(f"Existing points updated: {updated_count}")

    if warnings:
        print(f"Invalid records skipped: {len(warnings)}")

    print("\nIngestion completed successfully.")



def run_search(
    embedding_service: EmbeddingService,
    store: QdrantStore,
    top_k: int = DEFAULT_TOP_K,
) -> None:
    """Run interactive Dense, Sparse, and Hybrid intent search."""

    store.ensure_collection(create_if_missing=False)
    intent_selector = QwenIntentSelector()

    print("\n========== INTENT SEARCH ==========")
    print("Retrieval: Dense BGE | Sparse BM25 | Hybrid RRF")
    print("Type 'exit' to quit.")

    def display_results(title: str, results: list[dict], score_label: str):
        print(f"\n========== {title} ==========")

        if not results:
            print("No matching intents found.")
            return

        for index, result in enumerate(results, start=1):
            print(f"{index}. Intent: {result['intent_name']}")
            print(f"   Intent ID: {result['intent_id']}")
            print(f"   {score_label}: {result['score']:.6f}\n")

    while True:
        try:
            query = input("\nEnter your question: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nExiting intent search.")
            break

        if query.lower() == "exit":
            print("Exiting intent search.")
            break

        if not query:
            print("Please enter a question or type 'exit' to quit.")
            continue

        # Generate dense query embedding once.
        query_vector = embedding_service.generate_query_embedding(query)
        query_vector_list = query_vector.tolist()

        # 1. Dense semantic retrieval.
        dense_results = store.search_dense(
            query_vector=query_vector_list,
            top_k=top_k,
        )

        # 2. Sparse BM25 retrieval.
        sparse_results = store.search_sparse(
            query_text=query,
            top_k=top_k,
        )

        # 3. Hybrid retrieval using RRF fusion.
        hybrid_results = store.hybrid_search(
            query_text=query,
            query_vector=query_vector_list,
            top_k=top_k,
        )

        # Merge retrieval results into one candidate per intent.
        # Keep scores separated by method: dense, BM25, and RRF scores
        # are on different scales and must not be compared directly.
        candidates_by_id = {}

        for source, result_set in (
            ("dense", dense_results),
            ("sparse", sparse_results),
            ("hybrid", hybrid_results),
        ):
            for result in result_set:
                intent_id = result["intent_id"]

                candidate = candidates_by_id.setdefault(
                    intent_id,
                    {
                        "intent_id": intent_id,
                        "intent_name": result["intent_name"],
                        "best_matches_by_method": {},
                        "matched_representations": {},
                        "retrieval_scores": {},
                        "retrieved_by": [],
                    },
                )

                candidate["retrieval_scores"][source] = float(result["score"])

                if source not in candidate["retrieved_by"]:
                    candidate["retrieved_by"].append(source)

                best_match = result.get("best_match")
                if best_match:
                    candidate["best_matches_by_method"][source] = best_match

                representations = list(
                    result.get("matched_representations", [])
                )

                # Include best_match defensively if it is absent from the list.
                if best_match:
                    best_match_id = best_match.get("representation_id")
                    if best_match_id and not any(
                        item.get("representation_id") == best_match_id
                        for item in representations
                    ):
                        representations.append(best_match)

                for representation in representations:
                    representation_id = representation.get("representation_id")
                    if not representation_id:
                        continue

                    merged = candidate["matched_representations"].setdefault(
                        representation_id,
                        {
                            "representation_id": representation_id,
                            "representation_type": representation.get(
                                "representation_type", ""
                            ),
                            "representation_index": representation.get(
                                "representation_index", 0
                            ),
                            "text": representation.get("text", ""),
                            "retrieval_scores": {},
                            "retrieved_by": [],
                        },
                    )

                    if representation.get("score") is not None:
                        merged["retrieval_scores"][source] = float(
                            representation["score"]
                        )

                    if source not in merged["retrieved_by"]:
                        merged["retrieved_by"].append(source)

        # Convert representation lookup dictionaries into lists for Qwen.
        for candidate in candidates_by_id.values():
            candidate["matched_representations"] = list(
                candidate["matched_representations"].values()
            )

        qwen_candidates = list(candidates_by_id.values())

        # Qwen verifies the semantic match using intent text and method-specific scores.
        try:
            selection = intent_selector.select_intent(query, qwen_candidates)
        except (ConnectionError, RuntimeError, ValueError) as exc:
            print(f"\nQwen intent selection failed: {exc}")
            continue

        if selection["intent_id"] is None:
            # Respect Qwen's no-match decision instead of silently selecting
            # the top RRF candidate.
            print("\n========== NO INTENT MATCH ==========")
            print("Qwen did not find a sufficiently relevant candidate.")
            if selection.get("reason"):
                print(f"Reason: {selection['reason']}")
        else:
            selected = candidates_by_id[selection["intent_id"]]
            print("\n========== QWEN SELECTED INTENT ==========")
            print(f"Intent: {selected['intent_name']}")
            print(f"Intent ID: {selected['intent_id']}")
            for method, score in selected["retrieval_scores"].items():
                label = {"dense": "Dense", "sparse": "Sparse BM25", "hybrid": "Hybrid RRF"}[method]
                print(f"{label} score: {score:.6f}")
            if selection.get("reason"):
                print(f"Reason: {selection['reason']}")

            for method, match in selected.get("best_matches_by_method", {}).items():
                match_type = match.get("representation_type", "unknown")
                print(
                    f"Best {method} evidence ({match_type}): "
                    f"{match.get('text', '')}"
                )
        # Display all three result sets.
        print(f"\nQuery: {query}")
        print(f"Showing top {top_k} results per retrieval method.")

        display_results(
            "DENSE MATCHING RESULTS",
            dense_results,
            "Dense Score",
        )

        display_results(
            "SPARSE MATCHING RESULTS (BM25)",
            sparse_results,
            "Sparse Score",
        )

        display_results(
            "HYBRID RANKED RESULTS (RRF)",
            hybrid_results,
            "RRF Score",
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qdrant hybrid intent ingestion and search CLI."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Generate dense and sparse representations and ingest intents.",
    )

    ingest_parser.add_argument(
        "--intents-file",
        type=Path,
        default=INTENTS_PATH,
        help=f"Path to intents JSON file (default: {INTENTS_PATH}).",
    )

    ingest_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection before ingestion.",
    )

    # Search command
    search_parser = subparsers.add_parser(
        "search",
        help="Start an interactive hybrid intent search session.",
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of matching intents to display (default: {DEFAULT_TOP_K}).",
    )

    # Run command
    run_parser = subparsers.add_parser(
        "run",
        help="Ingest intents and immediately start hybrid search.",
    )

    run_parser.add_argument(
        "--intents-file",
        type=Path,
        default=INTENTS_PATH,
        help=f"Path to intents JSON file (default: {INTENTS_PATH}).",
    )

    run_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of matching intents to display (default: {DEFAULT_TOP_K}).",
    )

    run_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the Qdrant collection before ingestion.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if getattr(args, "top_k", 1) <= 0:
        print("Error: --top-k must be a positive integer.", file=sys.stderr)
        return 1

    store: QdrantStore | None = None

    try:
        embedding_service = EmbeddingService()
        store = QdrantStore()

        if args.command == "ingest":
            run_ingest(
                embedding_service,
                store,
                intents_path=args.intents_file,
                recreate=args.recreate,
            )

        elif args.command == "search":
            run_search(
                embedding_service,
                store,
                top_k=args.top_k,
            )

        elif args.command == "run":
            run_ingest(
                embedding_service,
                store,
                intents_path=args.intents_file,
                recreate=args.recreate,
            )

            run_search(
                embedding_service,
                store,
                top_k=args.top_k,
            )

        return 0

    except (
        FileNotFoundError,
        ValueError,
        ConnectionError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1

    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    raise SystemExit(main())


