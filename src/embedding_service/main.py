import argparse
import sys
from pathlib import Path

from app.config import DEFAULT_TOP_K, INTENTS_PATH
from app.embed_app import EmbeddingService
from app.intent_document_builder import IntentDocumentBuilder
from app.vector_stores.qdrant_store import QdrantStore


def run_ingest(
    embedding_service: EmbeddingService,
    store: QdrantStore,
    intents_path: Path = INTENTS_PATH,
) -> None:
    """Load, validate, embed, and upsert intents into Qdrant."""
    store.ensure_collection(create_if_missing=True)

    builder = IntentDocumentBuilder(
        data_path=intents_path,
        embedding_service=embedding_service,
    )
    records, warnings = builder.build_all_with_stats()
    inserted_count, updated_count = store.upsert_intents(records)

    print("\n========== INTENT INGESTION ==========\n")
    for warning in warnings:
        print(f"Warning (skipped): {warning}")
    if warnings:
        print()

    print(f"Total intents loaded: {len(records)}")
    print(f"Embeddings generated: {len(records)}")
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
    """Run an interactive semantic intent search CLI session."""
    store.ensure_collection(create_if_missing=False)

    print("\n========== INTENT SEARCH ==========")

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

        query_vector = embedding_service.generate_query_embedding(query)
        results = store.search(
            query_vector=query_vector.tolist(),
            top_k=top_k,
        )

        if not results:
            print("\nNo matching intents found.")
            continue

        print(f"\nTop {len(results)} Matching Intents:\n")
        for index, result in enumerate(results, start=1):
            print(f"{index}. Intent: {result['intent_name']}")
            print(f"   Intent ID: {result['intent_id']}")
            print(f"   Similarity Score: {result['score']:.4f}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Qdrant intent ingestion and semantic search CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Load intents from JSON, generate embeddings, and upsert into Qdrant.",
    )
    ingest_parser.add_argument(
        "--intents-file",
        type=Path,
        default=INTENTS_PATH,
        help=f"Path to intents JSON file (default: {INTENTS_PATH}).",
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Start an interactive semantic intent search session.",
    )
    search_parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of top matching intents to display (default: {DEFAULT_TOP_K}).",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Ingest the latest intents and immediately start interactive search.",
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
        help=f"Number of top matching intents to display (default: {DEFAULT_TOP_K}).",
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
            run_ingest(embedding_service, store, intents_path=args.intents_file)
        elif args.command == "search":
            run_search(embedding_service, store, top_k=args.top_k)
        elif args.command == "run":
            run_ingest(embedding_service, store, intents_path=args.intents_file)
            run_search(embedding_service, store, top_k=args.top_k)
        return 0

    except (FileNotFoundError, ValueError, ConnectionError, RuntimeError) as exc:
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
