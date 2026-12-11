import json
from pathlib import Path

from app.config import DEFAULT_DOMAIN, INTENTS_PATH
from app.embed_app import EmbeddingService

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = INTENTS_PATH


class IntentDocumentBuilder:
    """Loads, validates, formats, and embeds intent definitions from intents.json."""

    def __init__(
        self,
        data_path: Path | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        self.data_path = Path(data_path) if data_path is not None else DATA_PATH
        self._embedding_service = embedding_service

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = EmbeddingService()
        return self._embedding_service

    def _read_intents_payload(self) -> dict:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Intents file not found: '{self.data_path}'")

        try:
            with open(self.data_path, "r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{self.data_path}': {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("intents"), list):
            raise ValueError(
                f"Invalid intents schema in '{self.data_path}': "
                "expected a JSON object containing an 'intents' list."
            )
        return data

    def _validate_intent(self, intent: object, index: int, seen_ids: set[str]) -> tuple[dict | None, str | None]:
        if not isinstance(intent, dict):
            return None, f"Record #{index}: expected an object, got {type(intent).__name__}."

        for field in ("intent_id", "intent_name", "description"):
            value = intent.get(field)
            if not isinstance(value, str) or not value.strip():
                return None, f"Record #{index}: missing or invalid '{field}'."

        intent_id = intent["intent_id"].strip()
        if intent_id in seen_ids:
            return None, f"Record #{index}: duplicate intent_id '{intent_id}'."

        utterances = intent.get("sample_utterances")
        if not isinstance(utterances, list) or not utterances:
            return None, f"Record #{index} ({intent_id}): 'sample_utterances' must be a non-empty list."

        cleaned_utterances = [
            u.strip() for u in utterances if isinstance(u, str) and u.strip()
        ]
        if len(cleaned_utterances) != len(utterances):
            return None, (
                f"Record #{index} ({intent_id}): all items in 'sample_utterances' must be non-empty strings."
            )

        metadata = intent.get("metadata", {})
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            return None, f"Record #{index} ({intent_id}): 'metadata' must be an object."

        seen_ids.add(intent_id)
        normalized = {
            "intent_id": intent_id,
            "intent_name": intent["intent_name"].strip(),
            "description": intent["description"].strip(),
            "sample_utterances": cleaned_utterances,
            "metadata": metadata,
        }
        return normalized, None

    def load_validated_intents(self) -> tuple[list[dict], list[str], str]:
        """Load and validate intent records, returning (valid_intents, warnings, domain)."""
        data = self._read_intents_payload()
        raw_domain = data.get("domain")
        domain = (
            raw_domain.strip()
            if isinstance(raw_domain, str) and raw_domain.strip()
            else DEFAULT_DOMAIN
        )

        valid_intents: list[dict] = []
        warnings: list[str] = []
        seen_ids: set[str] = set()

        for index, raw_intent in enumerate(data["intents"], start=1):
            validated, warning = self._validate_intent(raw_intent, index, seen_ids)
            if warning:
                warnings.append(warning)
                continue
            valid_intents.append(validated)

        if not valid_intents:
            raise ValueError(
                f"No valid intent records found in '{self.data_path}'."
                + (f" Issues: {'; '.join(warnings)}" if warnings else "")
            )

        return valid_intents, warnings, domain

    def load_intents(self) -> list[dict]:
        """Load validated intent records from the configured intents JSON file."""
        valid_intents, _, _ = self.load_validated_intents()
        return valid_intents

    def build_document(self, intent: dict) -> str:
        """Convert an intent record into the text representation used for embedding."""
        utterances = "\n".join(
            f"- {utterance}"
            for utterance in intent["sample_utterances"]
        )

        return (
            f"Intent: {intent['intent_name']}\n"
            f"Description: {intent['description']}\n"
            f"Sample questions:\n{utterances}"
        )

   
    def build_representation_texts(self, intent: dict) -> list[dict]:
        """
        Create independent searchable representations for one intent.

        One description representation and one representation
        for each sample utterance.
        """
        representations = []

        # Representation 1: Intent description
        representations.append({
            "representation_id": f"{intent['intent_id']}::description",
            "representation_type": "description",
            "representation_index": 0,
            "text": (
                f"Intent: {intent['intent_name']}\n"
                f"Description: {intent['description']}"
            ),
        })

        # Representations 2..N: Individual sample utterances
        for index, utterance in enumerate(
            intent["sample_utterances"], start=1
        ):
            representations.append({
                "representation_id": (
                    f"{intent['intent_id']}::utterance::{index}"
                ),
                "representation_type": "sample_utterance",
                "representation_index": index,
                "text": utterance,
            })

        return representations

    def build_all_with_stats(self) -> tuple[list[dict], list[str]]:
        """
        Build independently embedded representations for all valid intents.
        Returns (representation_records, validation_warnings).
        """
        intents, warnings, domain = self.load_validated_intents()

        representations = []

        for intent in intents:
            intent_representations = self.build_representation_texts(intent)

            for representation in intent_representations:
                representations.append({
                    **representation,
                    "intent_id": intent["intent_id"],
                    "intent_name": intent["intent_name"],
                    "document": representation["text"],
                    "metadata": {
                        "domain": domain,
                        **intent["metadata"],
                    },
                })

        documents = [
            representation["text"]
            for representation in representations
        ]

        embeddings = self.embedding_service.generate_document_embeddings(
            documents
        )

        if len(embeddings) != len(representations):
            raise ValueError(
                "Embedding count mismatch: "
                f"expected {len(representations)}, "
                f"received {len(embeddings)}."
            )

        for representation, embedding in zip(representations, embeddings):
            representation["embedding"] = embedding.tolist()

        return representations, warnings


    def build_all(self) -> list[dict]:
        """Build embedded intent payloads for all valid intents."""
        results, _ = self.build_all_with_stats()
        return results


if __name__ == "__main__":
    builder = IntentDocumentBuilder()
    results = builder.build_all()

    print(f"\nTotal intents processed: {len(results)}")

    for result in results:
        print(
            f"{result['intent_id']} - "
            f"{result['intent_name']} - "
            f"Vector dimensions: {len(result['embedding'])}"
        )
