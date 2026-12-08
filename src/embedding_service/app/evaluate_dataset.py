
import json
from pathlib import Path

BASE_DIR = Path(__file__).absolute().parent.parent

INTENTS_PATH = BASE_DIR / "data" / "intents.json"
QUERIES_PATH = BASE_DIR / "data" / "test_queries.json"


with open(INTENTS_PATH, encoding="utf-8") as file:
    intents_data = json.load(file)

with open(QUERIES_PATH, encoding="utf-8") as file:
    queries_data = json.load(file)

intent_ids = {
    intent["intent_id"]
    for intent in intents_data["intents"]
}

queries = queries_data["test_queries"]

invalid_queries = [
    query for query in queries
    if query["expected_intent_id"] not in intent_ids
]

print("Dataset validation")
print("------------------")
print(f"Total intents: {len(intent_ids)}")
print(f"Total test queries: {len(queries)}")
print(f"Invalid expected intents: {len(invalid_queries)}")

if invalid_queries:
    for query in invalid_queries:
        print(query["query_id"], query["expected_intent_id"])
else:
    print("Validation successful.")
