import json
import pandas as pd
from redisvl.utils.vectorize import HFTextVectorizer
from cache_service import FAQSemanticCache

with open("data/faqs.json", "r", encoding="utf-8") as f:
    faqs = json.load(f)

with open("data/test_set.json", "r", encoding="utf-8") as f:
    test_set = json.load(f)

# Load the embedding model once so the sweep runs in seconds
print("Loading embedding model...")
vectorizer = HFTextVectorizer(model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
summary_rows = []
negation_catches = []

for t in thresholds:
    cache = FAQSemanticCache(similarity_threshold=t,
                            name=f"faq_eval_{int(t * 100)}",
                            vectorizer=vectorizer,)
    cache.clear()
    cache.seed_faqs(faqs)

    hits = 0
    false_hits = 0
    latencies = []

    for item in test_set:
        res = cache.lookup(item["query"])
        latencies.append(res["latency_ms"])

        if res.get("reason") == "negation_guard" and t == 0.55:
            negation_catches.append((item["query"], res["matched_prompt"], res["similarity"]))

        if res["hit"]:
            hits += 1
            if res["faq_id"] != item["expected_id"]:
                false_hits += 1

    hit_rate = (hits / len(test_set)) * 100
    avg_latency = sum(latencies) / len(latencies)

    summary_rows.append({
        "Threshold": t,
        "Hits": hits,
        "Hit Rate (%)": round(hit_rate, 1),
        "False Hits": false_hits,
        "Avg Latency (ms)": round(avg_latency, 2),
    })

df = pd.DataFrame(summary_rows)
print("\n=== THRESHOLD SWEEP RESULTS ===")
print(df.to_markdown(index=False))

print("\n=== NEGATION GUARD EXAMPLES (at threshold 0.75) ===")
if negation_catches:
    for q, matched, sim in negation_catches[:5]:
        print(f"- Query: '{q}' | Blocked match: '{matched}' (sim={sim})")
else:
    print("No negation conflicts triggered above 0.75.")