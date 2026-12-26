import csv
import json
import os
import time
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from dotenv import load_dotenv
from cache_service import FAQSemanticCache

load_dotenv()

app = FastAPI(title="Semantic FAQ Cache API")
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

CHOSEN_THRESHOLD = 0.65
cache = FAQSemanticCache(similarity_threshold=CHOSEN_THRESHOLD)

# Seed the 30 base FAQs on startup
with open("data/faqs.json", "r", encoding="utf-8") as f:
    faqs = json.load(f)
cache.seed_faqs(faqs)

LOG_FILE = "logs/requests.csv"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["question", "hit", "reason", "similarity", "latency_ms", "tokens_used"]
        )


class QueryRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_faq(req: QueryRequest):
    start = time.perf_counter()
    res = cache.lookup(req.question)

    if res["hit"]:
        answer = res["response"]
        tokens = 0
    else:
        llm_resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"Answer this e-commerce customer support question in 1-2 concise sentences: {req.question}",
        )
        answer = llm_resp.text
        tokens = getattr(llm_resp.usage_metadata, "total_token_count", 0) or 0
        cache.store(req.question, answer)

    total_ms = round((time.perf_counter() - start) * 1000, 2)

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            req.question,
            res["hit"],
            res["reason"],
            res.get("similarity", ""),
            total_ms,
            tokens,
        ])

    return {
        "answer": answer,
        "cache_hit": res["hit"],
        "reason": res["reason"],
        "similarity": res.get("similarity"),
        "matched_prompt": res.get("matched_prompt"),
        "latency_ms": total_ms,
        "tokens_used": tokens,
    }