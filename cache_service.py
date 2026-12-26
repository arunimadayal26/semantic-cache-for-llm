import os
import re
import time
from dotenv import load_dotenv
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import HFTextVectorizer

load_dotenv()

NEGATION_WORDS = {
    "not", "no", "never", "nahi", "nahin", "mat",
    "cant", "can't", "wont", "won't", "dont", "don't",
}

def has_negation(text: str) -> bool:
    words = set(re.findall(r"[a-zA-Z']+", text.lower()))
    return len(words.intersection(NEGATION_WORDS)) > 0

def has_user_specific_data(text: str) -> bool:
    if re.search(r"\b(ord|order)[-\s]?\d{4,}\b", text, re.IGNORECASE):
        return True
    if re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text):
        return True
    if re.search(r"\b\d{10}\b", text):
        return True
    return False


class FAQSemanticCache:
    def __init__(
        self,
        similarity_threshold: float = 0.65,
        ttl_seconds: int = 86400 * 7,
        name: str = "faq_cache",
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        vectorizer: HFTextVectorizer | None = None,
    ):
        self.similarity_threshold = similarity_threshold
        self.distance_threshold = round(1.0 - similarity_threshold, 4)
        self.ttl_seconds = ttl_seconds
        self.vectorizer = vectorizer if vectorizer is not None else HFTextVectorizer(model=model_name)
        self.cache = SemanticCache(
            name=name,
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
            distance_threshold=self.distance_threshold,
            vectorizer=self.vectorizer,
            ttl=ttl_seconds,
        )

    def clear(self):
        self.cache.clear()

    def store(self, query: str, response: str, faq_id: str = "llm_generated") -> bool:
        if has_user_specific_data(query) or has_user_specific_data(response):
            return False
        self.cache.store(
            prompt=query,
            response=response,
            metadata={"faq_id": faq_id},
        )
        return True

    def seed_faqs(self, faqs: list[dict]):
        for item in faqs:
            self.store(item["question"], item["answer"], faq_id=item["id"])

    def lookup(self, query: str) -> dict:
        start = time.perf_counter()

        if has_user_specific_data(query):
            return {"hit": False, "reason": "pii_skip", "latency_ms": (time.perf_counter() - start) * 1000}

        results = self.cache.check(
            prompt=query,
            return_fields=["prompt", "response", "metadata", "vector_distance"],
        )
        latency_ms = (time.perf_counter() - start) * 1000

        if not results:
            return {"hit": False, "reason": "miss", "latency_ms": latency_ms}

        match = results[0]
        cached_prompt = match["prompt"]
        distance = float(match["vector_distance"])
        similarity = 1.0 - distance

        # Negation guard
        if has_negation(query) != has_negation(cached_prompt):
            return {
                "hit": False,
                "reason": "negation_guard",
                "matched_prompt": cached_prompt,
                "similarity": round(similarity, 4),
                "latency_ms": latency_ms,
            }

        metadata = match.get("metadata") or {}
        faq_id = metadata.get("faq_id", "unknown") if isinstance(metadata, dict) else "unknown"

        return {
            "hit": True,
            "reason": "cache_hit",
            "response": match["response"],
            "matched_prompt": cached_prompt,
            "faq_id": faq_id,
            "similarity": round(similarity, 4),
            "latency_ms": latency_ms,
        }