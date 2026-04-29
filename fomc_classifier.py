import os
import logging
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = "data/processed"
CANDIDATE_LABELS = [
    "hawkish monetary policy",
    "dovish monetary policy",
    "neutral monetary policy",
]
LABEL_MAP = {
    "hawkish monetary policy": "hawkish",
    "dovish monetary policy": "dovish",
    "neutral monetary policy": "neutral",
}
MAX_WORDS = 800

_classifier = None


def load_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline as hf_pipeline
        _classifier = hf_pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
        )
    return _classifier


def _truncate(text: str, max_words: int = MAX_WORDS) -> str:
    words = text.split()
    return " ".join(words[:max_words])


def classify_statement(text: str) -> dict:
    clf = load_classifier()
    truncated = _truncate(text)
    result = clf(truncated, candidate_labels=CANDIDATE_LABELS)

    scores = {
        LABEL_MAP[label]: float(score)
        for label, score in zip(result["labels"], result["scores"])
    }
    top_label = LABEL_MAP[result["labels"][0]]
    confidence = float(result["scores"][0])

    return {"label": top_label, "confidence": confidence, "scores": scores}


def classify_all_statements(
    statements: list[tuple[datetime, str]],
    cache_path: str = "data/processed/fomc_classified.csv",
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(cache_path):
        cached = pd.read_csv(cache_path, parse_dates=["date"])
        cached_dates = set(cached["date"].dt.strftime("%Y-%m-%d"))
        new_statements = [
            (d, t) for d, t in statements
            if d.strftime("%Y-%m-%d") not in cached_dates
        ]
        if not new_statements:
            return cached
    else:
        cached = None
        new_statements = statements

    records = []
    for date, text in new_statements:
        try:
            result = classify_statement(text)
            records.append({
                "date": date,
                "label": result["label"],
                "confidence": result["confidence"],
                "hawkish_score": result["scores"].get("hawkish", 0.0),
                "dovish_score": result["scores"].get("dovish", 0.0),
                "neutral_score": result["scores"].get("neutral", 0.0),
            })
        except Exception as exc:
            logger.warning("Failed to classify statement for %s: %s", date, exc)

    new_df = pd.DataFrame(records)
    if cached is not None and not new_df.empty:
        combined = pd.concat([cached, new_df], ignore_index=True)
    elif cached is not None:
        combined = cached
    else:
        combined = new_df

    combined = combined.sort_values("date").reset_index(drop=True)
    combined.to_csv(cache_path, index=False)
    return combined
