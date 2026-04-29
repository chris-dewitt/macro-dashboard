import os
import logging
import time
from datetime import datetime, timedelta

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

AV_BASE = "https://www.alphavantage.co/query"
CACHE_DIR_RAW = "data/raw"
CACHE_DIR_PROC = "data/processed"
CACHE_TTL_HOURS = 24

_sentiment_pipeline = None


def _get_pipeline():
    global _sentiment_pipeline
    if _sentiment_pipeline is None:
        from transformers import pipeline as hf_pipeline
        _sentiment_pipeline = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            top_k=None,
        )
    return _sentiment_pipeline


def _is_stale(path: str, hours: int = CACHE_TTL_HOURS) -> bool:
    if not os.path.exists(path):
        return True
    age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
    return age > timedelta(hours=hours)


def fetch_news_articles(
    ticker: str = "MARKET",
    limit: int = 200,
    from_date: str | None = None,
) -> list[dict]:
    os.makedirs(CACHE_DIR_RAW, exist_ok=True)
    date_tag = from_date or datetime.now().strftime("%Y%m%d")
    cache = os.path.join(CACHE_DIR_RAW, f"sentiment_{ticker}_{date_tag}.json")

    if not _is_stale(cache):
        import json
        with open(cache) as f:
            return json.load(f)

    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        raise EnvironmentError("ALPHAVANTAGE_API_KEY not set in environment or .env file")

    params = {
        "function": "NEWS_SENTIMENT",
        "topics": "financial_markets",
        "limit": limit,
        "apikey": api_key,
    }
    if from_date:
        params["time_from"] = from_date.replace("-", "") + "T0000"

    resp = requests.get(AV_BASE, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    articles = []
    for item in data.get("feed", []):
        pub = item.get("time_published", "")
        try:
            date = datetime.strptime(pub[:8], "%Y%m%d").date().isoformat()
        except ValueError:
            continue
        articles.append({
            "date": date,
            "title": item.get("title", ""),
            "summary": item.get("summary", ""),
            "url": item.get("url", ""),
        })

    import json
    with open(cache, "w") as f:
        json.dump(articles, f)

    time.sleep(12)  # Alpha Vantage free tier: 5 req/min
    return articles


def score_articles(articles: list[dict]) -> pd.DataFrame:
    pipe = _get_pipeline()
    texts = [f"{a['title']}. {a['summary']}"[:512] for a in articles]
    records = []
    batch_size = 16

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = pipe(batch, truncation=True, max_length=512)
        for article, result in zip(articles[i : i + batch_size], results):
            scores = {item["label"].lower(): item["score"] for item in result}
            records.append({
                "date": article["date"],
                "positive": scores.get("positive", 0.0),
                "negative": scores.get("negative", 0.0),
                "neutral": scores.get("neutral", 0.0),
                "net_score": scores.get("positive", 0.0) - scores.get("negative", 0.0),
            })

    return pd.DataFrame(records)


def get_daily_sentiment(
    from_date: str = "2023-01-01",
    cache_path: str = "data/processed/daily_sentiment.csv",
) -> pd.DataFrame:
    os.makedirs(CACHE_DIR_PROC, exist_ok=True)

    if not _is_stale(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    articles = fetch_news_articles(from_date=from_date)
    if not articles:
        return pd.DataFrame(columns=["net_score"])

    scored = score_articles(articles)
    scored["date"] = pd.to_datetime(scored["date"])
    daily = scored.groupby("date")["net_score"].mean().rename("net_score")
    daily.index.name = "date"
    daily.to_frame().to_csv(cache_path)
    return daily.to_frame()
