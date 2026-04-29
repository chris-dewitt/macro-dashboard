import os
import time
import logging
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

SERIES = ["UNRATE", "CPIAUCSL", "GDP", "T10Y2Y", "VIXCLS", "NAPM"]
CACHE_DIR = "data/raw"
CACHE_TTL_HOURS = 24


def _fred_client():
    from fredapi import Fred
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError("FRED_API_KEY not set in environment or .env file")
    return Fred(api_key=api_key)


def _cache_path(series_id: str) -> str:
    return os.path.join(CACHE_DIR, f"fred_{series_id}.csv")


def _is_stale(path: str) -> bool:
    if not os.path.exists(path):
        return True
    age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
    return age > timedelta(hours=CACHE_TTL_HOURS)


def fetch_indicator(series_id: str, start: str = "2000-01-01") -> pd.Series:
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = _cache_path(series_id)

    if not _is_stale(cache):
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        return df["value"]

    fred = _fred_client()
    last_exc = None
    for attempt in range(3):
        try:
            series = fred.get_series(series_id, observation_start=start)
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"Failed to fetch {series_id} after 3 attempts") from last_exc

    series.name = "value"
    series.index.name = "date"
    series.to_frame().to_csv(cache)
    logger.info("Fetched and cached %s (%d rows)", series_id, len(series))
    return series


def fetch_all_macro(start: str = "2000-01-01") -> pd.DataFrame:
    frames = {}
    for sid in SERIES:
        try:
            frames[sid] = fetch_indicator(sid, start=start)
        except Exception as exc:
            logger.warning("Skipping %s: %s", sid, exc)

    if not frames:
        raise RuntimeError("No FRED series could be fetched")

    df = pd.DataFrame(frames)
    df.index = pd.to_datetime(df.index)
    df = df.resample("ME").last().ffill()
    return df
