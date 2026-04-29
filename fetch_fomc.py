import os
import pickle
import logging
import re
import time
from datetime import datetime, timedelta

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

CALENDARS_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
BASE_URL = "https://www.federalreserve.gov"
CACHE_DIR = "data/raw"
CACHE_TTL_DAYS = 7
STATEMENT_PATTERN = re.compile(r"/monetarypolicy/(\d{8})\w*\.htm")

_SESSION = None


def _session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
        _SESSION.headers.update({"User-Agent": "Mozilla/5.0 (research bot)"})
    return _SESSION


def _cache_path(cache_path: str) -> str:
    return cache_path


def _is_stale(path: str, days: int = CACHE_TTL_DAYS) -> bool:
    if not os.path.exists(path):
        return True
    age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))
    return age > timedelta(days=days)


def _get_with_retry(url: str, retries: int = 3) -> requests.Response:
    last_exc = None
    for attempt in range(retries):
        try:
            resp = _session().get(url, timeout=30)
            if resp.status_code in (429, 503):
                time.sleep(5)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(5)
    raise RuntimeError(f"Failed to GET {url}") from last_exc


def _parse_statement_html(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    content = (
        soup.find("div", id="content")
        or soup.find("div", class_=re.compile(r"col-xs-12"))
        or soup.find("div", class_="panel-default")
        or soup.body
    )
    text = content.get_text(separator=" ") if content else soup.get_text(separator=" ")
    return " ".join(text.split())


def _statement_links(start_year: int) -> list[tuple[datetime, str]]:
    resp = _get_with_retry(CALENDARS_URL)
    soup = BeautifulSoup(resp.text, "lxml")
    results = []
    seen = set()

    for a in soup.find_all("a", href=True):
        href = a["href"]
        m = STATEMENT_PATTERN.search(href)
        if not m:
            continue
        date_str = m.group(1)
        try:
            date = datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            continue
        if date.year < start_year or href in seen:
            continue
        seen.add(href)
        full_url = BASE_URL + href if href.startswith("/") else href
        results.append((date, full_url))

    return sorted(results, key=lambda x: x[0])


def fetch_fomc_statements(
    start_year: int = 2000,
    cache_path: str = "data/raw/fomc_statements.pkl",
) -> list[tuple[datetime, str]]:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if not _is_stale(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    links = _statement_links(start_year)
    statements = []

    for date, url in links:
        raw_path = os.path.join(CACHE_DIR, f"fomc_raw_{date.strftime('%Y%m%d')}.html")
        if os.path.exists(raw_path):
            with open(raw_path, "r", encoding="utf-8") as f:
                html = f.read()
        else:
            try:
                resp = _get_with_retry(url)
                html = resp.text
                with open(raw_path, "w", encoding="utf-8") as f:
                    f.write(html)
            except Exception as exc:
                logger.warning("Could not fetch %s: %s", url, exc)
                continue

        text = _parse_statement_html(html)
        if len(text) > 100:
            statements.append((date, text))

    with open(cache_path, "wb") as f:
        pickle.dump(statements, f)

    logger.info("Fetched %d FOMC statements", len(statements))
    return statements
