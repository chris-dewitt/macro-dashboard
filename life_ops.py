"""
Life Ops: curated event source registry for the macro dashboard.

Loads sources from data/event_sources.json and exposes helpers for
filtering, listing, and fetching RSS feeds.
"""

import json
import pathlib
from dataclasses import dataclass, field
from typing import Optional
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET

_DATA_FILE = pathlib.Path(__file__).parent / "data" / "event_sources.json"


@dataclass
class EventSource:
    id: int
    name: str
    category: str
    url: str
    description: str
    tags: list[str]
    feed_url: Optional[str] = None


def load_sources() -> list[EventSource]:
    with open(_DATA_FILE) as f:
        raw = json.load(f)
    return [EventSource(**s) for s in raw["event_sources"]]


def load_categories() -> dict[str, str]:
    with open(_DATA_FILE) as f:
        raw = json.load(f)
    return raw["categories"]


def filter_by_category(sources: list[EventSource], category: str) -> list[EventSource]:
    return [s for s in sources if s.category == category]


def filter_by_tag(sources: list[EventSource], tag: str) -> list[EventSource]:
    return [s for s in sources if tag in s.tags]


def fetch_feed(source: EventSource, timeout: int = 10) -> list[dict]:
    """Fetch and parse RSS/Atom items from a source's feed_url. Returns raw item dicts."""
    if not source.feed_url or "{" in source.feed_url:
        return []

    try:
        req = urllib.request.Request(
            source.feed_url,
            headers={"User-Agent": "macro-dashboard/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read()
    except urllib.error.URLError:
        return []

    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items = []

    # RSS 2.0
    for item in root.findall(".//item"):
        items.append({
            "title": (item.findtext("title") or "").strip(),
            "link": (item.findtext("link") or "").strip(),
            "pubDate": (item.findtext("pubDate") or "").strip(),
            "description": (item.findtext("description") or "").strip(),
            "source": source.name,
        })

    # Atom
    if not items:
        for entry in root.findall(".//atom:entry", ns):
            link_el = entry.find("atom:link", ns)
            items.append({
                "title": (entry.findtext("atom:title", namespaces=ns) or "").strip(),
                "link": link_el.get("href", "") if link_el is not None else "",
                "pubDate": (entry.findtext("atom:updated", namespaces=ns) or "").strip(),
                "description": (entry.findtext("atom:summary", namespaces=ns) or "").strip(),
                "source": source.name,
            })

    return items


def print_sources(sources: list[EventSource] | None = None) -> None:
    if sources is None:
        sources = load_sources()
    cats = load_categories()
    by_cat: dict[str, list[EventSource]] = {}
    for s in sources:
        by_cat.setdefault(s.category, []).append(s)
    for cat, cat_sources in by_cat.items():
        print(f"\n{'='*60}")
        print(f"  {cats.get(cat, cat).upper()}")
        print(f"{'='*60}")
        for s in cat_sources:
            feed_note = f"  [RSS: {s.feed_url}]" if s.feed_url else ""
            print(f"\n  [{s.id:02d}] {s.name}")
            print(f"       {s.url}")
            print(f"       {s.description}")
            if feed_note:
                print(f"       {feed_note}")


if __name__ == "__main__":
    print_sources()
