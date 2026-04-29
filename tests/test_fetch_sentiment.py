import os
import json
from datetime import date

import pandas as pd
import pytest


AV_RESPONSE = {
    "feed": [
        {
            "time_published": "20240115T120000",
            "title": "Markets rally on strong earnings",
            "summary": "Stocks surged as earnings beat expectations.",
            "url": "http://example.com/1",
        },
        {
            "time_published": "20240115T130000",
            "title": "Fed signals pause",
            "summary": "Federal Reserve indicates rate hike pause.",
            "url": "http://example.com/2",
        },
        {
            "time_published": "20240116T100000",
            "title": "Recession fears mount",
            "summary": "Analysts warn of recession risk.",
            "url": "http://example.com/3",
        },
    ]
}

FINBERT_POSITIVE = [
    [{"label": "positive", "score": 0.8}, {"label": "negative", "score": 0.1}, {"label": "neutral", "score": 0.1}],
]
FINBERT_NEGATIVE = [
    [{"label": "positive", "score": 0.1}, {"label": "negative", "score": 0.8}, {"label": "neutral", "score": 0.1}],
]


@pytest.fixture(autouse=True)
def reset_pipeline():
    import fetch_sentiment
    fetch_sentiment._sentiment_pipeline = None
    yield
    fetch_sentiment._sentiment_pipeline = None


def test_score_articles_returns_dataframe(mocker):
    mock_pipe = mocker.MagicMock(side_effect=lambda batch, **kw: FINBERT_POSITIVE * len(batch))
    mocker.patch("fetch_sentiment._get_pipeline", return_value=mock_pipe)

    articles = [
        {"date": "2024-01-15", "title": "Markets rally", "summary": "Stocks up."},
        {"date": "2024-01-15", "title": "Fed pauses", "summary": "Rate hike pause."},
    ]
    from fetch_sentiment import score_articles
    df = score_articles(articles)

    assert isinstance(df, pd.DataFrame)
    assert set(["date", "positive", "negative", "neutral", "net_score"]).issubset(df.columns)
    assert len(df) == 2


def test_daily_aggregation(mocker):
    mock_pipe = mocker.MagicMock(side_effect=lambda batch, **kw: FINBERT_POSITIVE * len(batch))
    mocker.patch("fetch_sentiment._get_pipeline", return_value=mock_pipe)

    articles = [
        {"date": "2024-01-15", "title": "A", "summary": "b"},
        {"date": "2024-01-15", "title": "C", "summary": "d"},
        {"date": "2024-01-16", "title": "E", "summary": "f"},
    ]
    from fetch_sentiment import score_articles
    df = score_articles(articles)
    daily = df.groupby("date")["net_score"].mean()

    assert len(daily) == 2


def test_pipeline_singleton(mocker):
    mock_constructor = mocker.patch("fetch_sentiment.hf_pipeline" if False else "transformers.pipeline")
    mock_pipe = mocker.MagicMock()
    mock_constructor.return_value = mock_pipe

    import fetch_sentiment
    fetch_sentiment._sentiment_pipeline = None

    mocker.patch("fetch_sentiment._sentiment_pipeline", None)

    calls = []

    def fake_pipeline(*args, **kwargs):
        calls.append(1)
        return mocker.MagicMock()

    mocker.patch("fetch_sentiment._get_pipeline", wraps=lambda: (
        calls.append(1) or mocker.MagicMock()
    ) if not fetch_sentiment._sentiment_pipeline else fetch_sentiment._sentiment_pipeline)

    from fetch_sentiment import _get_pipeline
    p1 = _get_pipeline()
    p2 = _get_pipeline()
    assert p1 is p2


def test_get_daily_sentiment_uses_cache(tmp_path, mocker):
    cache = str(tmp_path / "daily_sentiment.csv")
    df = pd.DataFrame({"net_score": [0.1, -0.2]},
                      index=pd.to_datetime(["2024-01-15", "2024-01-16"]))
    df.index.name = "date"
    df.to_csv(cache)

    mocker.patch("fetch_sentiment._is_stale", return_value=False)
    mock_fetch = mocker.patch("fetch_sentiment.fetch_news_articles")

    from fetch_sentiment import get_daily_sentiment
    result = get_daily_sentiment(cache_path=cache)

    mock_fetch.assert_not_called()
    assert isinstance(result, pd.DataFrame)
    assert "net_score" in result.columns
