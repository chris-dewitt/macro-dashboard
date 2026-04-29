import os
from datetime import datetime

import pandas as pd
import pytest

HAWKISH_TEXT = (
    "The Committee decided to raise the target range for the federal funds rate. "
    "Inflation remains elevated and the Committee is strongly committed to returning "
    "inflation to its 2 percent objective."
)
DOVISH_TEXT = (
    "The Committee decided to maintain the target range for the federal funds rate "
    "to support maximum employment and to promote a return to 2 percent inflation "
    "over time with an accommodative stance."
)

MOCK_HAWKISH_RESULT = {
    "labels": ["hawkish monetary policy", "neutral monetary policy", "dovish monetary policy"],
    "scores": [0.80, 0.12, 0.08],
    "sequence": HAWKISH_TEXT[:100],
}
MOCK_DOVISH_RESULT = {
    "labels": ["dovish monetary policy", "neutral monetary policy", "hawkish monetary policy"],
    "scores": [0.75, 0.15, 0.10],
    "sequence": DOVISH_TEXT[:100],
}


@pytest.fixture(autouse=True)
def reset_classifier():
    import fomc_classifier
    fomc_classifier._classifier = None
    yield
    fomc_classifier._classifier = None


def test_classify_statement_returns_expected_keys(mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_HAWKISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    from fomc_classifier import classify_statement
    result = classify_statement(HAWKISH_TEXT)

    assert "label" in result
    assert "confidence" in result
    assert "scores" in result


def test_classify_statement_hawkish(mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_HAWKISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    from fomc_classifier import classify_statement
    result = classify_statement(HAWKISH_TEXT)

    assert result["label"] == "hawkish"


def test_classify_statement_dovish(mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_DOVISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    from fomc_classifier import classify_statement
    result = classify_statement(DOVISH_TEXT)

    assert result["label"] == "dovish"


def test_confidence_in_range(mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_HAWKISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    from fomc_classifier import classify_statement
    result = classify_statement(HAWKISH_TEXT)

    assert 0.0 <= result["confidence"] <= 1.0


def test_label_stripped_of_suffix(mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_HAWKISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    from fomc_classifier import classify_statement
    result = classify_statement(HAWKISH_TEXT)

    assert "monetary policy" not in result["label"]


def test_classify_all_statements_returns_dataframe(tmp_path, mocker):
    mock_clf = mocker.MagicMock(return_value=MOCK_HAWKISH_RESULT)
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    statements = [
        (datetime(2024, 1, 31), HAWKISH_TEXT),
        (datetime(2023, 12, 13), DOVISH_TEXT),
    ]
    cache = str(tmp_path / "fomc_classified.csv")

    from fomc_classifier import classify_all_statements
    df = classify_all_statements(statements, cache_path=cache)

    assert isinstance(df, pd.DataFrame)
    assert set(["date", "label", "confidence", "hawkish_score", "dovish_score", "neutral_score"]).issubset(df.columns)
    assert len(df) == 2
    assert os.path.exists(cache)


def test_classify_all_statements_uses_cache(tmp_path, mocker):
    cache = str(tmp_path / "fomc_classified.csv")
    cached_df = pd.DataFrame({
        "date": [datetime(2024, 1, 31)],
        "label": ["hawkish"],
        "confidence": [0.80],
        "hawkish_score": [0.80],
        "dovish_score": [0.08],
        "neutral_score": [0.12],
    })
    cached_df.to_csv(cache, index=False)

    mock_clf = mocker.MagicMock()
    mocker.patch("fomc_classifier.load_classifier", return_value=mock_clf)

    statements = [(datetime(2024, 1, 31), HAWKISH_TEXT)]
    from fomc_classifier import classify_all_statements
    classify_all_statements(statements, cache_path=cache)

    mock_clf.assert_not_called()
