import os
import time
import pandas as pd
import pytest


@pytest.fixture
def mock_fred_series():
    idx = pd.date_range("2020-01-01", periods=24, freq="MS")
    return pd.Series([1.0] * 24, index=idx)


def test_fetch_indicator_writes_cache(tmp_path, mocker, mock_fred_series):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mock_fred = mocker.MagicMock()
    mock_fred.get_series.return_value = mock_fred_series
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)

    from fetch_macro import fetch_indicator
    result = fetch_indicator("UNRATE")

    assert isinstance(result, pd.Series)
    assert len(result) == 24
    cache = tmp_path / "fred_UNRATE.csv"
    assert cache.exists()


def test_fetch_indicator_uses_cache(tmp_path, mocker, mock_fred_series):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mock_fred = mocker.MagicMock()
    mock_fred.get_series.return_value = mock_fred_series
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)

    from fetch_macro import fetch_indicator
    fetch_indicator("UNRATE")
    fetch_indicator("UNRATE")

    assert mock_fred.get_series.call_count == 1


def test_fetch_indicator_stale_cache_refetches(tmp_path, mocker, mock_fred_series):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mock_fred = mocker.MagicMock()
    mock_fred.get_series.return_value = mock_fred_series
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)
    mocker.patch("fetch_macro._is_stale", return_value=True)

    from fetch_macro import fetch_indicator
    fetch_indicator("UNRATE")
    fetch_indicator("UNRATE")

    assert mock_fred.get_series.call_count == 2


def test_fetch_indicator_retries_on_failure(tmp_path, mocker, mock_fred_series):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mocker.patch("fetch_macro._is_stale", return_value=True)
    mocker.patch("time.sleep")

    mock_fred = mocker.MagicMock()
    mock_fred.get_series.side_effect = [Exception("timeout"), Exception("timeout"), mock_fred_series]
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)

    from fetch_macro import fetch_indicator
    result = fetch_indicator("UNRATE")

    assert mock_fred.get_series.call_count == 3
    assert isinstance(result, pd.Series)


def test_fetch_indicator_raises_after_three_failures(tmp_path, mocker):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mocker.patch("fetch_macro._is_stale", return_value=True)
    mocker.patch("time.sleep")

    mock_fred = mocker.MagicMock()
    mock_fred.get_series.side_effect = Exception("api error")
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)

    from fetch_macro import fetch_indicator
    with pytest.raises(RuntimeError, match="3 attempts"):
        fetch_indicator("UNRATE")


def test_fetch_all_macro_returns_dataframe(tmp_path, mocker, mock_fred_series):
    mocker.patch("fetch_macro.CACHE_DIR", str(tmp_path))
    mock_fred = mocker.MagicMock()
    mock_fred.get_series.return_value = mock_fred_series
    mocker.patch("fetch_macro._fred_client", return_value=mock_fred)

    from fetch_macro import fetch_all_macro
    df = fetch_all_macro()

    assert isinstance(df, pd.DataFrame)
    assert isinstance(df.index, pd.DatetimeIndex)
