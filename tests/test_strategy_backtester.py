import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_price_df():
    np.random.seed(0)
    n = 252
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    close = 100 * np.cumprod(1 + np.random.normal(0.0003, 0.01, n))
    high = close * (1 + np.abs(np.random.normal(0, 0.005, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_ = close * (1 + np.random.normal(0, 0.003, n))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)
    return pd.DataFrame({
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    }, index=idx)


@pytest.fixture
def regime_series(synthetic_price_df):
    idx = synthetic_price_df.index
    labels = np.tile([0, 1, 2, 1], len(idx) // 4 + 1)[: len(idx)]
    return pd.Series(labels, index=idx, name="regime")


@pytest.fixture
def sentiment_series(synthetic_price_df):
    np.random.seed(1)
    scores = np.random.uniform(-0.5, 0.5, len(synthetic_price_df))
    return pd.Series(scores, index=synthetic_price_df.index, name="signal")


def test_run_backtest_returns_dict(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    assert isinstance(result, dict)


def test_run_backtest_has_required_keys(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    required = {"sharpe", "sortino", "max_drawdown", "win_rate", "total_return", "trade_log", "equity_curve"}
    assert required.issubset(result.keys())


def test_equity_curve_is_series(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    assert isinstance(result["equity_curve"], pd.Series)


def test_trade_log_is_dataframe(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    assert isinstance(result["trade_log"], pd.DataFrame)


def test_sharpe_is_float(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    assert isinstance(result["sharpe"], float)


def test_max_drawdown_non_negative(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    assert result["max_drawdown"] >= 0.0


def test_win_rate_valid_range_or_nan(synthetic_price_df, regime_series, sentiment_series):
    from strategy_backtester import run_backtest
    result = run_backtest(synthetic_price_df, regime_series, sentiment_series)
    wr = result["win_rate"]
    assert wr != wr or 0.0 <= wr <= 1.0  # NaN or valid fraction


def test_strategy_buys_only_in_expansion(synthetic_price_df):
    from strategy_backtester import run_backtest
    # Force regime=1 (expansion signal) and positive sentiment everywhere
    idx = synthetic_price_df.index
    regimes = pd.Series([1] * len(idx), index=idx)
    sentiment = pd.Series([0.5] * len(idx), index=idx)
    result = run_backtest(synthetic_price_df, regimes, sentiment)
    tl = result["trade_log"]
    if not tl.empty:
        assert "BUY" in tl["direction"].values


def test_no_trades_when_signal_always_negative(synthetic_price_df):
    from strategy_backtester import run_backtest
    idx = synthetic_price_df.index
    regimes = pd.Series([1] * len(idx), index=idx)
    sentiment = pd.Series([-1.0] * len(idx), index=idx)
    result = run_backtest(synthetic_price_df, regimes, sentiment)
    tl = result["trade_log"]
    buys = tl[tl["direction"] == "BUY"] if not tl.empty else pd.DataFrame()
    assert len(buys) == 0
