import logging

import numpy as np
import pandas as pd
import backtrader as bt

logger = logging.getLogger(__name__)


class MacroData(bt.feeds.PandasData):
    lines = ("regime", "signal",)
    params = (
        ("regime", -1),
        ("signal", -1),
    )


class MacroSentEventStrategy(bt.Strategy):
    params = dict(
        regime_col="regime",
        signal_col="signal",
        atr_multiplier=2.0,
        risk_fraction=0.02,
        profit_target_multiplier=2.0,
    )

    def __init__(self):
        self.regime = self.datas[0].lines[self.params.regime_col]
        self.signal = self.datas[0].lines[self.params.signal_col]
        self.atr = bt.indicators.ATR(self.datas[0], period=14)
        self._trade_log = []
        self._bracket_orders = None

    def _calc_size(self) -> int:
        cash = self.broker.getcash()
        stop_distance = self.params.atr_multiplier * self.atr[0]
        if stop_distance <= 0:
            return 0
        risk_amount = cash * self.params.risk_fraction
        return max(1, int(risk_amount / stop_distance))

    def next(self):
        if not self.position:
            if self.regime[0] == 1 and self.signal[0] > 0:
                entry = self.data.close[0]
                stop = entry - self.params.atr_multiplier * self.atr[0]
                limit = entry + self.params.profit_target_multiplier * self.params.atr_multiplier * self.atr[0]
                size = self._calc_size()
                if size > 0:
                    self._bracket_orders = self.buy_bracket(
                        size=size,
                        stopprice=stop,
                        limitprice=limit,
                    )
        else:
            if self.signal[0] < 0 and self._bracket_orders:
                for o in self._bracket_orders:
                    self.cancel(o)
                self._bracket_orders = None
                self.close()

    def notify_order(self, order):
        if order.status == order.Completed:
            direction = "BUY" if order.isbuy() else "SELL"
            self._trade_log.append({
                "date": self.datas[0].datetime.date(0).isoformat(),
                "direction": direction,
                "price": round(order.executed.price, 4),
                "size": order.executed.size,
                "value": round(order.executed.value, 2),
                "commission": round(order.executed.comm, 4),
            })
            logger.debug(
                "%s %s: %.4f x %d @ %.4f",
                self.datas[0].datetime.date(0),
                direction,
                order.executed.price,
                order.executed.size,
                order.executed.value,
            )
        elif order.status in (order.Canceled, order.Margin, order.Rejected):
            logger.warning("Order %s: %s", order.ref, order.getstatusname())


def run_backtest(
    price_df: pd.DataFrame,
    regime_series: pd.Series,
    sentiment_series: pd.Series,
    start_cash: float = 100_000.0,
    commission: float = 0.001,
    atr_multiplier: float = 2.0,
    risk_fraction: float = 0.02,
) -> dict:
    combined = price_df.copy()
    combined["regime"] = regime_series.reindex(combined.index).ffill().fillna(0)
    combined["signal"] = sentiment_series.reindex(combined.index).ffill().fillna(0.0)
    combined = combined.dropna(subset=["open", "high", "low", "close", "volume"])

    feed = MacroData(
        dataname=combined,
        open="open",
        high="high",
        low="low",
        close="close",
        volume="volume",
        openinterest=-1,
        regime="regime",
        signal="signal",
    )

    cerebro = bt.Cerebro()
    cerebro.adddata(feed)
    cerebro.addstrategy(
        MacroSentEventStrategy,
        atr_multiplier=atr_multiplier,
        risk_fraction=risk_fraction,
    )
    cerebro.broker.setcash(start_cash)
    cerebro.broker.setcommission(commission=commission)
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe", riskfreerate=0.04)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="time_return")

    results = cerebro.run()
    strat = results[0]

    sharpe_raw = strat.analyzers.sharpe.get_analysis().get("sharperatio")
    sharpe = float(sharpe_raw) if sharpe_raw is not None else float("nan")

    dd_analysis = strat.analyzers.drawdown.get_analysis()
    max_drawdown = float(dd_analysis.get("max", {}).get("drawdown", 0.0))

    time_returns = strat.analyzers.time_return.get_analysis()
    returns = np.array(list(time_returns.values()), dtype=float)
    downside = returns[returns < 0]
    downside_std = downside.std() if len(downside) > 1 else np.nan
    mean_return = returns.mean() if len(returns) > 0 else np.nan
    sortino = float((mean_return / downside_std) * np.sqrt(252)) if downside_std and downside_std > 0 else float("nan")

    equity_curve = pd.Series(
        {date: (1 + ret) for date, ret in time_returns.items()}
    ).cumprod() * start_cash
    equity_curve.index = pd.to_datetime(list(time_returns.keys()))

    trade_log = pd.DataFrame(strat._trade_log)
    win_rate = _compute_win_rate(trade_log)

    final_value = cerebro.broker.getvalue()
    total_return = (final_value - start_cash) / start_cash

    return {
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "total_return": total_return,
        "trade_log": trade_log,
        "equity_curve": equity_curve,
    }


def _compute_win_rate(trade_log: pd.DataFrame) -> float:
    if trade_log.empty:
        return float("nan")
    buys = trade_log[trade_log["direction"] == "BUY"].reset_index(drop=True)
    sells = trade_log[trade_log["direction"] == "SELL"].reset_index(drop=True)
    n = min(len(buys), len(sells))
    if n == 0:
        return float("nan")
    wins = sum(
        sells.loc[i, "price"] > buys.loc[i, "price"] for i in range(n)
    )
    return wins / n
