import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Macro-Sentiment Dashboard", layout="wide")

REGIME_COLORS = {0: "rgba(0,200,100,0.15)", 1: "rgba(180,180,180,0.15)", 2: "rgba(220,50,50,0.15)"}
REGIME_NAMES = {0: "Expansion", 1: "Neutral", 2: "Contraction"}
FOMC_COLORS = {"hawkish": "#d32f2f", "dovish": "#388e3c", "neutral": "#757575"}


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_macro():
    from fetch_macro import fetch_all_macro
    return fetch_all_macro()


@st.cache_data(ttl=3600)
def load_regimes(macro_key: str):
    from fetch_macro import fetch_all_macro
    from regime_model import predict_regimes
    return predict_regimes(fetch_all_macro())


@st.cache_data(ttl=3600)
def load_fomc_statements():
    from fetch_fomc import fetch_fomc_statements
    return fetch_fomc_statements()


@st.cache_data(ttl=3600)
def load_fomc_classifications():
    from fetch_fomc import fetch_fomc_statements
    from fomc_classifier import classify_all_statements
    return classify_all_statements(fetch_fomc_statements())


@st.cache_resource
def load_fomc_classifier_model():
    from fomc_classifier import load_classifier
    return load_classifier()


@st.cache_data(ttl=3600)
def load_sentiment(from_date: str = "2023-01-01"):
    from fetch_sentiment import get_daily_sentiment
    return get_daily_sentiment(from_date=from_date)


@st.cache_resource
def load_sentiment_pipeline():
    from fetch_sentiment import _get_pipeline
    return _get_pipeline()


@st.cache_data(ttl=3600)
def load_market_data(ticker: str, start: str, end: str):
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    df.columns = [c.lower() if isinstance(c, str) else c[0].lower() for c in df.columns]
    return df


@st.cache_data(ttl=600)
def run_cached_backtest(atr_multiplier: float, risk_fraction: float, start_cash: float):
    from strategy_backtester import run_backtest
    from fetch_macro import fetch_all_macro
    from regime_model import predict_regimes
    from fetch_sentiment import get_daily_sentiment

    macro_df = fetch_all_macro()
    regimes = predict_regimes(macro_df)
    sentiment_df = get_daily_sentiment()
    sentiment = sentiment_df["net_score"] if "net_score" in sentiment_df.columns else pd.Series(dtype=float)

    start = str(regimes.index.min().date())
    end = str(regimes.index.max().date())
    market = load_market_data("SPY", start, end)
    if market.empty:
        return None

    return run_backtest(
        market, regimes, sentiment,
        start_cash=start_cash,
        atr_multiplier=atr_multiplier,
        risk_fraction=risk_fraction,
    )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _add_regime_bands(fig: go.Figure, regimes: pd.Series, row: int = 1) -> None:
    dates = regimes.index.tolist()
    if not dates:
        return
    cur_regime = int(regimes.iloc[0])
    start_date = dates[0]
    for i in range(1, len(dates)):
        regime = int(regimes.iloc[i])
        if regime != cur_regime or i == len(dates) - 1:
            end_date = dates[i]
            fig.add_vrect(
                x0=start_date, x1=end_date,
                fillcolor=REGIME_COLORS.get(cur_regime, "rgba(0,0,0,0.05)"),
                layer="below", line_width=0,
            )
            cur_regime = regime
            start_date = end_date


def _metric_card(col, label: str, value) -> None:
    if value != value:
        col.metric(label, "N/A")
    else:
        col.metric(label, f"{value:.2f}")


# ── Layout ─────────────────────────────────────────────────────────────────────

st.title("Macro-Sentiment Options Strategy Dashboard")
tab_regime, tab_fomc, tab_sentiment, tab_strategy = st.tabs(
    ["Macro Regime", "FOMC Decoder", "Sentiment", "Strategy Simulator"]
)

# ── Tab 1: Macro Regime ────────────────────────────────────────────────────────
with tab_regime:
    st.header("Macro Regime Classification")
    with st.spinner("Loading macro data…"):
        try:
            macro_df = load_macro()
            regimes = load_regimes("default")
        except Exception as e:
            st.warning(f"Could not load macro data: {e}")
            st.stop()

    current_regime = int(regimes.iloc[-1])
    changes = (regimes != regimes.shift()).to_numpy().nonzero()[0]
    last_change_date = regimes.index[changes[-1]].strftime("%b %Y") if len(changes) else "—"

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Regime", REGIME_NAMES[current_regime])
    c2.metric("Regime Since", last_change_date)
    c3.metric("Latest Data", macro_df.index[-1].strftime("%b %Y"))

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    _add_regime_bands(fig, regimes)

    if "GDP" in macro_df.columns:
        gdp_growth = macro_df["GDP"].pct_change(3) * 100
        fig.add_trace(go.Bar(x=gdp_growth.index, y=gdp_growth, name="GDP QoQ %", opacity=0.6), secondary_y=False)

    if "UNRATE" in macro_df.columns:
        fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["UNRATE"], name="Unemployment %",
                                 line=dict(color="navy")), secondary_y=False)

    if "T10Y2Y" in macro_df.columns:
        fig.add_trace(go.Scatter(x=macro_df.index, y=macro_df["T10Y2Y"], name="10Y-2Y Spread",
                                 line=dict(color="orange", dash="dot")), secondary_y=True)
        fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)

    fig.update_layout(title="Macro Indicators with Regime Bands", height=480, legend=dict(orientation="h"))
    fig.update_yaxes(title_text="GDP Growth / Unemployment (%)", secondary_y=False)
    fig.update_yaxes(title_text="Yield Spread (pp)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Regime legend"):
        for code, name in REGIME_NAMES.items():
            desc = {
                0: "Low unemployment, positive yield curve, low VIX",
                1: "Transitional / mixed signals",
                2: "High unemployment, inverted yield curve, elevated VIX",
            }[code]
            st.markdown(f"**{name}** — {desc}")

# ── Tab 2: FOMC Decoder ────────────────────────────────────────────────────────
with tab_fomc:
    st.header("FOMC Decoder")
    with st.spinner("Loading FOMC statements (first run downloads NLP model ~1.6 GB)…"):
        try:
            load_fomc_classifier_model()
            statements = load_fomc_statements()
            fomc_df = load_fomc_classifications()
        except Exception as e:
            st.warning(f"Could not load FOMC data: {e}")
            st.stop()

    if fomc_df.empty:
        st.info("No FOMC classifications available.")
    else:
        fomc_df["date"] = pd.to_datetime(fomc_df["date"])

        fig_conf = go.Figure()
        for lbl, color in FOMC_COLORS.items():
            mask = fomc_df["label"] == lbl
            fig_conf.add_trace(go.Bar(
                x=fomc_df.loc[mask, "date"],
                y=fomc_df.loc[mask, "confidence"],
                name=lbl.capitalize(),
                marker_color=color,
            ))
        fig_conf.update_layout(title="FOMC Tone Confidence Over Time", barmode="overlay", height=320)
        st.plotly_chart(fig_conf, use_container_width=True)

        def _color_row(row):
            color = FOMC_COLORS.get(row["label"], "#000")
            return [f"color: {color}"] * len(row)

        display_cols = ["date", "label", "confidence", "hawkish_score", "dovish_score", "neutral_score"]
        styled = fomc_df[display_cols].style.apply(_color_row, axis=1).format(
            {"confidence": "{:.1%}", "hawkish_score": "{:.1%}",
             "dovish_score": "{:.1%}", "neutral_score": "{:.1%}"}
        )
        st.dataframe(styled, use_container_width=True)

        st.subheader("Recent Statements")
        stmt_map = {d.strftime("%Y-%m-%d"): t for d, t in statements}
        for _, row in fomc_df.sort_values("date", ascending=False).head(8).iterrows():
            text = stmt_map.get(row["date"].strftime("%Y-%m-%d"), "")
            with st.expander(f"{row['date'].strftime('%Y-%m-%d')} — {row['label'].capitalize()} ({row['confidence']:.0%})"):
                st.write(text[:2000] + ("…" if len(text) > 2000 else ""))

# ── Tab 3: Sentiment ────────────────────────────────────────────────────────────
with tab_sentiment:
    st.header("Market Sentiment")

    col_l, col_r = st.columns(2)
    sent_start = str(col_l.date_input("From", value=pd.Timestamp("2023-01-01").date()))
    sent_end = str(col_r.date_input("To", value=pd.Timestamp.now().date()))

    with st.spinner("Loading sentiment (first run scores articles with FinBERT ~400 MB)…"):
        try:
            load_sentiment_pipeline()
            sentiment_df = load_sentiment(from_date=sent_start)
        except Exception as e:
            st.warning(f"Could not load sentiment data: {e}")
            st.stop()

    with st.spinner("Loading S&P 500 data…"):
        try:
            market_df = load_market_data("^GSPC", sent_start, sent_end)
        except Exception:
            market_df = pd.DataFrame()

    if sentiment_df.empty:
        st.info("No sentiment data available. Check ALPHAVANTAGE_API_KEY in .env.")
    else:
        sent_series = sentiment_df["net_score"].loc[sent_start:sent_end]
        fig_sent = make_subplots(specs=[[{"secondary_y": True}]])

        if not market_df.empty and "close" in market_df.columns:
            fig_sent.add_trace(
                go.Scatter(x=market_df.index, y=market_df["close"], name="S&P 500",
                           line=dict(color="steelblue")),
                secondary_y=False,
            )

        bar_colors = ["#388e3c" if v >= 0 else "#d32f2f" for v in sent_series]
        fig_sent.add_trace(
            go.Bar(x=sent_series.index, y=sent_series, name="Net Sentiment",
                   marker_color=bar_colors, opacity=0.7),
            secondary_y=True,
        )
        fig_sent.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_sent.update_yaxes(title_text="S&P 500 Price", secondary_y=False)
        fig_sent.update_yaxes(title_text="Net Sentiment Score", secondary_y=True)
        fig_sent.update_layout(title="FinBERT Sentiment vs. Market", height=450)
        st.plotly_chart(fig_sent, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Net Sentiment", f"{sent_series.mean():.3f}")
        c2.metric("Positive Days", f"{(sent_series > 0).sum()} / {len(sent_series)}")
        c3.metric("Latest Score", f"{sent_series.iloc[-1]:.3f}" if len(sent_series) else "N/A")

# ── Tab 4: Strategy Simulator ──────────────────────────────────────────────────
with tab_strategy:
    st.header("Strategy Simulator")

    with st.sidebar:
        st.subheader("Strategy Parameters")
        atr_mult = st.slider("ATR Multiplier (stop-loss distance)", 1.0, 4.0, 2.0, 0.5)
        risk_frac = st.slider("Risk per Trade (%)", 0.5, 5.0, 2.0, 0.5) / 100
        cash = float(st.number_input("Starting Capital ($)", value=100_000, step=10_000))

    with st.spinner("Running backtest…"):
        try:
            result = run_cached_backtest(atr_mult, risk_frac, cash)
        except Exception as e:
            st.warning(f"Backtest error: {e}")
            result = None

    if result is None:
        st.info("Backtest could not run — ensure macro, sentiment, and market data are available.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        _metric_card(c1, "Sharpe Ratio", result["sharpe"])
        _metric_card(c2, "Sortino Ratio", result["sortino"])
        c3.metric("Max Drawdown", f"{result['max_drawdown']:.1f}%")
        wr = result["win_rate"]
        c4.metric("Win Rate", f"{wr:.0%}" if wr == wr else "N/A")
        st.metric("Total Return", f"{result['total_return']:.1%}")

        eq = result["equity_curve"]
        if not eq.empty:
            fig_eq = go.Figure(
                go.Scatter(x=eq.index, y=eq, name="Portfolio Value", line=dict(color="steelblue"))
            )
            fig_eq.add_hline(y=cash, line_dash="dash", line_color="gray")
            fig_eq.update_layout(title="Equity Curve", height=380, yaxis_title="Portfolio Value ($)")
            st.plotly_chart(fig_eq, use_container_width=True)

        tl = result["trade_log"]
        if not tl.empty:
            st.subheader("Trade Log")
            st.dataframe(tl, use_container_width=True)
        else:
            st.info("No trades executed in the backtest period.")
