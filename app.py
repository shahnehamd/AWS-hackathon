# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf

# historical.py
import yfinance as yf
import pandas as pd

# from sentiment_analysis import display_social_media_sentiment

def get_hist_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Fetch historical OHLCV for given ticker from Yahoo Finance.
    Ensures a clean DataFrame with a 'Date' column.
    """
    tk = yf.Ticker(ticker)
    hist = tk.history(period=period, interval=interval, auto_adjust=False)
    hist = hist.reset_index()
    hist.columns = [c if c != "Datetime" else "Date" for c in hist.columns]
    if "Date" not in hist.columns and "Date" in hist.index.names:
        hist = hist.reset_index()
    return hist


st.set_page_config(
    page_title="Credit-Lender Dashboard: Amazon (AMZN)",
    page_icon="💼",
    layout="wide",
)

# ----------------------------- #
# Helpers & Cached Fetchers
# ----------------------------- #

@st.cache_resource(ttl=60 * 60)
def get_ticker(ticker="AMZN"):
    return yf.Ticker(ticker)

def _get_row(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    """Return first matching row by index label (exact match)."""
    if df is None or df.empty:
        return None
    for name in candidates:
        if name in df.index:
            return df.loc[name]
    return None

def _safe_series_to_df(series: pd.Series, label: str) -> pd.DataFrame:
    if series is None or len(series) == 0:
        return pd.DataFrame(columns=["Date", label])
    s = series.copy()
    df = s.to_frame(name=label)
    df["Date"] = pd.to_datetime(df.index)
    df = df.sort_values("Date")
    return df[["Date", label]]

def _format_currency(n: float | int | None) -> str:
    if n is None or pd.isna(n):
        return "—"
    try:
        n = float(n)
    except Exception:
        return "—"
    absn = abs(n)
    if absn >= 1e12:
        return f"${n/1e12:.2f}T"
    if absn >= 1e9:
        return f"${n/1e9:.2f}B"
    if absn >= 1e6:
        return f"${n/1e6:.2f}M"
    if absn >= 1e3:
        return f"${n/1e3:.2f}K"
    return f"${n:,.0f}"

def _pct_change(series: pd.Series, periods: int = 1) -> float | None:
    if series is None or len(series) <= periods:
        return None
    try:
        return (series.iloc[-1] / series.iloc[-(periods + 1)] - 1.0) * 100.0
    except Exception:
        return None

def compute_free_cash_flow(cf_df: pd.DataFrame) -> pd.Series | None:
    """Try Free Cash Flow; fall back to OCF + CapEx if needed."""
    if cf_df is None or cf_df.empty:
        return None
    fcf = _get_row(cf_df, ["Free Cash Flow"])
    if fcf is not None and fcf.notna().any():
        return fcf
    ocf = _get_row(cf_df, ["Total Cash From Operating Activities", "Operating Cash Flow"])
    capex = _get_row(cf_df, ["Capital Expenditures"])
    if ocf is not None and capex is not None:
        return ocf + capex
    return None

# ----------------------------- #
# Sidebar Controls
# ----------------------------- #
st.sidebar.header("Configuration")
TICKER = st.sidebar.selectbox("Company Ticker", ["AMZN", "TSLA", "GOOG", "AAPL", "MSFT"], index=0)
period = st.sidebar.selectbox("Period", ["6mo", "1y", "3y", "5y", "10y", "max"], index=1)
interval = st.sidebar.selectbox("Price Interval", ["1d", "1wk", "1mo"], index=0)

ticker = get_ticker(TICKER)

# ----------------------------- #
# Global Filtering Function
# ----------------------------- #
def filter_by_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Filter Yahoo Finance statement DF by sidebar period selection."""
    if df is None or df.empty:
        return pd.DataFrame()

    try:
        df.columns = pd.to_datetime(df.columns)
    except Exception:
        return df

    if period == "6mo":
        cutoff = pd.Timestamp.today() - pd.DateOffset(months=6)
    elif period == "1y":
        cutoff = pd.Timestamp.today() - pd.DateOffset(years=1)
    elif period == "3y":
        cutoff = pd.Timestamp.today() - pd.DateOffset(years=3)
    elif period == "5y":
        cutoff = pd.Timestamp.today() - pd.DateOffset(years=5)
    elif period == "10y":
        cutoff = pd.Timestamp.today() - pd.DateOffset(years=10)
    else:
        cutoff = None

    if cutoff is not None:
        df = df.loc[:, df.columns >= cutoff]

    return df

# ----------------------------- #
# Fetch Data
# ----------------------------- #
with st.spinner("Fetching financials..."):
    info = getattr(ticker, "info", {}) or {}
    bs_y = filter_by_period(getattr(ticker, "balance_sheet", pd.DataFrame()), period)
    bs_q = filter_by_period(getattr(ticker, "quarterly_balance_sheet", pd.DataFrame()), period)
    is_y = filter_by_period(getattr(ticker, "financials", pd.DataFrame()), period)
    is_q = filter_by_period(getattr(ticker, "quarterly_financials", pd.DataFrame()), period)
    cf_y = filter_by_period(getattr(ticker, "cashflow", pd.DataFrame()), period)
    cf_q = filter_by_period(getattr(ticker, "quarterly_cashflow", pd.DataFrame()), period)
    earnings_q = filter_by_period(getattr(ticker, "quarterly_earnings", pd.DataFrame()), period)
    hist = get_hist_data(ticker=TICKER, period=period, interval=interval)

# ----------------------------- #
# Latest Snapshots
# ----------------------------- #
bs_latest = bs_q if not bs_q.empty else bs_y
is_latest = is_q if not is_q.empty else is_y
cf_latest = cf_q if not cf_q.empty else cf_y

# Extract key rows
total_debt = _get_row(bs_latest, ["Total Debt"])
if total_debt is None:
    short_long = _get_row(bs_latest, ["Short Long Term Debt"])
    long_term = _get_row(bs_latest, ["Long Term Debt"])
    if short_long is not None or long_term is not None:
        total_debt = (short_long.fillna(0) if short_long is not None else 0) + \
                     (long_term.fillna(0) if long_term is not None else 0)
equity = _get_row(bs_latest, ["Total Stockholder Equity", "Total Stockholders Equity"])
current_assets = _get_row(bs_latest, ["Total Current Assets"])
current_liab = _get_row(bs_latest, ["Total Current Liabilities"])
cash_eq = _get_row(bs_latest, ["Cash And Cash Equivalents", "Cash"])
oper_income = _get_row(is_latest, ["Operating Income"])
interest_exp = _get_row(is_latest, ["Interest Expense"])
revenue_series = _get_row(is_y, ["Total Revenue"])
net_income_series = _get_row(is_y, ["Net Income"])
fcf_series = compute_free_cash_flow(cf_y)

def _latest_value(series: pd.Series) -> float | None:
    if series is None or len(series) == 0:
        return None
    s = series.dropna()
    if s.empty:
        return None
    return s.iloc[-1]

latest_debt = _latest_value(total_debt)
latest_equity = _latest_value(equity)
latest_cash = _latest_value(cash_eq)
latest_current_assets = _latest_value(current_assets)
latest_current_liab = _latest_value(current_liab)
latest_oper_income = _latest_value(oper_income)
latest_interest_exp = abs(_latest_value(interest_exp)) if _latest_value(interest_exp) is not None else None
latest_fcf = _latest_value(fcf_series)

de_ratio = (latest_debt / latest_equity) if (latest_debt is not None and latest_equity not in [None, 0]) else None
current_ratio = (latest_current_assets / latest_current_liab) if (latest_current_assets not in [None, np.nan] and latest_current_liab not in [None, 0, np.nan]) else None
interest_cov = (latest_oper_income / latest_interest_exp) if (latest_oper_income not in [None, np.nan] and latest_interest_exp not in [None, 0, np.nan]) else None
fcf_to_debt = (latest_fcf / latest_debt) if (latest_fcf not in [None, np.nan] and latest_debt not in [None, 0, np.nan]) else None

rev_df = _safe_series_to_df(revenue_series, "Revenue")
rev_yoy = _pct_change(rev_df["Revenue"]) if not rev_df.empty else None

# ----------------------------- #
# Executive Summary
# ----------------------------- #
st.markdown("### 💼 Executive Credit Summary")
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Market Cap", _format_currency(info.get("marketCap")))
col_b.metric("Cash & Equivalents", _format_currency(latest_cash))
col_c.metric("Total Debt", _format_currency(latest_debt))
col_d.metric("Debt / Equity", f"{de_ratio:.2f}x" if de_ratio is not None else "—")

col_e, col_f, col_g, col_h = st.columns(4)
col_e.metric("Current Ratio", f"{current_ratio:.2f}x" if current_ratio is not None else "—")
col_f.metric("Interest Coverage", f"{interest_cov:.2f}x" if interest_cov is not None else "—")
col_g.metric("FCF / Debt", f"{fcf_to_debt:.2%}" if fcf_to_debt is not None else "—")
col_h.metric("Revenue YoY", f"{rev_yoy:.1f}%" if rev_yoy is not None else "—")

summary_lines = []
summary_lines.append(f"**Company:** {info.get('longName', TICKER)} | **Sector:** {info.get('sector', '—')} | **Industry:** {info.get('industry', '—')}")
summary_lines.append(f"Leverage is {'moderate' if (de_ratio is not None and de_ratio < 1) else 'elevated' if (de_ratio is not None and de_ratio >= 1) else '—'}, with Debt/Equity at {de_ratio:.2f}x." if de_ratio is not None else "Leverage data not fully available.")
if interest_cov is not None:
    summary_lines.append(f"Ability to service debt appears {'strong' if interest_cov >= 6 else 'adequate' if interest_cov >= 3 else 'weak'} with interest coverage of {interest_cov:.2f}x.")
if current_ratio is not None:
    summary_lines.append(f"Liquidity is {'comfortable' if current_ratio >= 1.5 else 'tight' if current_ratio < 1 else 'adequate'} (current ratio {current_ratio:.2f}x).")
if rev_yoy is not None:
    summary_lines.append(f"Topline momentum: Revenue YoY **{rev_yoy:+.1f}%**.")
st.write(" ".join(summary_lines))

st.divider()

# ----------------------------- #
# Price Stability
# ----------------------------- #
st.markdown("### 📈 Market Confidence & Price Stability")
if not hist.empty:
    price_df = hist.copy()
    price_df["MA50"] = price_df["Close"].rolling(50).mean()
    price_df["MA200"] = price_df["Close"].rolling(200).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=price_df["Date"], y=price_df["Close"], name="Close", mode="lines"))
    fig.add_trace(go.Scatter(x=price_df["Date"], y=price_df["MA50"], name="MA50", mode="lines"))
    fig.add_trace(go.Scatter(x=price_df["Date"], y=price_df["MA200"], name="MA200", mode="lines"))
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=350, legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No price history available for the selected period/interval.")

st.divider()

# ----------------------------- #
# Financial Health Trends
# ----------------------------- #
st.markdown("### 🧾 Financial Health Trends")

col1, col2 = st.columns([0.5, 0.5])

with col1:
    st.subheader("Revenue & Net Income (Yearly)")
    rev_df = _safe_series_to_df(revenue_series, "Revenue")
    ni_df = _safe_series_to_df(net_income_series, "Net Income")
    trend_df = rev_df.merge(ni_df, on="Date", how="outer").sort_values("Date")
    if not trend_df.empty:
        fig_trend = px.line(trend_df, x="Date", y=["Revenue", "Net Income"])
        fig_trend.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=320, legend=dict(orientation="h"))
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("Revenue/Net Income series not available.")

with col2:
    st.subheader("Debt vs Equity (Latest)")
    if latest_debt is not None or latest_equity is not None:
        de_df = pd.DataFrame({
            "Item": ["Total Debt", "Total Equity"],
            "Amount": [latest_debt or 0, latest_equity or 0],
        })
        fig_de = px.bar(de_df, x="Item", y="Amount", text="Amount")
        fig_de.update_traces(texttemplate="%{text:.3s}", textposition="outside")
        fig_de.update_layout(yaxis_title=None, margin=dict(l=10, r=10, t=30, b=10), height=320)
        st.plotly_chart(fig_de, use_container_width=True)
    else:
        st.info("Debt/Equity data not available.")

st.divider()

# ----------------------------- #
# Analyst Snapshot
# ----------------------------- #
st.markdown("#### 🧭 Analyst Snapshot")

rec_sum = getattr(ticker, "recommendations_summary", pd.DataFrame())
rating_config = {
    "strongBuy": "Strong Buy",
    "buy": "Buy",
    "hold": "Hold",
    "sell": "Sell",
}

if isinstance(rec_sum, pd.DataFrame) and not rec_sum.empty:
    row0 = rec_sum.iloc[0]
    numeric_row = row0.apply(pd.to_numeric, errors="coerce")
    max_label = numeric_row.idxmax() if not numeric_row.isna().all() else None

    col1, col2 = st.columns([0.5, 0.5])

    with col1:
        # Show metrics side by side
        cols = st.columns(4)
        for label, c in zip(rating_config.keys(), cols):
            val = row0.get(label, None)
            display_val = int(val) if pd.notna(val) else 0
            highlight = "Top Consensus" if label == max_label else ""
            c.metric(rating_config[label], f"{display_val}", highlight)

        # Consensus summary
        total = numeric_row.sum(skipna=True)
        if total > 0:
            consensus = rating_config.get(max_label, "No Consensus")
            st.write(f"**Consensus View:** {consensus} (based on {int(total)} analysts)")
        else:
            st.info("No analyst recommendation data available.")

        st.markdown("#### 🎯 Analyst Price Targets")
        pt_high = ticker.info.get("targetHighPrice", None)
        pt_low = ticker.info.get("targetLowPrice", None)
        pt_mean = ticker.info.get("targetMeanPrice", None)
        pt_current = ticker.info.get("currentPrice", None)

        pt_col1, pt_col2 = st.columns(2)
        
        with pt_col1:
            st.metric("High Target", f"{pt_high if pt_high else 'N/A'}")
        with pt_col2:
            st.metric("Mean Target", f"{pt_mean if pt_mean else 'N/A'}")

        pt_col3, pt_col4 = st.columns(2)
        with pt_col3:
            st.metric("Low Target", f"{pt_low if pt_low else 'N/A'}")
        with pt_col4:
            st.metric("Current Price", f"{pt_current if pt_current else 'N/A'}")

    with col2:
        # Pie chart
        total = numeric_row.sum(skipna=True)
        if total > 0:
            chart_df = pd.DataFrame({
                "Recommendation": [rating_config[k] for k in rating_config.keys()],
                "Count": [numeric_row.get(k, 0) for k in rating_config.keys()]
            })
            fig = px.pie(chart_df, names="Recommendation", values="Count", hole=0.4)
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)  

else:
    st.info("No analyst recommendation data available.")

st.caption("📌 Analyst data is directional only — lenders should prioritize issuer financials and covenants.")
st.divider()


# ----------------------------- #
# Social Media Section
# ----------------------------- #
# This is the new part where you call the function from the new file

# ----------------------------- #
# Social Media Sentiment Analysis
# ----------------------------- #
@st.cache_data(ttl=60 * 60 * 24)
def load_sentiment_dataset():
    """
    Loads the pre-generated sentiment dataset from a CSV file.
    """
    try:
        df = pd.read_csv("sentiment_dataset.csv")
        return df
    except FileNotFoundError:
        return pd.DataFrame()

def display_social_media_sentiment(ticker):
    """
    Displays the social media sentiment analysis section for a given ticker,
    using a large pre-generated dataset.
    """
    st.divider()
    st.markdown("### 🗣️ Social Media Sentiment Analysis (Static Dataset)")
    
    # Load the entire dataset
    full_df = load_sentiment_dataset()
    
    if not full_df.empty:
        # Filter the dataset for the selected ticker
        df_ticker = full_df[full_df['ticker'].str.upper() == ticker.upper()]
        
        if not df_ticker.empty:
            sentiment_scores = df_ticker['sentiment_score']
            avg_sentiment = sentiment_scores.mean()
            
            sentiment_category = "Neutral"
            if avg_sentiment >= 0.05:
                sentiment_category = "Positive"
            elif avg_sentiment <= -0.05:
                sentiment_category = "Negative"

            col1, col2= st.columns(2)
            with col1:
                st.metric("Average Score", f"{avg_sentiment:.2f}")
                st.metric("Overall Sentiment", sentiment_category)
                positive_count = (sentiment_scores > 0.05).sum()
                negative_count = (sentiment_scores < -0.05).sum()
                neutral_count = len(sentiment_scores) - positive_count - negative_count
                st.metric("Positive Posts", f"{positive_count}/{len(df_ticker)}")

            with col2:
                sentiment_data = {
                    'Sentiment': ['Positive', 'Neutral', 'Negative'],
                    'Count': [positive_count, neutral_count, negative_count]
                }
                sentiment_df = pd.DataFrame(sentiment_data)
                
                fig = px.pie(sentiment_df, values='Count', names='Sentiment', title='Sentiment Distribution',
                            color_discrete_map={'Positive': 'green', 'Neutral': 'gray', 'Negative': 'red'})
                fig.update_traces(textposition='inside', textinfo='percent+label')
                fig.update_layout(showlegend=True, height=350, margin=dict(t=30, b=10, l=10, r=10))
                
                st.plotly_chart(fig, use_container_width=True)
            
            st.info(f"💡 This analysis is based on a static dataset of {len(df_ticker)} mock posts for {ticker}.")
        else:
            st.info(f"No sentiment data available for {ticker} in the static dataset.")
    else:
        st.warning("Sentiment dataset could not be loaded. Please ensure you have generated a 'sentiment_dataset.csv' file by running the 'generate_data.py' script.")

display_social_media_sentiment(TICKER)


# ----------------------------- #
# Detailed Financial Statements
# ----------------------------- #
st.markdown("### 📚 Detailed Financial Statements")
tab1, tab2, tab3 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow"])

def _clean_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy().fillna(np.nan)
    try:
        out = out.loc[:, sorted(out.columns)]
    except Exception:
        pass
    out = out.T
    fmt = out.copy()
    for c in fmt.columns:
        try:
            fmt[c] = fmt[c].apply(lambda x: _format_currency(x) if pd.notna(x) else "—")
        except Exception:
            pass
    return fmt

with tab1:
    if not is_y.empty or not is_q.empty:
        st.write("**Yearly**")
        st.dataframe(_clean_table(is_y), use_container_width=True, height=280)
        st.write("**Quarterly**")
        st.dataframe(_clean_table(is_q), use_container_width=True, height=280)
    else:
        st.info("Income statement not available.")

with tab2:
    if not bs_y.empty or not bs_q.empty:
        st.write("**Yearly**")
        st.dataframe(_clean_table(bs_y), use_container_width=True, height=280)
        st.write("**Quarterly**")
        st.dataframe(_clean_table(bs_q), use_container_width=True, height=280)
    else:
        st.info("Balance sheet not available.")

with tab3:
    # Cash Flow Section
    st.subheader("Cash Flow (Yearly / Quarterly)")
    if not cf_y.empty or not cf_q.empty:
        cf_col1, cf_col2 = st.columns(2)
        with cf_col1:
            st.write("Yearly Cash Flow")
            st.dataframe(cf_y)
        with cf_col2:
            st.write("Quarterly Cash Flow")
            st.dataframe(cf_q)
    else:
        st.info("Cash flow data not available for selected period.")
