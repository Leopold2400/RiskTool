"""Streamlit interface: run with streamlit run app.py."""
import numpy as np
import streamlit as st
from portfolio.dashboard import workbench
from RiskPortfolio import DEFAULT_TICKERS, load_prices, daily_returns, optimize_portfolio, walk_forward
from risk_metrics import metrics, simulate_portfolio, tail_risk
from MonteCarlo import compute_call_price, black_scholes_call

st.set_page_config(page_title="RiskTool", layout="wide")
st.title("RiskTool | Financial Risk Analytics")
st.caption("Research prototype. Historical estimates are not forecasts.")
portfolio, allocation, options = st.tabs(["Portfolio risk","Rebalancing","Option pricing"])

@st.cache_data(ttl=3600)
def cached_prices(tickers,start,end):
    return load_prices(tickers,start,end)

with portfolio:
    with st.form("portfolio"):
        tickers = st.text_input("Tickers (comma separated)",",".join(DEFAULT_TICKERS))
        start = st.date_input("Start",value=__import__("datetime").date(2020,1,1))
        end = st.date_input("End (exclusive)",value=__import__("datetime").date(2025,12,30))
        rate = st.number_input("Annual arithmetic risk-free rate (%)",value=3.5)/100
        method = st.selectbox("Optimization",["max_sharpe","min_variance","risk_parity"])
        cap = st.slider("Maximum asset weight",.1,1.,.5)
        confidence = st.selectbox("Confidence",[.95,.99])
        run = st.form_submit_button("Analyze")
    if run:
        try:
            symbols = tuple(t.strip().upper() for t in tickers.split(",") if t.strip())
            r = daily_returns(cached_prices(symbols,str(start),str(end)))
            w = optimize_portfolio(r,rate,cap,method)
            st.subheader("Allocation and in-sample risk")
            st.bar_chart(w)
            st.dataframe(metrics(r@w,rate,confidence))
            st.subheader("Asset correlations")
            st.dataframe(r.corr())
            simulation = simulate_portfolio(r,w,simulations=5000)
            st.write("One-year simulated VaR / ES (positive = loss)",tail_risk(simulation,confidence))
            counts, edges = np.histogram(simulation,bins=40)
            import pandas as pd
            st.bar_chart(pd.Series(counts,index=np.round(edges[:-1],3)))
            if len(r)>252:
                st.subheader("Walk-forward backtest (10 bps per traded notional)")
                bt = walk_forward(r,risk_free_rate=rate,max_weight=cap,method=method)
                st.line_chart((1+bt).cumprod())
                st.dataframe({c:metrics(bt[c],rate,confidence) for c in bt})
        except (ValueError,RuntimeError,KeyError) as exc:
            st.error(str(exc))

with options:
    spot = st.number_input("Spot",min_value=.01,value=100.)
    strike = st.number_input("Strike",min_value=.01,value=100.)
    maturity = st.number_input("Maturity (years)",min_value=.01,value=1.)
    vol = st.number_input("Annual volatility (%)",min_value=0.,value=20.)/100
    r = st.number_input("Continuous risk-free rate (%)",value=3.5)/100
    if st.button("Price call"):
        st.write(compute_call_price(spot,strike,maturity,r,vol))
        st.metric("Black-Scholes reference",f"{black_scholes_call(spot,strike,maturity,r,vol):.4f}")

with allocation:
    workbench()
