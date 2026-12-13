"""Interactive portfolio workbench embedded in the original Streamlit application."""

import csv
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from risk_metrics import metrics
from RiskPortfolio import daily_returns

from .backtest import Backtest, compare_strategies
from .execution import Policy, rebalance
from .optimization import (
    METHODS,
    efficient_frontier,
    estimate,
    optimize_portfolio,
    standard_deviation,
)

SAMPLE = Path(__file__).with_name("closes.csv")
LABELS = {
    "buy_hold": "Buy and hold",
    "periodic": "Periodic target",
    "mean_variance": "Mean–variance",
    "max_sharpe": "Maximum Sharpe",
    "risk_parity": "Risk parity",
    "min_cvar": "Minimum CVaR",
    "min_variance": "Minimum variance",
}


def read_prices(data: bytes) -> pd.DataFrame:
    """Wide, synchronous daily closes. Reject missing prices before differencing."""
    header = next(csv.reader(data.decode("utf-8-sig").splitlines()), [])
    if (
        not header
        or header[0] != "Date"
        or len(header) < 3
        or len(set(header)) != len(header)
        or any(not item.strip() for item in header)
    ):
        raise ValueError("Use Date and at least two unique, nonempty ticker columns.")
    prices = pd.read_csv(BytesIO(data), index_col="Date")
    prices.index = pd.to_datetime(prices.index, format="%Y-%m-%d", errors="raise")
    prices = prices.astype(float)
    if (
        prices.empty
        or prices.index.hasnans
        or not prices.index.is_unique
        or not prices.index.is_monotonic_increasing
        or not np.isfinite(prices.to_numpy()).all()
        or (prices <= 0).any().any()
    ):
        raise ValueError("Supply ascending unique dates and complete positive prices.")
    return prices


def show_history(result: Backtest, rate: float, confidence: float) -> None:
    st.subheader("Walk-forward results")
    st.caption(
        "Each fit ends one session before execution. The next close-to-close return includes the fee. All strategies begin in cash."
    )
    cumulative = (1 + result.returns).cumprod() - 1
    chart = px.line(
        cumulative.rename(columns=LABELS),
        labels={
            "value": "Cumulative return",
            "variable": "Strategy",
            "index": "Session",
        },
    )
    chart.update_yaxes(tickformat=".1%")
    chart.update_layout(legend={"orientation": "h", "y": -0.18}, hovermode="x unified")
    st.plotly_chart(chart, width="stretch")
    stats = pd.DataFrame(
        {
            name: metrics(series, rate, confidence)
            for name, series in result.returns.items()
        }
    ).T
    stats.insert(0, "total_return", cumulative.iloc[-1])
    stats["fees"] = result.ledger.groupby("strategy").fee.sum()
    stats["traded"] = result.ledger.groupby("strategy").traded.sum()
    formats = {
        c: ("{:,.2f}" if c in ("fees", "traded", "sharpe", "sortino") else "{:.2%}")
        for c in stats
    }
    st.dataframe(stats.rename(index=LABELS).style.format(formats), width="stretch")
    st.caption(
        "Returns and volatility are annualized except total return. VaR and ES are daily losses. Fees and gross traded value are currency amounts."
    )
    with st.expander("Execution ledger and downloads"):
        st.dataframe(result.ledger, hide_index=True)
        st.download_button(
            "Download ledger",
            result.ledger.to_csv(index=False),
            "ledger.csv",
            on_click="ignore",
        )
        st.download_button(
            "Download daily net returns",
            result.returns.to_csv(),
            "net_returns.csv",
            on_click="ignore",
        )


def show_plan(
    sample: pd.DataFrame,
    now: pd.Series,
    goal: pd.Series,
    policy: Policy,
    cash: float,
    fee: float,
    threshold: float,
) -> None:
    plan = rebalance(
        now, goal, cash=cash, cost_bps=fee, threshold=threshold, policy=policy
    )
    a, b, c = st.columns(3)
    a.metric("Gross trades", f"{plan.turnover:,.2f}")
    b.metric("Estimated fees", f"{plan.fee:,.2f}")
    c.metric("Invested after review", f"{plan.positions.sum():,.2f}")
    left, right = st.columns(2)
    with left:
        allocation = pd.DataFrame(
            {
                "Current": now / (now.sum() + cash),
                "Target": goal,
                "After review": plan.positions / plan.positions.sum(),
            }
        )
        fig = px.bar(
            allocation,
            barmode="group",
            title="Portfolio allocation",
            labels={"variable": "Allocation", "value": "Weight", "index": "Asset"},
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    with right:
        frontier = efficient_frontier(sample, policy)
        fig = px.line(
            frontier,
            x="volatility",
            y="expected_return",
            markers=True,
            title="Efficient frontier",
            labels={
                "volatility": "Annual volatility",
                "expected_return": "Annual mean return",
            },
        )
        mu, cov = estimate(sample, True)
        fig.add_scatter(
            x=[standard_deviation(goal, cov)],
            y=[goal @ mu],
            name="Target",
            mode="markers",
            marker={"size": 14, "color": "#E86938"},
        )
        fig.update_xaxes(tickformat=".1%")
        fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
    st.subheader("Required transactions")
    st.caption(
        "Signed currency amounts. Positive buys, negative sells. Fees are deducted before sizing."
    )
    orders = pd.DataFrame(
        {
            "Current value": now,
            "Trade": plan.trades,
            "Fee": plan.trades.abs() * fee / 10000,
            "Final value": plan.positions,
        }
    )
    st.dataframe(orders.style.format("{:,.2f}"), width="stretch")
    st.download_button(
        "Download orders", orders.to_csv(), "orders.csv", on_click="ignore"
    )


def workbench() -> None:
    st.subheader("Allocation and rebalancing")
    st.caption(
        "Use the four-stock Plotly example (2014–2016) or upload synchronized adjusted closes. Preview trades on the latest window and compare historical strategies separately."
    )
    upload = st.file_uploader(
        "Prices CSV · Date, then one column per ticker", type="csv"
    )
    st.download_button("Example price file", SAMPLE.read_bytes(), "closes.csv")
    try:
        prices = read_prices(upload.getvalue() if upload else SAMPLE.read_bytes())
        returns = daily_returns(prices)
        assets = returns.columns
        st.caption(
            f"{len(returns)} returns • {prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}"
        )
        with st.form("allocation"):
            st.write("**Portfolio policy**")
            st.caption(
                "Enter current values in one currency. Fixed targets must sum to 100%. Set an excluded asset’s target and minimum to zero."
            )
            settings = pd.DataFrame(
                {
                    "Holding": 100000 / len(assets),
                    "Target %": 100 / len(assets),
                    "Min %": 0.0,
                    "Max %": 100.0,
                    "Exclude": False,
                },
                index=assets,
            )
            inputs = st.data_editor(settings, disabled=["_index"], width="stretch")
            a, b, c = st.columns(3)
            cash = a.number_input("Additional cash", 0.0, value=0.0)
            cap = b.number_input("Global cap (%)", 0.0, 100.0, 100.0) / 100
            preview = c.selectbox(
                "Trade preview", ["periodic", *METHODS], index=1, format_func=LABELS.get
            )
            fee = a.number_input("Cost per side (bps)", 0.0, 1000.0, 10.0)
            threshold = (
                b.number_input("Drift threshold (percentage points)", 0.0, 100.0, 1.0)
                / 100
            )
            rate = c.number_input("Risk-free rate (% annual)", value=3.5) / 100
            window = a.number_input("Training sessions", 2, value=252)
            period = b.number_input("Review every N sessions", 1, value=21)
            capital = c.number_input("Backtest starting capital", 0.01, value=100000.0)
            gamma = a.number_input("Mean–variance risk aversion", 0.01, value=4.0)
            confidence = b.selectbox("CVaR confidence", [0.95, 0.975, 0.99])
            run = st.form_submit_button("Calculate trades and compare", type="primary")
        if not run:
            return
        if inputs.isna().any().any() or len(returns) < window + 3:
            raise ValueError(
                "Fill all fields and supply at least three returns beyond the training window."
            )
        policy = Policy(
            cap,
            (inputs["Min %"] / 100).to_dict(),
            (inputs["Max %"] / 100).to_dict(),
            frozenset(inputs.index[inputs.Exclude]),
        )
        target = inputs["Target %"] / 100
        policy.validate(target)
        params = {
            "policy": policy,
            "risk_aversion": gamma,
            "confidence": confidence,
            "risk_free_rate": rate,
        }
        sample = returns.tail(window)
        goal = (
            target
            if preview == "periodic"
            else optimize_portfolio(sample, method=preview, **params)
        )
        st.caption(
            f"{LABELS[preview]} • Illustrative review at the last close using the latest {window} observations. The frontier uses the same estimates."
        )
        show_plan(sample, inputs.Holding, goal, policy, cash, fee, threshold)
        with st.spinner("Rolling historical allocations…"):
            result = compare_strategies(
                returns,
                target,
                lookback=window,
                interval=period,
                cost_bps=fee,
                threshold=threshold,
                capital=capital,
                **params,
            )
        show_history(result, rate, confidence)
    except (ValueError, RuntimeError, KeyError) as exc:
        st.error(str(exc))
