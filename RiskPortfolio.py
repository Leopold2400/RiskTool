"""Market data and backwards-compatible public portfolio API."""

import pandas as pd

from portfolio.backtest import compare_strategies, walk_forward
from portfolio.execution import Policy, rebalance
from portfolio.optimization import (
    TRADING_DAYS,
    efficient_frontier,
    estimate,
    optimize_portfolio,
    risk_contributions,
    standard_deviation,
    validate_returns,
)

__all__ = [
    "DEFAULT_TICKERS",
    "TRADING_DAYS",
    "Policy",
    "compare_strategies",
    "daily_returns",
    "efficient_frontier",
    "estimate",
    "load_prices",
    "optimize_portfolio",
    "rebalance",
    "risk_contributions",
    "standard_deviation",
    "validate_returns",
    "walk_forward",
]

DEFAULT_TICKERS = ["SPY", "BND", "GLD", "QQQ", "VTI"]


def load_prices(tickers, start, end):
    """Download adjusted closing prices; end date is exclusive."""
    import yfinance as yf

    tickers = list(tickers)
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Provide unique tickers")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty or "Close" not in raw:
        raise ValueError("No closing prices returned")
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=tickers).sort_index()
    if prices.isna().all().any() or (prices <= 0).any().any():
        raise ValueError("Missing or nonpositive asset prices")
    return prices


def daily_returns(prices):
    """Aligned simple returns; do not forward-fill missing prices."""
    returns = prices.pct_change(fill_method=None).dropna()
    validate_returns(returns)
    return returns
