"""Descriptive quarterly metrics and close-to-close market adjustment."""

import exchange_calendars as xc
import numpy as np
import pandas as pd


def quarterly(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in results.itertuples():
        sentences = pd.DataFrame(r.sentences)
        rows.append(
            {
                "ticker": r.ticker,
                "quarter": r.quarter,
                "event_date": r.event_date,
                "score": sentences.score.mean(),
                "count": len(sentences),
                "tagged": int(sentences.topics.map(bool).sum()),
                "negative_share": sentences.label.eq("negative").mean(),
            }
        )
    df = pd.DataFrame(rows).sort_values(["ticker", "quarter"]).reset_index(drop=True)
    # A missing fiscal quarter must not become a one-quarter comparison.
    periods = pd.PeriodIndex(df.quarter, freq="Q").asi8
    df["change"] = (
        df.groupby("ticker").score.diff().where(pd.Series(periods).diff().eq(1))
    )
    return df


def abnormal_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Require synchronized observations, including the prior close."""
    start, end = prices.index.min(), prices.index.max()
    calendar = xc.get_calendar(
        "XNYS", start=start - pd.Timedelta(days=7), end=end + pd.Timedelta(days=7)
    )
    sessions = calendar.sessions_in_range(start, end)
    if not sessions.equals(prices.index):
        raise ValueError(
            "Price dates must match all XNYS sessions between the first and last close."
        )
    daily = (
        prices[["stock_close", "benchmark_close"]].pct_change(fill_method=None).iloc[1:]
    )
    daily.columns = ["stock_return", "benchmark_return"]
    daily["ar"] = daily.stock_return - daily.benchmark_return
    if not np.isfinite(daily.to_numpy()).all():
        raise ValueError("Non-finite returns.")
    return daily
