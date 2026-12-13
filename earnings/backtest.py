"""Retrospective event study. No portfolio, trading signal or forecast."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analytics import abnormal_returns


@dataclass
class Study:
    events: pd.DataFrame
    daily: pd.DataFrame
    excluded: dict[str, str]
    correlation: float | None


def event_study(
    history: pd.DataFrame, prices: pd.DataFrame, before: int = 1, after: int = 1
) -> Study:
    if min(before, after) < 0:
        raise ValueError("Session counts cannot be negative.")
    if history.empty or set(history.ticker) != {prices.ticker.iat[0]}:
        raise ValueError("Select the same single ticker for calls and prices.")
    daily = abnormal_returns(prices)
    windows = []
    excluded = {}
    for event in history.itertuples():
        pos = daily.index.get_indexer([event.event_date])[0]
        if pos < 0:
            excluded[event.quarter] = "No return for the exact event session."
            continue
        if pos < before or pos + after >= len(daily):
            excluded[event.quarter] = "Incomplete event window."
            continue
        window = daily.iloc[pos - before : pos + after + 1].copy()
        window["quarter"] = event.quarter
        window["session"] = np.arange(-before, after + 1)
        window["car"] = window.ar.cumsum()
        windows.append(window.reset_index())
    if not windows:
        return Study(
            history.iloc[:0].assign(car=np.nan), pd.DataFrame(), excluded, None
        )
    paths = pd.concat(windows, ignore_index=True)
    events = history.merge(
        paths.loc[paths.session == after, ["quarter", "car"]],
        on="quarter",
        validate="one_to_one",
    )
    corr = None
    if len(events) >= 3 and events.score.nunique() > 1 and events.car.nunique() > 1:
        corr = float(events.score.corr(events.car))
    return Study(events, paths, excluded, corr)
