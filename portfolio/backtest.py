"""One rolling engine for passive benchmarks and estimated allocations."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .execution import Policy
from .execution import rebalance as plan_trades
from .optimization import METHODS, optimize_portfolio, validate_returns


@dataclass
class Backtest:
    returns: pd.DataFrame
    weights: dict[str, pd.DataFrame]
    ledger: pd.DataFrame


def compare_strategies(
    returns: pd.DataFrame,
    target: pd.Series,
    *,
    methods: Sequence[str] = METHODS,
    policy: Policy | None = None,
    lookback: int = 252,
    interval: int = 21,
    cost_bps: float = 10.0,
    threshold: float = 0.0,
    capital: float = 100_000.0,
    risk_free_rate: float = 0.035,
    risk_aversion: float = 4.0,
    confidence: float = 0.95,
    shrinkage: bool = True,
    signal_lag: int = 1,
    expected_return: float | None = None,
) -> Backtest:
    """Compare fixed and optimized allocations. Weights precede the labeled return."""
    validate_returns(returns)
    if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
        raise ValueError("Returns must be in strictly increasing date order.")
    if (
        not all(isinstance(x, int) for x in (lookback, interval, signal_lag))
        or lookback < 2
        or interval < 1
        or signal_lag < 0
        or lookback + signal_lag >= len(returns)
    ):
        raise ValueError("Check lookback, interval and available history.")
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Starting capital must be positive.")
    if len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("Provide unique supported optimizers.")
    if set(target.index) != set(returns.columns):
        raise ValueError("Target must cover the entire return universe.")
    policy = policy or Policy()
    policy.bounds(returns.columns)
    policy.validate(target)
    target = target.reindex(returns.columns)
    first = lookback + signal_lag
    dates = returns.index[first:]
    realized = returns.iloc[first:].to_numpy()
    output = {}
    history = {}
    ledger = []
    for name in ("buy_hold", "periodic", *methods):
        holdings = np.zeros(len(target))
        nav = capital
        net = np.empty(len(dates))
        allocation = np.empty_like(realized, dtype=float)
        for k, r in enumerate(realized):
            if k == 0 or (name != "buy_hold" and k % interval == 0):
                stop = first + k - signal_lag
                goal = target
                if name in METHODS:
                    sample = returns.iloc[stop - lookback : stop]
                    goal = optimize_portfolio(
                        sample,
                        method=name,
                        policy=policy,
                        risk_free_rate=risk_free_rate,
                        confidence=confidence,
                        risk_aversion=risk_aversion,
                        shrinkage=shrinkage,
                        target=expected_return,
                    )
                order = plan_trades(
                    pd.Series(holdings, index=target.index),
                    goal,
                    cash=capital if k == 0 else 0.0,
                    policy=policy,
                    threshold=threshold,
                    cost_bps=cost_bps,
                )
                holdings = order.positions.to_numpy()
                ledger.append(
                    {
                        "strategy": name,
                        "fit_through": returns.index[stop - 1]
                        if name in METHODS
                        else None,
                        "execution": returns.index[first + k - 1],
                        "return_date": dates[k],
                        "opening_nav": nav,
                        "traded": order.turnover,
                        "fee": order.fee,
                        **{
                            f"trade_{asset}": value
                            for asset, value in order.trades.items()
                        },
                    }
                )
            allocation[k] = holdings / holdings.sum()
            holdings = holdings * (1 + r)
            closing = holdings.sum()
            net[k] = closing / nav - 1
            nav = closing
        output[name] = net
        history[name] = pd.DataFrame(allocation, index=dates, columns=target.index)
    return Backtest(pd.DataFrame(output, index=dates), history, pd.DataFrame(ledger))


def walk_forward(
    returns: pd.DataFrame,
    lookback: int = 252,
    rebalance: int = 21,
    cost_bps: float = 10.0,
    **kwargs,
) -> pd.DataFrame:
    """Compatibility view retaining the two historical columns and first date."""
    method = kwargs.pop("method", "max_sharpe")
    cap = kwargs.pop("max_weight", 0.5)
    policy = kwargs.pop("policy", None) or Policy(cap=cap)
    target = kwargs.pop("target", None)
    equal = pd.Series(1 / len(returns.columns), index=returns.columns)
    result = compare_strategies(
        returns,
        equal,
        methods=[method],
        lookback=lookback,
        interval=rebalance,
        cost_bps=cost_bps,
        policy=policy,
        signal_lag=0,
        expected_return=target,
        **kwargs,
    )
    return result.returns[[method, "periodic"]].rename(
        columns={method: "strategy", "periodic": "equal_weight"}
    )
