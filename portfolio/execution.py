"""Allocation policy and self-financing fractional trades."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TOL = 1e-8


@dataclass(frozen=True)
class Policy:
    """Long-only limits at execution, expressed as fractions of net assets."""

    cap: float = 1.0
    minimum: Mapping[str, float] = field(default_factory=dict)
    maximum: Mapping[str, float] = field(default_factory=dict)
    excluded: frozenset[str] = frozenset()

    def bounds(self, assets: pd.Index) -> tuple[np.ndarray, np.ndarray]:
        if not len(assets) or not assets.is_unique:
            raise ValueError("Provide unique assets.")
        names = set(self.minimum) | set(self.maximum) | set(self.excluded)
        if names.difference(assets):
            raise ValueError("Unknown asset in restrictions.")
        limits = np.array(
            [self.cap, *self.minimum.values(), *self.maximum.values()], dtype=float
        )
        if not np.all((0 <= limits) & (limits <= 1)):
            raise ValueError("Limits must be finite fractions between zero and one.")
        lo = np.array([self.minimum.get(a, 0.0) for a in assets], dtype=float)
        hi = np.array(
            [
                0.0 if a in self.excluded else min(self.cap, self.maximum.get(a, 1.0))
                for a in assets
            ],
            dtype=float,
        )
        if (lo > hi).any() or lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
            raise ValueError("Infeasible allocation limits or exclusions.")
        return lo, hi

    def validate(self, weights: pd.Series) -> None:
        lo, hi = self.bounds(weights.index)
        w = weights.to_numpy(dtype=float)
        if (
            not np.isfinite(w).all()
            or abs(w.sum() - 1) > TOL
            or (w < 0).any()
            or (w < lo - TOL).any()
            or (w > hi + TOL).any()
            or ((hi == 0) & (w > 0)).any()
        ):
            raise ValueError(
                "Weights must sum to one and satisfy all investment limits."
            )


@dataclass
class TradePlan:
    trades: pd.Series
    positions: pd.Series
    fee: float

    @property
    def turnover(self) -> float:
        """Gross traded value, including both purchases and sales."""
        return float(self.trades.abs().sum())


def rebalance(
    holdings: pd.Series,
    target: pd.Series,
    *,
    cash: float = 0.0,
    cost_bps: float = 10.0,
    threshold: float = 0.0,
    policy: Policy | None = None,
) -> TradePlan:
    """Trade from current marked values to target weights, net of fees."""
    if not holdings.index.is_unique or set(holdings.index) != set(target.index):
        raise ValueError("Holdings and target must have identical, unique assets.")
    policy = policy or Policy()
    policy.validate(target)
    now = holdings.reindex(target.index).astype(float)
    wealth = float(now.sum() + cash)
    if (
        not np.isfinite([wealth, cash, cost_bps, threshold]).all()
        or now.isna().any()
        or (now < 0).any()
        or cash < 0
        or wealth <= 0
    ):
        raise ValueError(
            "Provide finite, nonnegative holdings and cash with positive value."
        )
    if not 0 <= threshold <= 1 or not 0 <= cost_bps <= 1000:
        raise ValueError("Threshold must be 0–1 and cost must be 0–1000 bps.")
    lo, hi = policy.bounds(target.index)
    current = now.to_numpy() / wealth
    compliant = (
        (current >= lo - TOL).all()
        and (current <= hi + TOL).all()
        and not ((hi == 0) & (current > 0)).any()
    )
    if (
        cash == 0
        and compliant
        and np.max(np.abs(target.to_numpy() - current)) <= threshold + 1e-12
    ):
        return TradePlan(now * 0.0, now, 0.0)

    # Solve in fractions of opening NAV so the tolerance is independent of currency.
    rate = cost_bps / 10000
    weights = target.to_numpy() / target.sum()

    def residual(fee: float) -> float:
        return fee - rate * np.abs((1 - fee) * weights - current).sum()

    fee = wealth * brentq(residual, 0.0, 1.0, xtol=1e-15)
    final = pd.Series(weights * (wealth - fee), index=target.index)
    return TradePlan(final - now, final, fee)
