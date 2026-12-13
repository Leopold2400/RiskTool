"""Constrained allocation, historical scenarios and mean-variance frontier."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.sparse import eye, hstack
from sklearn.covariance import LedoitWolf

from .execution import TOL, Policy

TRADING_DAYS = 252
METHODS = ("mean_variance", "max_sharpe", "risk_parity", "min_cvar", "min_variance")


def validate_returns(returns: pd.DataFrame) -> None:
    if (
        returns.shape[0] < 2
        or returns.shape[1] < 1
        or not np.isfinite(returns.to_numpy()).all()
        or (returns <= -1).any().any()
    ):
        raise ValueError(
            "Need at least two finite observations and returns above -100%"
        )


def estimate(
    returns: pd.DataFrame, shrinkage: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Annualized arithmetic mean and covariance."""
    validate_returns(returns)
    cov = (
        LedoitWolf().fit(returns).covariance_ if shrinkage else returns.cov().to_numpy()
    )
    return returns.mean().to_numpy() * TRADING_DAYS, cov * TRADING_DAYS


def standard_deviation(
    weights: np.ndarray | pd.Series, cov_matrix: np.ndarray
) -> float:
    w = np.asarray(weights)
    return float(np.sqrt(max(0.0, w @ cov_matrix @ w)))


def risk_contributions(
    weights: np.ndarray | pd.Series, covariance: np.ndarray
) -> np.ndarray:
    """Component contributions to annual portfolio volatility."""
    w = np.asarray(weights)
    vol = standard_deviation(w, covariance)
    if vol <= 0:
        raise ValueError("Zero portfolio volatility")
    return w * (covariance @ w) / vol


def _extreme(scores: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Solve the bounded linear allocation problem by filling highest scores first."""
    w = lo.copy()
    for i in np.argsort(-scores):
        w[i] += min(max(0.0, 1 - w.sum()), hi[i] - lo[i])
    return w


def _min_cvar(
    scenarios: np.ndarray,
    confidence: float,
    bounds: list,
    equalities: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Rockafellar-Uryasev LP in [weights, loss cutoff, scenario excesses]."""
    m, n = scenarios.shape
    cost = np.r_[np.zeros(n), 1.0, np.full(m, 1 / (m * (1 - confidence)))]
    result = linprog(
        cost,
        A_ub=hstack([-scenarios, -np.ones((m, 1)), -eye(m)]),
        b_ub=np.zeros(m),
        A_eq=np.pad(equalities, ((0, 0), (0, m + 1))),
        b_eq=rhs,
        bounds=bounds + [(None, None)] + [(0, None)] * m,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"CVaR optimization failed: {result.message}")
    return result.x[:n]


def optimize_portfolio(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.035,
    max_weight: float = 0.5,
    method: str = "max_sharpe",
    shrinkage: bool = True,
    target: float | None = None,
    *,
    policy: Policy | None = None,
    risk_aversion: float = 4.0,
    confidence: float = 0.95,
) -> pd.Series:
    """Return fully invested weights. Explicit policy supersedes legacy max_weight."""
    if method not in METHODS:
        raise ValueError("Unknown optimization method")
    if (
        not np.isfinite([risk_free_rate, risk_aversion, confidence]).all()
        or risk_aversion <= 0
        or not 0 < confidence < 1
    ):
        raise ValueError("Check risk-free rate, positive risk aversion and confidence.")
    policy = policy or Policy(cap=max_weight)
    lo, hi = policy.bounds(returns.columns)
    mu, cov = estimate(returns, shrinkage)
    n = len(mu)
    bounds = list(zip(lo, hi))
    start = lo + (hi - lo) * ((1 - lo.sum()) / max((hi - lo).sum(), 1e-15))
    eq = np.ones((1, n))
    rhs = np.ones(1)
    if target is not None:
        low, high = _extreme(-mu, lo, hi), _extreme(mu, lo, hi)
        lower, upper = low @ mu, high @ mu
        if not np.isfinite(target) or target < lower - TOL or target > upper + TOL:
            raise ValueError("Unattainable expected return.")
        if upper - lower > TOL:
            start = low + (high - low) * np.clip(
                (target - lower) / (upper - lower), 0, 1
            )
            eq = np.vstack([eq, mu])
            rhs = np.array([1.0, target])

    def objective(w: np.ndarray) -> float:
        variance = w @ cov @ w
        if method == "min_variance":
            return float(variance)
        if method == "mean_variance":
            return float(0.5 * risk_aversion * variance - w @ mu)
        if variance <= 1e-24:
            return 1e10
        if method == "risk_parity":
            shares = w * (cov @ w) / variance
            return float(np.sum((shares - (hi > 0) / (hi > 0).sum()) ** 2))
        return float(-(w @ mu - risk_free_rate) / np.sqrt(variance))

    if method == "min_cvar":
        w = _min_cvar(returns.to_numpy(), confidence, bounds, eq, rhs)
    elif (hi > lo).sum() <= len(rhs) or hi.sum() <= 1 + 1e-12 or lo.sum() >= 1 - 1e-12:
        w = start
    else:
        if method == "max_sharpe" and target is None:
            # At negative excess returns, an interior stationary point can be
            # the worst Sharpe ratio. Seed from a better feasible corner.
            high = _extreme(mu, lo, hi)
            candidates = [start, high]
            if high @ mu <= risk_free_rate:
                for i in np.flatnonzero(hi > lo):
                    priority = mu.copy()
                    priority[i] = np.inf
                    candidates.append(_extreme(priority, lo, hi))
            start = min(candidates, key=objective)
        constraint = {"type": "eq", "fun": lambda w: eq @ w - rhs, "jac": lambda w: eq}
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraint,
            options={"ftol": 1e-11, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")
        w = result.x
    if (
        not np.isfinite(w).all()
        or (w < lo - TOL).any()
        or (w > hi + TOL).any()
        or abs(w.sum() - 1) > TOL
    ):
        raise RuntimeError("Optimizer returned infeasible weights.")
    w = np.clip(w, lo, hi)
    w /= w.sum()
    if target is not None and abs(w @ mu - target) > TOL:
        raise RuntimeError("Return constraint missed.")
    if method in ("max_sharpe", "risk_parity") and standard_deviation(w, cov) <= 1e-12:
        raise ValueError("Zero portfolio volatility")
    return pd.Series(w, index=returns.columns, name="weight")


def efficient_frontier(
    returns: pd.DataFrame,
    policy: Policy | None = None,
    points: int = 25,
    shrinkage: bool = True,
) -> pd.DataFrame:
    """Upper branch from minimum variance to the largest attainable mean."""
    if points < 2:
        raise ValueError("Choose at least two frontier points.")
    mu, cov = estimate(returns, shrinkage)
    policy = policy or Policy()
    peak = _extreme(mu, *policy.bounds(returns.columns))

    def solve(target: float | None) -> np.ndarray:
        return optimize_portfolio(
            returns,
            method="min_variance",
            policy=policy,
            shrinkage=shrinkage,
            target=target,
        ).to_numpy()

    base = solve(None)
    rows = [base]
    if peak @ mu - base @ mu > TOL:
        rows.extend(
            solve(goal) for goal in np.linspace(base @ mu, peak @ mu, points)[1:]
        )
    return pd.DataFrame(
        [
            {"volatility": standard_deviation(w, cov), "expected_return": float(w @ mu)}
            for w in rows
        ]
    )
