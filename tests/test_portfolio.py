"""Numerical identities use deterministic toy cases, never reported performance."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from portfolio.dashboard import SAMPLE, read_prices
from portfolio.optimization import METHODS
from risk_metrics import tail_risk
from RiskPortfolio import (
    Policy,
    compare_strategies,
    daily_returns,
    efficient_frontier,
    estimate,
    optimize_portfolio,
    rebalance,
    risk_contributions,
    walk_forward,
)


@pytest.fixture
def returns() -> pd.DataFrame:
    return daily_returns(read_prices(SAMPLE.read_bytes())).iloc[:130]


@pytest.mark.parametrize("method", METHODS)
def test_investment_policy(returns, method):
    policy = Policy(
        cap=0.55,
        minimum={"IBM": 0.2},
        maximum={"AAPL": 0.25},
        excluded=frozenset({"SBUX"}),
    )
    w = optimize_portfolio(returns, method=method, policy=policy)
    assert w.index.equals(returns.columns)
    assert w.sum() == pytest.approx(1)
    assert w.max() <= 0.55000001 and w.min() >= 0
    assert w.IBM >= 0.199999 and w.AAPL <= 0.250001 and w.SBUX == 0


@pytest.mark.parametrize(
    "policy",
    [
        Policy(cap=0.24),
        Policy(minimum={"IBM": 0.6, "MSFT": 0.5}),
        Policy(maximum={"UNKNOWN": 0.2}),
        Policy(minimum={"IBM": 0.2}, excluded=frozenset({"IBM"})),
        Policy(cap=float("nan")),
        Policy(minimum={"AAPL": -0.1}),
    ],
)
def test_bad_policy(returns, policy):
    with pytest.raises(ValueError):
        optimize_portfolio(returns, policy=policy)


def test_exact_mean_variance_and_parity():
    # Orthogonal, equal-variance deviations and different means.
    data = pd.DataFrame({"A": [0.011, -0.009, 0.001, 0.001], "B": [0, 0, 0.01, -0.01]})
    mu, cov = estimate(data)
    gamma = 30.0
    w = optimize_portfolio(
        data, method="mean_variance", max_weight=1, shrinkage=False, risk_aversion=gamma
    )
    assert w.A == pytest.approx(
        0.5 + (mu[0] - mu[1]) / (2 * gamma * cov[0, 0]), abs=1e-5
    )
    data.B *= 2
    parity = optimize_portfolio(
        data, method="risk_parity", max_weight=1, shrinkage=False
    )
    assert parity.A == pytest.approx(2 / 3, abs=1e-5)
    components = risk_contributions(parity, estimate(data)[1])
    assert components[0] == pytest.approx(components[1], abs=1e-6)


def test_max_sharpe_tangency():
    data = pd.DataFrame(
        {"A": [0.012, -0.008, 0.002, 0.002], "B": [0.001, 0.001, 0.011, -0.009]}
    )
    w = optimize_portfolio(data, risk_free_rate=0, max_weight=1, shrinkage=False)
    assert w.A == pytest.approx(2 / 3, abs=1e-5)


def test_cvar_against_fractional_tail_grid(returns):
    data = returns[["MSFT", "IBM"]]
    confidence = 0.965
    w = optimize_portfolio(data, method="min_cvar", max_weight=1, confidence=confidence)
    grid = [
        tail_risk(data.to_numpy() @ [x, 1 - x], confidence)[1]
        for x in np.linspace(0, 1, 1001)
    ]
    assert tail_risk(data @ w, confidence)[1] <= min(grid) + 1e-9


def test_cvar_cutoff_can_be_negative():
    data = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.04, 0.05, 0.06]})
    assert optimize_portfolio(data, method="min_cvar", max_weight=1).B == pytest.approx(
        1.0
    )


def test_frontier_and_equality(returns):
    policy = Policy(cap=0.6)
    points = efficient_frontier(returns, policy, points=11)
    assert len(points) == 11
    assert np.all(points.volatility.diff().dropna() >= -1e-7)
    assert points.expected_return.is_monotonic_increasing
    ordered = np.sort(estimate(returns)[0])
    assert points.expected_return.iloc[-1] == pytest.approx(
        ordered[-1] * 0.6 + ordered[-2] * 0.4
    )
    goal = points.expected_return.iloc[5]
    w = optimize_portfolio(returns, method="min_variance", target=goal, policy=policy)
    assert w @ estimate(returns)[0] == pytest.approx(goal)
    with pytest.raises(ValueError):
        optimize_portfolio(returns, target=ordered[-1] + 1)


def test_self_financing_and_asset_alignment():
    held = pd.Series({"B": 800.0, "A": 200.0})
    target = pd.Series({"A": 0.6, "B": 0.4})
    plan = rebalance(held, target, cash=100, cost_bps=25)
    assert plan.trades.A > 0 and plan.trades.B < 0
    assert plan.trades.sum() + plan.fee == pytest.approx(100.0)
    assert plan.fee == pytest.approx(plan.turnover * 0.0025)
    assert plan.positions.sum() + plan.fee == pytest.approx(1100.0)
    np.testing.assert_allclose(plan.positions / plan.positions.sum(), target)


def test_band_and_forced_liquidation():
    held = pd.Series({"A": 99.0, "B": 1.0})
    target = pd.Series({"A": 1.0, "B": 0.0})
    assert rebalance(held, target, threshold=0.01).turnover == 0
    sale = rebalance(
        held, target, threshold=0.01, policy=Policy(excluded=frozenset({"B"}))
    )
    assert sale.trades.B == -1 and sale.positions.B == 0
    with pytest.raises(ValueError):
        rebalance(held, held / 100, policy=Policy(excluded=frozenset({"B"})))


@pytest.mark.parametrize(
    "args", [{"cost_bps": -1}, {"cash": -1}, {"threshold": 1.1}, {"threshold": np.nan}]
)
def test_bad_orders(args):
    with pytest.raises(ValueError):
        rebalance(pd.Series([5, 5]), pd.Series([0.5, 0.5]), **args)


def test_periodic_drift_and_hold():
    data = pd.DataFrame({"A": [0, 0, 0, 0.5, -0.5], "B": [0] * 5})
    target = pd.Series({"B": 0.5, "A": 0.5})
    bt = compare_strategies(
        data, target, lookback=2, interval=1, methods=[], cost_bps=0.0
    )
    np.testing.assert_allclose(bt.returns.buy_hold, [0.25, -0.30])
    np.testing.assert_allclose(bt.returns.periodic, [0.25, -0.25])
    assert bt.weights["buy_hold"].iloc[1].A == pytest.approx(0.6)
    assert len(bt.ledger.query("strategy == 'buy_hold'")) == 1
    skipped = compare_strategies(
        data, target, lookback=2, interval=1, methods=[], cost_bps=0.0, threshold=0.1
    )
    np.testing.assert_allclose(skipped.returns.periodic, bt.returns.buy_hold)


def test_ledger_and_first_cost(returns):
    target = pd.Series(0.25, index=returns.columns)
    bt = compare_strategies(
        returns, target, lookback=80, interval=10, capital=1000.0, cost_bps=20.0
    )
    assert bt.returns.index.equals(returns.index[81:])
    assert len(bt.ledger) == 1 + 6 * 5
    assert bt.returns.periodic.iat[0] == pytest.approx(
        (1 + returns.iloc[81] @ target) / 1.002 - 1
    )
    np.testing.assert_allclose(bt.ledger.traded * 0.002, bt.ledger.fee, atol=1e-8)
    np.testing.assert_allclose(
        bt.ledger.filter(like="trade_").sum(axis=1) + bt.ledger.fee,
        np.where(bt.ledger.return_date == returns.index[81], 1000, 0),
        atol=1e-8,
    )


def test_no_lookahead_across_multiple_reviews(returns):
    target = pd.Series(0.25, index=returns.columns)
    options = {"lookback": 60, "interval": 20, "cost_bps": 0.0}
    base = compare_strategies(returns, target, **options)
    changed = returns.copy()
    changed.iloc[81:] *= -1
    other = compare_strategies(changed, target, **options)
    pd.testing.assert_frame_equal(base.returns.iloc[:20], other.returns.iloc[:20])
    for name in base.weights:
        pd.testing.assert_frame_equal(
            base.weights[name].iloc[:21], other.weights[name].iloc[:21]
        )
    ledger = base.ledger.dropna(subset=["fit_through"])
    assert (ledger.fit_through < ledger.execution).all()
    assert (ledger.execution < ledger.return_date).all()
    altered = returns.copy()
    altered.iloc[60] *= -2
    lagged = compare_strategies(altered, target, **options)
    for name in METHODS:
        pd.testing.assert_series_equal(
            base.weights[name].iloc[0], lagged.weights[name].iloc[0]
        )


def test_unsorted_and_short_history(returns):
    target = pd.Series(0.25, index=returns.columns)
    for data in [returns.iloc[::-1], returns.iloc[:10], pd.concat([returns, returns])]:
        with pytest.raises(ValueError):
            compare_strategies(data, target, lookback=10)


def test_legacy_columns_and_timing(returns):
    result = walk_forward(returns, lookback=60, rebalance=20)
    assert list(result) == ["strategy", "equal_weight"]
    assert result.index.equals(returns.index[60:])


@pytest.mark.parametrize(
    "csv",
    [
        b"Date,A,A\n2014-01-02,1,2",
        b"Date,A,B\n2014-01-02,,2",
        b"Date,A,B\n2014-01-02,1,-1",
    ],
)
def test_invalid_csv(csv):
    with pytest.raises(ValueError):
        read_prices(csv)


def test_dashboard():
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    next(
        b for b in app.button if b.label == "Calculate trades and compare"
    ).click().run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 3
    assert len(app.metric) == 3


def test_negative_excess_sharpe_avoids_interior_minimum():
    # Identical negative excess means reward greater volatility in this ratio.
    data = pd.DataFrame({"A": [0.01, -0.01, 0, 0], "B": [0, 0, 0.01, -0.01]})
    w = optimize_portfolio(data, max_weight=0.8)
    assert w.max() == pytest.approx(0.8)
