# RiskTool

A Python research prototype for portfolio optimization, financial risk measurement and European option valuation.

## Financial Statement Intelligence

[Open the guide, source references and financial assumptions](statements/README.md). Use Python 3.11+ in an activated environment at the repository root.

```bash
python -m pip install -r statements/requirements.txt
python -m streamlit run statements_app.py
python -m pytest -q statements/tests
```

Compare annual SEC Company Facts and manually verified PDF rows. Inspect statements, ratios, accounting checks, Altman Z-Score inputs and DCF sensitivity, then export an Excel workbook with source references. The initial Apple and Microsoft examples work offline.

## Earnings Intelligence

[Open the setup and methodology guide](earnings/README.md) for the separate FinBERT and event-study dashboard. Run from the repository root in an activated Python 3.12 environment.

```bash
python -m pip install -r earnings/requirements.txt
python -m streamlit run earnings_app.py
```

The bundled example uses Microsoft earnings-call excerpts and historical MSFT and S&P 500 closes. It runs without a model download.

## Portfolio and options quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Activate the virtual environment for your OS
pip install -r requirements.txt
python script.py --option-only
python script.py
streamlit run app.py
python -m pytest
```

## Portfolio workbench

Run `python -m streamlit run app.py` and choose **Rebalancing**. The tab works offline with the bundled historical example. The **Portfolio risk** tab and the full CLI continue to fetch adjusted prices from Yahoo Finance. Yahoo's end date is exclusive.

1. Use the example or upload a UTF-8 CSV with a `Date` column (YYYY-MM-DD) and one column per asset, as in [closes.csv](portfolio/closes.csv). Supply at least two assets and one row per trading session, sorted earliest first. Use positive, synchronized, consistently adjusted closes in one currency. The dashboard needs at least the training window plus four price rows.
2. Enter current asset values and cash for the trade preview. Enter fixed target percentages summing to 100. Set per-asset floors, caps, exclusions and the global cap. To exclude an existing holding, set its floor and target to zero and redistribute the target. Its current value stays in the table for liquidation.
3. Choose a preview strategy and set risk aversion, tail confidence, risk-free rate, review interval, trading cost and threshold. **Calculate trades and compare** shows the current, target and post-review allocations, a constrained efficient frontier, signed orders and fees. A threshold can leave the portfolio at its current weights.
4. Inspect the historical comparison below the preview. Each strategy starts from the same cash capital. The user-entered holdings and latest estimated allocation only affect the preview. Buy and hold buys the fixed target once. Periodic rebalancing reviews the fixed target. Each optimizer refits on rolling history. Download orders, the review ledger and daily net returns for reconciliation.

### Python API

Run from the repository root after installing `requirements.txt`. API rates, weights and thresholds are fractions. Costs are basis points per side.

```python
import pandas as pd
from RiskPortfolio import Policy, compare_strategies, daily_returns, optimize_portfolio, rebalance

prices = pd.read_csv("portfolio/closes.csv", index_col="Date", parse_dates=True)
returns = daily_returns(prices)
policy = Policy(cap=0.6, minimum={"IBM": 0.1}, excluded=frozenset({"SBUX"}))
target = pd.Series({"MSFT": 0.4, "IBM": 0.3, "SBUX": 0.0, "AAPL": 0.3})
goal = optimize_portfolio(returns.tail(252), method="min_cvar", policy=policy)
plan = rebalance(pd.Series(25000., index=prices.columns), goal, policy=policy,
                 cost_bps=10, threshold=0.01)
history = compare_strategies(returns, target, policy=policy, lookback=252,
                             interval=21, cost_bps=10, threshold=0.01)
print(plan.trades, history.returns.tail(), history.ledger.tail())
```

`history.weights[method]` contains daily weights before the labeled return. The [methodology](METHODOLOGY.md) explains the timing, fees, mathematical objectives and limitations. The [sample](portfolio/closes.csv) retains Date, MSFT, IBM, SBUX and AAPL from [Plotly stockdata.csv](https://raw.githubusercontent.com/plotly/datasets/master/stockdata.csv) for 2014-01-02 through 2016-03-01. The source does not establish a uniform dividend adjustment policy. The companies were selected retrospectively. Use this file for demonstration only.

### Architecture and tests

| Component | Responsibility |
| --- | --- |
| `RiskPortfolio.py` | Existing price loader, daily returns and public imports for older scripts |
| `portfolio/optimization.py` | Annual moments, all optimizers and the efficient frontier |
| `portfolio/execution.py` | Investment policy, threshold checks and fee-funded trades |
| `portfolio/backtest.py` | Shared walk-forward loop, ledger and legacy two-column view |
| `portfolio/dashboard.py` | Streamlit workbench and Plotly views inside `app.py` |
| `risk_metrics.py` | Existing risk measures and Monte Carlo portfolio simulation |

Run `python -m pytest -q tests` for portfolio and pricing tests. To include all three applications, install the root, earnings and statements requirements files and run `python -m pytest -q`. Tests use offline examples, analytical cases and controlled perturbations of future observations.

## Features

- Risk-neutral GBM option pricing, Monte Carlo standard errors and Black-Scholes reference.
- Mean–variance, maximum Sharpe, minimum variance, minimum CVaR and risk-parity optimization with long-only weight caps and Ledoit-Wolf covariance shrinkage.
- Historical and Gaussian VaR/ES, drawdown, Sharpe and Sortino ratios.
- Correlated lognormal portfolio simulation and rolling out-of-sample comparison against equal weights, including trading costs.
- Streamlit dashboard and CLI.

See [METHODOLOGY.md](METHODOLOGY.md) for definitions and limitations. The original experimental stochastic-volatility implementation is available in Git history; its uncalibrated pricing model was replaced by a GBM baseline. Function signatures have changed.

This is educational research software, not investment advice or a production risk system.
