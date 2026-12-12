# RiskTool

A Python research prototype for portfolio optimization, financial risk measurement and European option valuation.

## Quick start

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

The option-only example and tests require no market-data connection. Portfolio analysis downloads adjusted prices from Yahoo Finance via yfinance. The end date is exclusive. No credentials are required.

## Features

- Risk-neutral GBM option pricing, Monte Carlo standard errors and Black-Scholes reference.
- Maximum Sharpe, minimum variance and risk-parity optimization with long-only weight caps and Ledoit-Wolf covariance shrinkage.
- Historical and Gaussian VaR/ES, drawdown, Sharpe and Sortino ratios.
- Correlated lognormal portfolio simulation and rolling out-of-sample comparison against equal weights, including trading costs.
- Streamlit dashboard and CLI.

See [METHODOLOGY.md](METHODOLOGY.md) for definitions and limitations. The original experimental stochastic-volatility implementation is available in Git history; its uncalibrated pricing model was replaced by a GBM baseline. Function signatures have changed.

This is educational research software, not investment advice or a production risk system.
