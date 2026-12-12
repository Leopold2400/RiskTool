# Methodology

## Portfolio

Use daily simple returns from adjusted closes, complete-case alignment without forward filling, 252 trading days per year, arithmetic annual mean and annual covariance. Ledoit-Wolf shrinkage is enabled by default for optimization. The annual arithmetic risk-free rate is a configurable constant; daily excess returns use rate/252. SLSQP enforces full investment and long-only bounds; successful termination and feasibility are checked. Max Sharpe and risk parity are numerical solutions, not guaranteed global optima in all cases. Risk parity minimizes squared deviations of fractional variance contributions from equal shares; bounds can prevent exact parity.

## Risk

VaR and expected shortfall use positive loss convention (negative values indicate gains). Empirical VaR is the boundary of the worst tail, and ES averages that tail with fractional observation weights. Gaussian risk uses sample mean and standard deviation. Drawdown includes initial wealth; Sharpe and Sortino use annualized daily arithmetic excess returns. In-sample metrics assume daily rebalancing without costs.

## Simulation and pricing

Portfolio simulation fits a multivariate normal distribution to historical daily log returns, preserves sample covariance and compounds daily rebalanced portfolio gross returns. Assumes independent identically distributed days, constant moments and no trading costs; does not capture regime changes or fat tails. Simulation is a scenario distribution, not a forecast.

European calls use risk-neutral GBM without dividends, continuous discounting, annual volatility and maturity in years. Independent draws yield a standard error and approximate normal confidence interval. Black-Scholes is the analytic reference. Historical-measure portfolio simulation and risk-neutral pricing are separate.

## Backtest

Default training window 252 observations, rebalance every 21 observations, strictly preceding data for each fit. Holdings drift between rebalances. Costs are charged on absolute traded weights (10 bps default), including initial investment; equal-weight benchmark uses identical schedule and cost convention. No taxes, slippage beyond cost assumption, liquidity limits or currency conversion. Universe selection and historical estimation can introduce bias.

## Limitations and future work

No calibrated stochastic volatility, CVaR optimizer, full efficient frontier, sector look-through, historical stress library or formal VaR coverage tests yet. Yahoo data may be revised or incomplete; live data is not a reproducible snapshot. Dependency ranges are not a lockfile. No production guarantees.
