# Methodology

## Portfolio estimates and constraints

Each row represents one consecutive trading session. Use simple returns from synchronized adjusted closes. The original Yahoo loader drops incomplete returns without filling prices. The workbench rejects duplicate dates, missing cells and invalid prices. It cannot detect an omitted session shared by all columns. Check the calendar and currency upstream. Annualized estimates use 252 times daily arithmetic mean and covariance. The default covariance estimator is Ledoit–Wolf shrinkage on the supplied universe. Exclusions constrain the weights, so excluded columns can still affect shrinkage. The risk-free rate is a constant annual arithmetic input, default 3.5%.

At every trade, long-only weights sum to one. Each lower bound defaults to zero. The effective upper bound is the smaller of the asset cap and global cap, or zero for an excluded asset. Infeasible bounds, contradictory fixed targets and unknown symbols are rejected. The workbench defaults to a 100% global cap. For compatibility, `optimize_portfolio` defaults to 50% per asset when no explicit policy is supplied. An explicit `Policy` takes precedence over that legacy parameter.

Let μ denote annual means, Σ annual covariance, w the allocation and V = wᵀΣw. Objectives use gross estimates. Transaction costs enter execution. The optimizer's optional scalar `target` imposes an exact annual expected return. The separate rebalancer accepts a vector of target weights.

| Method | Objective |
| --- | --- |
| `min_variance` | Minimize V. |
| `mean_variance` | Maximize wᵀμ − γV/2. Positive γ defaults to 4. Larger γ gives variance more weight. |
| `max_sharpe` | Maximize (wᵀμ − risk-free rate) / √V. Negative excess means can favor concentrated, higher volatility portfolios. |
| `risk_parity` | Minimize squared deviations of wᵢ(Σw)ᵢ/V from equal shares among eligible assets. Bounds can prevent exact parity. |
| `min_cvar` | Minimize daily historical expected shortfall. For N equally weighted scenarios rᵢ and confidence q, minimize z + Σᵢ uᵢ / [N(1 − q)] with unrestricted loss cutoff z and uᵢ ≥ max(0, −rᵢᵀw − z). |

CVaR uses the HiGHS linear solver and allows a fractional final tail observation. High confidence with little history may reduce this criterion to the single worst observation. Other methods use SLSQP with feasibility checks or directly use a uniquely determined allocation. Negative-excess Sharpe searches consider additional feasible starting corners. Sharpe and parity are numerical solutions without a global optimality guarantee. Failures are surfaced. The frontier samples the upper mean–variance branch from constrained minimum variance through maximum attainable mean, solving for minimum variance at each target. Degenerate frontiers collapse to a point. These are historical estimates.

## Risk

VaR and expected shortfall use positive loss convention (negative values indicate gains). Empirical VaR is the boundary of the worst tail, and ES averages that tail with fractional observation weights. Gaussian risk uses sample mean and standard deviation. Drawdown includes initial wealth; Sharpe and Sortino use annualized daily arithmetic excess returns. In-sample metrics assume daily rebalancing without costs.

## Simulation and pricing

Portfolio simulation fits a multivariate normal distribution to historical daily log returns, preserves sample covariance and compounds daily rebalanced portfolio gross returns. Assumes independent identically distributed days, constant moments and no trading costs; does not capture regime changes or fat tails. Simulation is a scenario distribution, not a forecast.

European calls use risk-neutral GBM without dividends, continuous discounting, annual volatility and maturity in years. Independent draws yield a standard error and approximate normal confidence interval. Black-Scholes is the analytic reference. Historical-measure portfolio simulation and risk-neutral pricing are separate.

## Execution and historical comparison

All strategies enter from identical cash after the training period. The default comparison uses 252 return observations, a one-session signal lag and a 21-session review interval. For the return labeled t, the default optimizer fits rows `[t − 253, t − 1)` in zero-based Python notation. The last fitted return ends at t−2. Trades occur at the close of t−1. Positions then earn the close-to-close return ending at t. At each review only the trailing window enters the estimate. The ledger records these three dates. The latest-window trade preview and frontier are separate from the historical engine.

Buy and hold trades once. Periodic reviews use the fixed allocation chosen before the simulation. Optimizers refit at each review. Between reviews, asset values drift with their own realized returns. Restrictions apply at execution. Passive holdings can move outside the bounds, and buy and hold never corrects drift. At a scheduled review the entire trade is skipped when every absolute weight deviation is at or below the threshold and the existing allocation is compliant. Fresh cash or a bound violation triggers full rebalancing. The UI defaults to one percentage point and the API to zero. Sizing and threshold checks assume the execution close is available for contemporaneous marking and fills.

For starting value B including cash, holdings hᵢ and goal wᵢ, solve the self-financing fee equation

```
fee = (cost_bps / 10000) × Σᵢ |(B − fee) wᵢ − hᵢ|
tradeᵢ = (B − fee) wᵢ − hᵢ
```

Both sides are charged, including the initial purchase. The default is 10 bps per side. Signed trades plus fees sum to incoming cash. Fractional positions are allowed. The ledger includes skipped reviews with zero trades. Daily net return equals closing wealth divided by prior wealth minus one. Cumulative return compounds daily net returns. Gross traded value and fees are sums in the portfolio currency. The model omits taxes, market impact, bid–ask spread beyond the configured cost, lot sizes, settlement delays, liquidity constraints, FX conversion and external flows during the backtest.

The older `walk_forward` API retains the `strategy` and `equal_weight` columns, periodic equal-weight benchmark and original start index. It fits through the execution close (signal lag zero), an idealized same-close assumption. It now shares the net-of-fee order accounting, which can slightly change results versus the previous weight-difference approximation. Use `compare_strategies` for the one-session delay.

## Limitations

Choose assets, restrictions, inputs and hyperparameters before evaluation. The engine cannot remove survivorship bias, revisions to historical prices, hindsight in universe selection or repeated tuning on the evaluation period. Yahoo data may change. Dependency ranges are not a lockfile. No calibrated stochastic volatility, sector look-through, historical stress library or formal VaR coverage tests are included. Results describe the supplied history and do not establish predictive performance.
