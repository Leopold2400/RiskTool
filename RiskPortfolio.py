"""Long-only portfolio estimation, optimization and out-of-sample evaluation."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252
DEFAULT_TICKERS = ["SPY", "BND", "GLD", "QQQ", "VTI"]


def load_prices(tickers, start, end):
    """Download adjusted closing prices; end date is exclusive."""
    import yfinance as yf
    tickers = list(tickers)
    if not tickers or len(set(tickers)) != len(tickers):
        raise ValueError("Provide unique tickers")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty or "Close" not in raw:
        raise ValueError("No closing prices returned")
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    prices = prices.reindex(columns=tickers).sort_index()
    if prices.isna().all().any() or (prices <= 0).any().any():
        raise ValueError("Missing or nonpositive asset prices")
    return prices


def daily_returns(prices):
    """Aligned simple returns; do not forward-fill missing prices."""
    returns = prices.pct_change(fill_method=None).dropna()
    validate_returns(returns)
    return returns


def validate_returns(returns):
    if returns.shape[0] < 2 or returns.shape[1] < 1 or not np.isfinite(returns.to_numpy()).all() or (returns <= -1).any().any():
        raise ValueError("Need at least two finite observations and returns above -100%")


def estimate(returns, shrinkage=False):
    """Annualized arithmetic mean and covariance."""
    validate_returns(returns)
    cov = LedoitWolf().fit(returns).covariance_ if shrinkage else returns.cov().to_numpy()
    return returns.mean().to_numpy()*TRADING_DAYS, cov*TRADING_DAYS


def standard_deviation(weights, cov_matrix):
    w = np.asarray(weights)
    return float(np.sqrt(max(0., w @ cov_matrix @ w)))


def optimize_portfolio(returns, risk_free_rate=.035, max_weight=.5,
                       method="max_sharpe", shrinkage=True, target=None):
    """Return labeled weights; SLSQP solution checked for feasibility."""
    mu, cov = estimate(returns, shrinkage)
    n = len(mu)
    if not np.isfinite([risk_free_rate, max_weight]).all() or not 0 < max_weight <= 1 or n*max_weight < 1:
        raise ValueError("Infeasible weight cap or invalid rate")
    if method not in ("max_sharpe", "min_variance", "risk_parity"):
        raise ValueError("Unknown optimization method")
    def objective(w):
        vol = standard_deviation(w, cov)
        if method == "min_variance":
            return vol**2
        if vol <= 1e-12:
            return 1e10
        if method == "risk_parity":
            shares = w*(cov @ w)/vol**2
            return float(np.sum((shares-1/n)**2))
        return -(w @ mu-risk_free_rate)/vol
    constraints = [{"type":"eq", "fun":lambda w: w.sum()-1}]
    if target is not None:
        constraints.append({"type":"eq", "fun":lambda w: w @ mu-target})
    result = minimize(objective, np.full(n, 1/n), method="SLSQP",
                      bounds=[(0,max_weight)]*n, constraints=constraints,
                      options={"ftol":1e-12,"maxiter":1000})
    w = result.x
    if not result.success or not np.isfinite(w).all() or abs(w.sum()-1)>1e-6 or w.min() < -1e-6 or w.max()>max_weight+1e-6 or (target is not None and abs(w@mu-target)>1e-6):
        raise RuntimeError(f"Optimization failed: {result.message}")
    if method != "min_variance" and standard_deviation(w,cov)<=1e-12:
        raise ValueError("Zero portfolio volatility")
    return pd.Series(w, index=returns.columns, name="weight")


def risk_contributions(weights, covariance):
    """Component contributions to annual portfolio volatility."""
    w = np.asarray(weights)
    vol = standard_deviation(w, covariance)
    if vol <= 0:
        raise ValueError("Zero portfolio volatility")
    return w*(covariance @ w)/vol


def walk_forward(returns, lookback=252, rebalance=21, cost_bps=10., **kwargs):
    """Hold weights between rebalances; charge proportional traded notional."""
    validate_returns(returns)
    if lookback < 2 or rebalance < 1 or len(returns)<=lookback or not np.isfinite(cost_bps) or not 0<=cost_bps<=1000:
        raise ValueError("Invalid backtest parameters")
    w = None
    output = []
    benchmark = []
    equal = None
    for i in range(lookback,len(returns)):
        cost = bench_cost = 0.
        if (i-lookback)%rebalance == 0:
            new = optimize_portfolio(returns.iloc[i-lookback:i], **kwargs).to_numpy()
            eq = np.full(len(new),1/len(new))
            cost = cost_bps/10000*(1. if w is None else np.abs(new-w).sum())
            bench_cost = cost_bps/10000*(1. if equal is None else np.abs(eq-equal).sum())
            w, equal = new, eq
        r = returns.iloc[i].to_numpy()
        gross, bench_gross = w@r, equal@r
        output.append((1-cost)*(1+gross)-1)
        benchmark.append((1-bench_cost)*(1+bench_gross)-1)
        w = w*(1+r)/(1+gross)
        equal = equal*(1+r)/(1+bench_gross)
    return pd.DataFrame({"strategy":output,"equal_weight":benchmark}, index=returns.index[lookback:])
