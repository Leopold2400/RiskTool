"""Loss-positive risk measures on decimal returns; 252 trading days per year."""
import numpy as np
from scipy.stats import norm


def tail_risk(returns, confidence=.95):
    """Empirical VaR and ES using equally weighted observations and fractional tail mass."""
    losses = -np.asarray(returns,dtype=float).ravel()
    if not len(losses) or not np.isfinite(losses).all() or not 0<confidence<1:
        raise ValueError("Invalid return sample or confidence")
    ordered = np.sort(losses)[::-1]
    mass = (1-confidence)*len(losses)
    full = int(np.floor(mass))
    fraction = mass-full
    es = (ordered[:full].sum()+fraction*ordered[full])/mass
    return float(ordered[int(np.ceil(mass))-1]), float(es)


def parametric_risk(returns, confidence=.95):
    """Gaussian one-period VaR and ES."""
    r = np.asarray(returns,dtype=float).ravel()
    if len(r)<2 or not np.isfinite(r).all() or not 0<confidence<1:
        raise ValueError("Invalid return sample or confidence")
    z = norm.ppf(confidence)
    return float(-r.mean()+r.std(ddof=1)*z), float(-r.mean()+r.std(ddof=1)*norm.pdf(z)/(1-confidence))


def metrics(returns, risk_free_rate=.035, confidence=.95):
    """Daily-rebalanced or realized return series; annualized arithmetic moments."""
    r = np.asarray(returns,dtype=float).ravel()
    if len(r)<2 or not np.isfinite(r).all() or (r<=-1).any() or not np.isfinite(risk_free_rate):
        raise ValueError("Invalid returns or rate")
    wealth = np.r_[1., np.cumprod(1+r)]
    drawdown = 1-wealth/np.maximum.accumulate(wealth)
    excess = r-risk_free_rate/252
    vol = r.std(ddof=1)*np.sqrt(252)
    downside = np.sqrt(np.mean(np.minimum(excess,0)**2))*np.sqrt(252)
    var, es = tail_risk(r, confidence)
    pvar, pes = parametric_risk(r, confidence)
    return {"annual_return":float(r.mean()*252), "annual_volatility":float(vol),
            "sharpe":float(excess.mean()*252/vol) if vol>0 else np.nan,
            "sortino":float(excess.mean()*252/downside) if downside>0 else np.nan,
            "max_drawdown":float(drawdown.max()), "historical_var":var,
            "historical_es":es, "normal_var":pvar, "normal_es":pes}


def simulate_portfolio(returns, weights, days=252, simulations=10000, seed=42):
    """Correlated log-return simulation under historical estimates; daily rebalancing."""
    r = np.asarray(returns,dtype=float)
    w = np.asarray(weights,dtype=float)
    if r.ndim!=2 or len(r)<2 or w.shape!=(r.shape[1],) or not np.isfinite(r).all() or (r<=-1).any() or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1) or days<1 or simulations<2:
        raise ValueError("Invalid simulation inputs")
    log_r = np.log1p(r)
    cov = np.atleast_2d(np.cov(log_r,rowvar=False))
    rng = np.random.default_rng(seed)
    wealth = np.ones(simulations)
    for _ in range(days):
        draws = rng.multivariate_normal(log_r.mean(axis=0),cov,size=simulations)
        wealth *= np.exp(draws) @ w
    return wealth-1
