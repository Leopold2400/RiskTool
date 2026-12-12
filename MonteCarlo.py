"""Reproducible GBM simulation and European call valuation (years, decimals)."""
import numpy as np
from scipy.stats import norm


def simulate_asset_price_path(spot=100., drift=.05, volatility=.2, maturity=1.,
                              steps=252, simulations=1000, seed=42):
    """Return paths of shape (simulations, steps+1); drift is annual price drift."""
    if not np.isfinite([spot, drift, volatility, maturity]).all() or spot <= 0 or volatility < 0 or maturity <= 0 or steps < 1 or simulations < 1:
        raise ValueError("Invalid simulation parameters")
    dt = maturity / steps
    z = np.random.default_rng(seed).standard_normal((simulations, steps))
    increments = (drift - volatility**2 / 2) * dt + volatility * np.sqrt(dt) * z
    return spot * np.exp(np.column_stack((np.zeros(simulations), increments.cumsum(axis=1))))


def compute_call_price(spot=100., strike=100., maturity=1., risk_free_rate=.035,
                       volatility=.2, simulations=100000, seed=42):
    """Risk-neutral price, standard error and approximate 95% confidence interval."""
    if not np.isfinite([strike, risk_free_rate]).all() or strike <= 0 or simulations < 2:
        raise ValueError("Invalid option parameters")
    terminal = simulate_asset_price_path(spot, risk_free_rate, volatility, maturity,
                                         1, simulations, seed)[:, -1]
    payoff = np.exp(-risk_free_rate * maturity) * np.maximum(terminal - strike, 0)
    price = float(payoff.mean())
    se = float(payoff.std(ddof=1) / np.sqrt(simulations))
    return dict(price=price, standard_error=se, ci_lower=max(0., price-1.96*se),
                ci_upper=price+1.96*se)


def black_scholes_call(spot, strike, maturity, risk_free_rate, volatility):
    """Analytic European call, no dividends, continuous discounting."""
    if not np.isfinite([spot, strike, maturity, risk_free_rate, volatility]).all() or min(spot, strike, maturity) <= 0 or volatility < 0:
        raise ValueError("Invalid option parameters")
    discounted_strike = strike * np.exp(-risk_free_rate*maturity)
    if volatility == 0:
        return max(spot-discounted_strike, 0.)
    d1 = (np.log(spot/strike)+(risk_free_rate+volatility**2/2)*maturity)/(volatility*np.sqrt(maturity))
    return spot*norm.cdf(d1)-discounted_strike*norm.cdf(d1-volatility*np.sqrt(maturity))
