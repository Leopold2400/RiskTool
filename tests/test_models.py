import numpy as np
import pandas as pd
import pytest
from MonteCarlo import compute_call_price, black_scholes_call, simulate_asset_price_path
from RiskPortfolio import optimize_portfolio, walk_forward, daily_returns
from risk_metrics import tail_risk, metrics, simulate_portfolio


def sample():
    return pd.DataFrame(np.random.default_rng(42).normal(.0005,.01,(320,3)),columns=list("ABC"))


def test_option_reference():
    result = compute_call_price(simulations=200000)
    reference = black_scholes_call(100,100,1,.035,.2)
    assert abs(result["price"]-reference)<4*result["standard_error"]
    assert black_scholes_call(100,100,1,0,0)==0


def test_paths():
    a = simulate_asset_price_path(steps=5,simulations=3)
    assert a.shape==(3,6)
    assert np.allclose(a[:,0],100)
    assert np.array_equal(a,simulate_asset_price_path(steps=5,simulations=3))


@pytest.mark.parametrize("method",["max_sharpe","min_variance","risk_parity"])
def test_weights(method):
    w=optimize_portfolio(sample(),method=method)
    assert w.sum()==pytest.approx(1)
    assert w.min()>=-1e-6 and w.max()<=.500001


def test_infeasible():
    with pytest.raises(ValueError):
        optimize_portfolio(sample(),max_weight=.2)


def test_tail_and_drawdown():
    assert tail_risk([-.2,-.1,0,.1],.5)==pytest.approx((.1,.15))
    assert metrics([-.2,.1])["max_drawdown"]==pytest.approx(.2)


def test_backtest():
    r=sample()
    bt=walk_forward(r,lookback=252)
    assert len(bt)==68 and bt.index[0]==r.index[252]
    changed=r.copy()
    changed.iloc[253:]=0
    assert walk_forward(changed,lookback=252).iloc[0].equals(bt.iloc[0])


def test_simulation():
    r=sample()
    x=simulate_portfolio(r,[.3,.3,.4],days=3,simulations=100)
    assert len(x)==100 and np.all(x>-1)
    assert np.array_equal(x,simulate_portfolio(r,[.3,.3,.4],days=3,simulations=100))


def test_missing_prices():
    p=pd.DataFrame({"A":[100,110,np.nan,120,132,145.2]})
    assert np.allclose(daily_returns(p).to_numpy(),.1)
