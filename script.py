"""Command-line entry point for portfolio analytics and option pricing."""
import argparse
from MonteCarlo import compute_call_price, black_scholes_call
from RiskPortfolio import DEFAULT_TICKERS, load_prices, daily_returns, optimize_portfolio, walk_forward
from risk_metrics import metrics, simulate_portfolio, tail_risk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-30")
    parser.add_argument("--risk-free-rate", type=float, default=.035)
    parser.add_argument("--option-only", action="store_true")
    args = parser.parse_args()
    print("Call Monte Carlo:", compute_call_price(risk_free_rate=args.risk_free_rate))
    print("Black-Scholes:", black_scholes_call(100,100,1,args.risk_free_rate,.2))
    if args.option_only:
        return
    r = daily_returns(load_prices(args.tickers,args.start,args.end))
    w = optimize_portfolio(r,risk_free_rate=args.risk_free_rate)
    print("Weights:\n",w)
    print("In-sample metrics:",metrics(r@w,args.risk_free_rate))
    print("One-year simulated VaR/ES:",tail_risk(simulate_portfolio(r,w)))
    if len(r)>252:
        backtest = walk_forward(r,risk_free_rate=args.risk_free_rate)
        print("Out-of-sample:",{c:metrics(backtest[c],args.risk_free_rate) for c in backtest})


if __name__ == "__main__":
    main()
