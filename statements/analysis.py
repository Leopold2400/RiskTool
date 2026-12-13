"""No imputation. Missing inputs, mixed periods and unresolved conflicts stay unavailable."""

from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import NamedTuple

import pandas as pd

from .model import TAGS, Fact


class Report(NamedTuple):
    statements: pd.DataFrame
    metrics: pd.DataFrame
    checks: pd.DataFrame
    evidence: pd.DataFrame


def altman(amounts: dict, market_equity: float | None = None) -> float | None:
    """Original public manufacturing Z with operating income as EBIT proxy."""
    a = amounts
    required = [
        "assets",
        "liabilities",
        "current_assets",
        "current_liabilities",
        "retained_earnings",
        "operating_income",
        "revenue",
    ]
    if market_equity is None or not all(pd.notna(a.get(k)) for k in required):
        return None
    if not 0 < market_equity < float("inf") or min(a["liabilities"], a["assets"]) <= 0:
        return None
    return (
        1.2 * (a["current_assets"] - a["current_liabilities"])
        + 1.4 * a["retained_earnings"]
        + 3.3 * a["operating_income"]
        + a["revenue"]
    ) / a["assets"] + 0.6 * market_equity / a["liabilities"]


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b is not None and b > 0 else None


def analyze(
    facts: list[Fact], market_values: dict[tuple[str, str, date], float] | None = None
) -> Report:
    groups = defaultdict(list)
    for fact in facts:
        groups[fact.entity, fact.currency, fact.end].append(fact)
    evidence = []
    statements = []
    checks = []
    metrics = []
    previous = {}
    for (company, currency, end), group in sorted(groups.items()):
        key = (company, currency)
        meta = {"company": company, "currency": currency, "end": end}
        starts = {f.start for f in group if f.start and f.status != "review"}
        start = next(iter(starts)) if len(starts) == 1 else None
        values = {}
        tolerances = {}
        for name in TAGS:
            items = [f for f in group if f.concept == name]
            eligible = [f for f in items if f.status != "review"]
            conflict = len({f.amount for f in eligible}) > 1 or any(
                f.start and f.start != start for f in eligible
            )
            for f in items:
                row = f.model_dump()
                if conflict:
                    row.update(
                        status="review",
                        note="Conflicting amount or annual period. Reconcile source records.",
                    )
                row.update(
                    entity=f.entity,
                    statement=f.statement,
                    raw=str(f.raw),
                    amount_exact=str(f.amount),
                )
                evidence.append(row)
            if eligible and not conflict:
                values[name] = eligible[0].amount
                tolerances[name] = max(f.scale for f in eligible)
        statements.append(
            {
                **meta,
                "start": start,
                **{k: float(values[k]) if k in values else None for k in TAGS},
            }
        )
        equations = {
            "Balance sheet": {"assets": 1, "liabilities": -1, "equity": -1},
            "Gross profit": {"revenue": 1, "cost_of_sales": -1, "gross_profit": -1},
            "Operating income": {
                "gross_profit": 1,
                "operating_expenses": -1,
                "operating_income": -1,
            },
            "Cash movement incl. FX": {
                "operating_cash_flow": 1,
                "investing_cash_flow": 1,
                "financing_cash_flow": 1,
                "fx_effect": 1,
                "cash_change": -1,
            },
        }
        for label, terms in equations.items():
            missing = sorted(terms.keys() - values.keys())
            diff = tol = None
            result = "Unavailable"
            if not missing:
                diff = sum(values[k] * sign for k, sign in terms.items())
                tol = Decimal(sum(tolerances[k] for k in terms)) / 2
                result = "Pass" if abs(diff) <= tol else "Review"
            checks.append(
                {
                    **meta,
                    "check": label,
                    "status": result,
                    "difference": float(diff) if diff is not None else None,
                    "tolerance": float(tol) if tol is not None else None,
                    "missing": ", ".join(missing),
                }
            )
        a = {k: float(v) for k, v in values.items()}
        out = {**meta}
        for metric, num, den in [
            ("gross_margin", "gross_profit", "revenue"),
            ("operating_margin", "operating_income", "revenue"),
            ("net_margin", "net_income", "revenue"),
            ("return_on_assets", "net_income", "assets"),
            ("return_on_equity", "net_income", "equity"),
            ("current_ratio", "current_assets", "current_liabilities"),
            ("cash_ratio", "cash", "current_liabilities"),
            ("liabilities_to_equity", "liabilities", "equity"),
            ("liabilities_to_assets", "liabilities", "assets"),
        ]:
            out[metric] = _ratio(a.get(num), a.get(den))
        out["free_cash_flow"] = (
            a["operating_cash_flow"] - a["capex"]
            if {"operating_cash_flow", "capex"} <= a.keys()
            else None
        )
        prior_end, prior = previous.get(key, (None, {}))
        for name in ["revenue", "net_income", "operating_cash_flow"]:
            multiple = _ratio(a.get(name), prior.get(name))
            out[name + "_growth"] = (
                multiple - 1
                if multiple is not None
                and prior_end
                and start
                and (start - prior_end).days == 1
                else None
            )
        previous[key] = (end, a)
        market = (market_values or {}).get((company, currency, end))
        out["market_equity_input"] = market
        out["altman_z"] = altman(a, market)
        metrics.append(out)
    return Report(
        *(pd.DataFrame(rows) for rows in (statements, metrics, checks, evidence))
    )
