"""Finite-horizon, year-end DCF with perpetual growth and scenario analysis."""

from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Assumptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    years: int = Field(default=5, ge=1, le=30)
    growth: float = Field(default=0.04, gt=-1)
    discount: float = Field(default=0.10, gt=0)
    terminal: float = Field(default=0.02, gt=-1)

    @model_validator(mode="after")
    def valid_spread(self) -> Self:
        if self.discount <= self.terminal:
            raise ValueError("Discount rate must exceed terminal growth.")
        return self


def dcf(base: float, params: Assumptions) -> tuple[float, pd.DataFrame]:
    if not np.isfinite(base) or base <= 0:
        raise ValueError("A positive, verified base cash flow is required.")
    t = np.arange(1, params.years + 1)
    flows = base * (1 + params.growth) ** t
    factors = (1 + params.discount) ** (-t.astype(float))
    terminal = np.zeros(len(t))
    terminal[-1] = (
        flows[-1] * (1 + params.terminal) / (params.discount - params.terminal)
    )
    pv = (flows + terminal) * factors
    if not np.isfinite(pv.sum()):
        raise ValueError("Non-finite valuation. Check input ranges.")
    return float(pv.sum()), pd.DataFrame(
        {
            "year": t,
            "cash_flow": flows,
            "discount_factor": factors,
            "terminal_value": terminal,
            "present_value": pv,
        }
    )


def sensitivity(base: float, params: Assumptions) -> pd.DataFrame:
    rates = params.discount + np.arange(-2, 3) * 0.01
    growth = params.terminal + np.arange(-2, 3) * 0.005
    grid = pd.DataFrame(index=rates, columns=growth, dtype=float)
    grid.index.name = "discount"
    for r in rates:
        for g in growth:
            if r > max(0, g) and g > -1:
                scenario = Assumptions(
                    **(params.model_dump() | {"discount": r, "terminal": g})
                )
                grid.loc[r, g] = dcf(base, scenario)[0]
    return grid
