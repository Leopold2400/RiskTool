"""Standard monetary concepts and immutable, traceable observations."""

from datetime import date
from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

INCOME = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "cost_of_sales": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "gross_profit": ("GrossProfit",),
    "operating_expenses": ("OperatingExpenses",),
    "operating_income": ("OperatingIncomeLoss",),
    "pretax_income": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    ),
    "tax": ("IncomeTaxExpenseBenefit",),
    "net_income": ("NetIncomeLoss",),
}
BALANCE = {
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "receivables": ("AccountsReceivableNetCurrent",),
    "inventory": ("InventoryNet",),
    "current_assets": ("AssetsCurrent",),
    "ppe": ("PropertyPlantAndEquipmentNet",),
    "assets": ("Assets",),
    "payables": ("AccountsPayableCurrent",),
    "commercial_paper": ("CommercialPaper",),
    "current_debt": ("LongTermDebtCurrent",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "noncurrent_debt": ("LongTermDebtNoncurrent",),
    "liabilities": ("Liabilities",),
    "retained_earnings": ("RetainedEarningsAccumulatedDeficit",),
    "equity": (
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "StockholdersEquity",
    ),
}
CASH_FLOW = {
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "investing_cash_flow": ("NetCashProvidedByUsedInInvestingActivities",),
    "financing_cash_flow": ("NetCashProvidedByUsedInFinancingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "depreciation": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
    ),
    "dividends_paid": ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
    "cash_change": (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
    ),
    "fx_effect": (
        "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations",
        "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
}
STATEMENTS = {"Income": INCOME, "Balance": BALANCE, "Cash flow": CASH_FLOW}
TAGS = INCOME | BALANCE | CASH_FLOW


class Fact(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )
    company: str = Field(min_length=1)
    concept: str
    start: date | None = None
    end: date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    unit: str
    scale: Literal[1, 1000, 1000000, 1000000000] = 1
    raw: Decimal
    source: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    origin: Literal["SEC", "PDF"]
    cik: str | None = Field(default=None, pattern=r"^\d{10}$")
    accession: str | None = Field(default=None, pattern=r"^\d{10}-\d{2}-\d{6}$")
    filed: date | None = None
    fiscal_year: int | None = None
    form: Literal["10-K", "10-K/A"] | None = None
    page: int | None = Field(default=None, gt=0)
    column: int | None = Field(default=None, gt=0)
    status: Literal["reported", "review", "verified"]
    note: str = ""

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.concept not in TAGS or self.unit != self.currency:
            raise ValueError(
                "Expected a mapped monetary item with a matching currency unit."
            )
        if self.concept in BALANCE:
            if self.start is not None:
                raise ValueError("Balance sheet observations require an instant.")
        elif self.start is None or not 330 <= (self.end - self.start).days + 1 <= 380:
            raise ValueError("Expected an annual duration of 330–380 days.")
        if self.origin == "SEC":
            if (
                not all(
                    [self.cik, self.accession, self.filed, self.form, self.fiscal_year]
                )
                or self.filed < self.end
                or self.scale != 1
                or self.reference not in TAGS[self.concept]
            ):
                raise ValueError(
                    "Invalid SEC filing reference, date, tag or unit scale."
                )
        elif not self.page or not self.column or self.status == "reported":
            raise ValueError("PDF evidence needs a page, column and manual review.")
        if self.status == "review" and not self.note:
            raise ValueError("Provide the reason for manual review.")
        return self

    @property
    def statement(self) -> str:
        return next(name for name, items in STATEMENTS.items() if self.concept in items)

    @property
    def amount(self) -> Decimal:
        value = self.raw * self.scale
        return (
            abs(value)
            if self.concept in {"capex", "dividends_paid"} and self.origin == "PDF"
            else value
        )

    @property
    def entity(self) -> str:
        return f"{self.company} ({self.cik})" if self.cik else self.company
