"""Offline checks using the SEC extracts and controlled validation cases."""

import json
from datetime import date
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

pytest.importorskip("pydantic", minversion="2.7")
pytest.importorskip("pdfplumber")
pytest.importorskip("openpyxl")
pytest.importorskip("reportlab")
from openpyxl import load_workbook
from pydantic import ValidationError
from reportlab.pdfgen.canvas import Canvas
from streamlit.testing.v1 import AppTest

from statements.analysis import altman, analyze
from statements.edgar import company_facts, download
from statements.excel import workbook
from statements.model import Fact
from statements.pdf import extract
from statements.valuation import Assumptions, dcf, sensitivity

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "statements" / "samples"
APPLE = (SAMPLES / "0000320193.json").read_bytes()
MSFT = (SAMPLES / "0000789019.json").read_bytes()


def test_sec_selection_and_metadata():
    rows = company_facts(APPLE, 2)
    assert {r.end.year for r in rows} == {2023, 2024}
    revenue = next(r for r in rows if r.concept == "revenue" and r.end.year == 2024)
    assert revenue.amount == 391035000000
    assert revenue.start == date(2023, 10, 1)
    assert revenue.currency == revenue.unit == "USD"
    assert revenue.accession == "0000320193-24-000123"
    assert revenue.accession in revenue.source
    assert revenue.reference == "RevenueFromContractWithCustomerExcludingAssessedTax"


def test_no_comparative_or_quarter_leak():
    d = json.loads(APPLE)
    facts = d["facts"]["us-gaap"][
        "RevenueFromContractWithCustomerExcludingAssessedTax"
    ]["units"]["USD"]
    facts.extend(
        [
            facts[-1] | {"start": "2024-07-01", "val": 1},
            facts[-1] | {"form": "10-Q", "val": 2},
            facts[-1] | {"start": "2022-09-25", "end": "2023-09-30", "val": 3},
        ]
    )
    result = analyze(company_facts(json.dumps(d).encode()))
    assert result.statements.revenue.tolist() == [
        394328000000,
        383285000000,
        391035000000,
    ]


def test_sec_client():
    with patch("statements.edgar.requests.get") as request:
        request.return_value.content = APPLE
        assert download("320193", "Research team team@example.org") == APPLE
        assert request.call_args.args[0].endswith("CIK0000320193.json")
        assert "team@example.org" in request.call_args.kwargs["headers"]["User-Agent"]
        request.return_value.raise_for_status.assert_called_once()
    for cik, contact in [("bad", "Team a@example.org"), ("320193", "anonymous")]:
        with pytest.raises(ValueError):
            download(cik, contact)


@pytest.mark.parametrize(
    "change",
    [
        {"currency": "usd"},
        {"unit": "shares"},
        {"scale": 1000},
        {"accession": None},
        {"raw": "NaN"},
        {"reference": "unknown"},
        {"filed": "1999-01-01"},
        {"start": None},
    ],
)
def test_bad_provenance(change):
    row = next(f for f in company_facts(APPLE) if f.concept == "net_income")
    with pytest.raises(ValidationError):
        Fact.model_validate(row.model_dump() | change)


def test_conflicting_values_quarantined():
    rows = company_facts(APPLE, 1)
    assets = next(f for f in rows if f.concept == "assets")
    result = analyze([*rows, assets.model_copy(update={"raw": assets.raw + 1})])
    assert pd.isna(result.statements.assets.iat[0])
    assert result.evidence.status.eq("review").sum() == 2
    assert pd.isna(result.metrics.return_on_assets.iat[0])


def test_fx_and_margins():
    report = analyze(company_facts(MSFT) + company_facts(APPLE))
    assert len(report.metrics) == 6
    a = report.metrics.iloc[2]
    assert a.net_margin == pytest.approx(93736 / 391035)
    assert a.liabilities_to_equity == pytest.approx(308030 / 56950)
    assert a.current_ratio == pytest.approx(152987 / 176392)
    assert a.revenue_growth == pytest.approx(391035 / 383285 - 1)
    assert a.free_cash_flow == 108807000000
    cash = report.checks[report.checks.check == "Cash movement incl. FX"]
    assert cash.status.tolist() == ["Unavailable"] * 3 + ["Pass"] * 3
    assert report.checks[report.checks.check == "Balance sheet"].status.eq("Pass").all()


def test_missing_year_and_currency():
    rows = company_facts(APPLE)
    data = [f for f in rows if f.end.year != 2023]
    euro = [
        f.model_copy(update={"currency": "EUR", "unit": "EUR"})
        for f in rows
        if f.end.year == 2023
    ]
    result = analyze(data + euro)
    assert result.metrics.revenue_growth.isna().all()
    assert len(result.metrics) == 3


def test_failed_check_and_missing_capex():
    data = [
        f.model_copy(update={"raw": f.raw + 10}) if f.concept == "assets" else f
        for f in company_facts(APPLE, 1)
        if f.concept != "capex"
    ]
    report = analyze(data)
    assert report.checks.iloc[0].status == "Review"
    assert report.checks.iloc[0].difference == 10
    assert pd.isna(report.metrics.free_cash_flow.iat[0])


def test_altman_and_missing_inputs():
    # Dimensionless arithmetic test only.
    a = {
        "assets": 100,
        "current_assets": 40,
        "current_liabilities": 30,
        "liabilities": 50,
        "retained_earnings": 20,
        "operating_income": 10,
        "revenue": 90,
    }
    assert altman(a, 100) == pytest.approx(0.12 + 0.28 + 0.33 + 1.2 + 0.9)
    assert altman(a) is None
    assert altman(a | {"assets": 0}, 100) is None
    assert altman({}, 100) is None


def pdf_data(lines):
    stream = BytesIO()
    doc = Canvas(stream)
    for i, line in enumerate(lines):
        doc.drawString(35, 770 - i * 20, line)
    doc.showPage()
    doc.save()
    return stream.getvalue()


def test_pdf_review_and_sign():
    periods = [
        (date(2023, 10, 1), date(2024, 9, 28)),
        (date(2022, 9, 25), date(2023, 9, 30)),
    ]
    data = pdf_data(
        [
            "Payments for acquisition of property, plant and equipment (9,447) (10,959)",
            "Cash generated by operating activities 118,254 110,543",
            "Dividends paid - -",
            "Net cash from financing 1",
        ]
    )
    rows, notes = extract(
        data, "report.pdf", 1, "Apple", "Cash flow", periods, "USD", 1000000
    )
    assert len(rows) == 4 and len(notes) == 3
    assert all(f.status == "review" for f in rows)
    assert (
        rows[0].page == 1
        and rows[0].raw == Decimal(-9447)
        and rows[0].amount == 9447000000
    )
    assert rows[1].column == 2 and "SHA256" in rows[0].source
    assert analyze(rows).metrics.free_cash_flow.isna().all()
    confirmed = [f.model_copy(update={"status": "verified"}) for f in rows]
    assert analyze(confirmed).metrics.free_cash_flow.iat[-1] == 108807000000


def test_pdf_no_text():
    with pytest.raises(ValueError, match="text layer"):
        extract(
            pdf_data([]),
            "blank.pdf",
            1,
            "Company",
            "Balance",
            [(None, date(2024, 1, 1))],
            "USD",
            1,
        )


def test_perpetuity_and_sensitivity():
    params = Assumptions(growth=0, terminal=0, discount=0.1)
    value, flows = dcf(1, params)
    assert value == pytest.approx(10)
    assert flows.present_value.sum() == pytest.approx(value)
    grid = sensitivity(1, params)
    assert grid.iloc[2, 2] == pytest.approx(value)
    assert grid.iloc[0, 2] > value > grid.iloc[-1, 2]
    assert grid.iloc[2, 0] < value < grid.iloc[2, -1]
    near = Assumptions(discount=0.03, terminal=0.025)
    assert pd.isna(sensitivity(1, near).iloc[0, 4])


@pytest.mark.parametrize(
    "change",
    [
        {"discount": 0.02},
        {"terminal": 0.1},
        {"growth": -1},
        {"years": 0},
        {"discount": float("inf")},
    ],
)
def test_dcf_constraints(change):
    with pytest.raises(ValidationError):
        Assumptions(**change)


def test_workbook_preserves_sources_and_rejects_formulas():
    rows = [f.model_copy(update={"company": "=1+1"}) for f in company_facts(APPLE, 1)]
    report = analyze(rows)
    _, forecast = dcf(1, Assumptions())
    book = load_workbook(BytesIO(workbook(report, {"Forecast": forecast})))
    assert {
        "Income",
        "Balance",
        "Cash flow",
        "Metrics",
        "Checks",
        "Sources",
        "Forecast",
    } <= set(book.sheetnames)
    assert book["Sources"]["A2"].data_type == "s"
    assert book["Sources"].max_row == len(rows) + 1
    assert book["Income"]["E2"].value == 391035000000


def test_dashboard():
    app = AppTest.from_file(str(ROOT / "statements_app.py"), default_timeout=30).run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 2
    market = next(
        box for box in app.number_input if box.label == "Market capitalization"
    )
    market.set_value(100.0).run()
    assert not app.exception and app.metric[0].label == "Altman Z-Score"
    next(r for r in app.radio if r.label == "Valuation basis").set_value(
        "Analyst-supplied FCFF"
    ).run()
    assert not app.exception and len(app.get("plotly_chart")) == 1


def test_pdf_ambiguous_separator():
    rows, warnings = extract(
        pdf_data(["Total assets 12,34"]),
        "ambiguous.pdf",
        1,
        "Company",
        "Balance",
        [(None, date(2024, 9, 28))],
        "USD",
        1,
    )
    assert not rows and warnings


def test_pdf_only_dashboard_keeps_unconfirmed_values_out():
    data = pdf_data(["Total assets 364,980"])
    rows, _ = extract(
        data,
        "report.pdf",
        1,
        "Apple",
        "Balance",
        [(None, date(2024, 9, 28))],
        "USD",
        1000000,
    )
    app = AppTest.from_file(str(ROOT / "statements_app.py"), default_timeout=30)
    app.session_state["imports"] = {"pdf": rows}
    app.run()
    app.checkbox[0].uncheck().run()
    assert not app.exception
    assert len(app.get("plotly_chart")) == 0
    assert any("withheld" in w.value for w in app.warning)
