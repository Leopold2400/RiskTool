"""Streamlit entry point for Financial Statement Intelligence."""

from datetime import date
from hashlib import sha256
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from requests import RequestException

from statements.analysis import Report, analyze
from statements.edgar import company_facts, download
from statements.excel import workbook
from statements.model import STATEMENTS, Fact
from statements.pdf import extract
from statements.valuation import Assumptions, dcf, sensitivity

SAMPLES = Path(__file__).parent / "statements" / "samples"


def imports() -> list[Fact]:
    if "imports" not in st.session_state:
        st.session_state.imports = {}
    store = st.session_state.imports
    with st.sidebar:
        st.header("Source library")
        sample = st.checkbox("Apple & Microsoft examples", value=True)
        mode = st.radio(
            "Add statements", ["SEC EDGAR", "Company Facts JSON", "Annual report PDF"]
        )
        try:
            if mode == "SEC EDGAR":
                with st.form("sec"):
                    cik = st.text_input("Numeric CIK", placeholder="0000320193")
                    contact = st.text_input("Name and email for SEC User-Agent")
                    years = st.number_input("Annual filings", 1, 25, 5)
                    if st.form_submit_button("Fetch company facts"):
                        rows = company_facts(download(cik, contact), years)
                        store["SEC " + rows[0].entity] = rows
            elif mode == "Company Facts JSON":
                files = st.file_uploader(
                    "SEC JSON files", type="json", accept_multiple_files=True
                )
                if st.button("Import JSON"):
                    for file in files:
                        rows = company_facts(file.getvalue(), 25)
                        store["SEC " + rows[0].entity] = rows
            else:
                file = st.file_uploader("PDF with a text layer", type="pdf")
                with st.form("pdf"):
                    company = st.text_input("Company identifier")
                    page = st.number_input("PDF page (1-based)", 1, value=1)
                    statement = st.selectbox("Statement", list(STATEMENTS))
                    currency = st.text_input("Currency code", max_chars=3)
                    scale = st.selectbox(
                        "Printed monetary units",
                        [1, 1000, 1000000, 1000000000],
                        index=None,
                    )
                    periods = st.text_area(
                        "Columns from left to right, one per line. Use YYYY-MM-DD for balance sheets or start/end for annual flows.",
                        placeholder="2023-10-01/2024-09-28",
                    )
                    if st.form_submit_button("Extract page for review"):
                        if not file or not scale or not company.strip() or not currency:
                            raise ValueError(
                                "Select the file, company, currency and scale."
                            )
                        spans = []
                        for line in periods.strip().splitlines():
                            dates = [
                                date.fromisoformat(v.strip()) for v in line.split("/")
                            ]
                            if len(dates) != (1 if statement == "Balance" else 2):
                                raise ValueError("Check the required period format.")
                            spans.append(
                                (dates[0] if len(dates) == 2 else None, dates[-1])
                            )
                        rows, notes = extract(
                            file.getvalue(),
                            file.name,
                            page,
                            company,
                            statement,
                            spans,
                            currency.upper(),
                            scale,
                        )
                        for note in notes:
                            st.warning(note)
                        if rows:
                            store[f"{company} • {file.name} p.{page} {statement}"] = (
                                rows
                            )
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RequestException,
        ) as exc:
            st.error(f"Import failed. {exc}")
        for key in list(store):
            if st.button(f"Remove {key}"):
                del store[key]
        st.caption(
            "Session-only imports. The contact is sent to SEC with live requests."
        )
    facts = [f for batch in store.values() for f in batch]
    if sample:
        for path in sorted(SAMPLES.glob("*.json")):
            demo = company_facts(path.read_bytes())
            if not any(f.cik == demo[0].cik for f in facts):
                facts.extend(demo)
    return facts


def review(facts: list[Fact]) -> list[Fact]:
    pending = [f for f in facts if f.origin == "PDF"]
    if not pending:
        return facts
    with st.expander(
        f"Verify {pending[0].company} • page {pending[0].page} ({len(pending)} observations)",
        expanded=True,
    ):
        st.caption(
            "Compare each candidate with its printed row, currency, dates and scale. Only checked values enter calculations. Reimport a page to correct its metadata."
        )
        frame = pd.DataFrame(
            [
                {
                    "verified": False,
                    "company": f.company,
                    "concept": f.concept,
                    "amount": str(f.amount),
                    "currency": f.currency,
                    "scale": f.scale,
                    "start": f.start,
                    "end": f.end,
                    "page": f.page,
                    "column": f.column,
                    "row": f.reference,
                    "source": f.source,
                }
                for f in pending
            ]
        )
        key = sha256(repr(pending).encode()).hexdigest()
        edited = st.data_editor(
            frame,
            disabled=list(frame.columns[1:]),
            hide_index=True,
            key=key,
            width="stretch",
        )
        checked = [
            f.model_copy(
                update={"status": "verified", "note": "Manually confirmed in session."}
            )
            if ok
            else f
            for ok, f in zip(edited.verified, pending)
        ]
    return [f for f in facts if f.origin != "PDF"] + checked


def compare(report: Report) -> None:
    metrics = report.metrics
    latest = metrics.groupby("company").tail(1)
    st.subheader("Latest annual results")
    st.dataframe(
        latest[
            [
                "company",
                "end",
                "net_margin",
                "current_ratio",
                "liabilities_to_assets",
                "revenue_growth",
                "altman_z",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    for row in latest.itertuples():
        flags = []
        if pd.notna(row.current_ratio) and row.current_ratio < 1:
            flags.append("current liabilities exceed current assets")
        if pd.notna(row.free_cash_flow) and row.free_cash_flow < 0:
            flags.append("negative free cash flow")
        if pd.notna(row.altman_z):
            flags.append(
                "Altman distress zone"
                if row.altman_z < 1.81
                else "Altman grey zone"
                if row.altman_z <= 2.99
                else "above the Altman grey zone"
            )
        if flags:
            st.warning(f"{row.company} • " + ", ".join(flags))
    financials = report.statements
    measure = st.selectbox(
        "Compare over time",
        [
            "revenue",
            "net_income",
            "assets",
            "operating_cash_flow",
            *metrics.columns[3:],
        ],
    )
    data = financials if measure in financials else metrics
    if data[measure].notna().any():
        fig = px.line(
            data,
            x="end",
            y=measure,
            color="company",
            markers=True,
            labels={
                "end": "Reporting date",
                measure: measure.replace("_", " ").title(),
            },
        )
        fig.update_traces(connectgaps=False)
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No verified observations for this measure.")
    st.caption(
        "Ratios and growth are decimals. Companies may have different fiscal year ends."
    )
    st.dataframe(metrics, hide_index=True)


def valuation(row: pd.Series) -> dict[str, pd.DataFrame]:
    st.subheader("Discounted cash flows")
    st.caption(
        "User-defined scenarios, in base currency units. Rates below are assumptions, not reported figures."
    )
    mode = st.radio(
        "Valuation basis", ["Operating cash flow less capex", "Analyst-supplied FCFF"]
    )
    proxy = mode.startswith("Operating")
    key = f"{row.company}-{row.end}-{row.currency}"
    if proxy:
        base = row.free_cash_flow
        st.caption(
            "Cash generation proxy only. This present value does not establish enterprise or equity value."
        )
    else:
        base = st.number_input(
            "Normalized annual free cash flow to the firm", value=None, key="fcff" + key
        )
    if pd.isna(base) or base <= 0:
        st.info("A positive base cash flow is required. No substitute was used.")
        return {}
    a, b, c, d = st.columns(4)
    horizon = a.number_input("Years", 1, 30, 5)
    growth = b.number_input("Annual growth (%)", value=4.0) / 100
    discount = c.number_input("Discount (%)" if proxy else "WACC (%)", value=10.0) / 100
    terminal = d.number_input("Terminal growth (%)", value=2.0) / 100
    try:
        params = Assumptions(
            years=horizon, growth=growth, discount=discount, terminal=terminal
        )
        value, forecast = dcf(base, params)
        grid = sensitivity(base, params)
    except ValueError as exc:
        st.warning(str(exc))
        return {}
    st.metric(
        "Present value" if proxy else "Enterprise value", f"{row.currency} {value:,.0f}"
    )
    inputs = {
        "company": row.company,
        "end": row.end,
        "currency": row.currency,
        "basis": mode,
        "base": base,
        **params.model_dump(),
        "present_value": value,
    }
    if not proxy:
        debt = st.number_input("Net debt, optional", value=None, key="debt" + key)
        if debt is not None:
            inputs.update(net_debt=debt, equity_value=value - debt)
            st.metric("Equity value", f"{row.currency} {value - debt:,.0f}")
    st.dataframe(forecast, hide_index=True)
    fig = px.imshow(
        grid.values,
        x=[f"{v:.2%}" for v in grid.columns],
        y=[f"{v:.2%}" for v in grid.index],
        labels={"x": "Terminal growth", "y": "Discount rate", "color": row.currency},
        text_auto=".4s",
        color_continuous_scale="Teal",
        aspect="auto",
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Blank cells have an invalid discount rate or perpetual growth assumption."
    )
    return {
        "DCF assumptions": pd.DataFrame([inputs]),
        "Forecast": forecast,
        "Sensitivity": grid.rename(columns=lambda g: f"growth {g:.2%}").reset_index(),
    }


def main() -> None:
    st.set_page_config(page_title="Financial Statement Intelligence", layout="wide")
    st.title("Financial Statement Intelligence")
    st.caption("Annual reporting • Source-level verification • Scenario valuation")
    raw = imports()
    facts = [f for f in raw if f.origin != "PDF"]
    for batch in st.session_state.imports.values():
        if batch and batch[0].origin == "PDF":
            facts.extend(review(batch))
    if not facts:
        st.info("Use the sidebar to add an annual report or an EDGAR filing.")
        return
    a, b, c = st.columns(3)
    currency = a.selectbox("Reporting currency", sorted({f.currency for f in facts}))
    subset = [f for f in facts if f.currency == currency]
    company = b.selectbox("Company for analysis", sorted({f.entity for f in subset}))
    end = c.selectbox(
        "Period ending",
        sorted({f.end for f in subset if f.entity == company}, reverse=True),
    )
    if "capitalizations" not in st.session_state:
        st.session_state.capitalizations = {}
    market_values = st.session_state.capitalizations
    entity_key = (company, currency, end)
    with st.expander("Altman Z-Score input"):
        st.caption(
            f"Enter market value of equity at {end} in {currency}. The original public manufacturing model uses operating income as an EBIT proxy here."
        )
        market = st.number_input(
            "Market capitalization",
            min_value=0.0,
            value=market_values.get(entity_key),
            key=f"market{company}{currency}{end}",
        )
        if market:
            market_values[entity_key] = market
        else:
            market_values.pop(entity_key, None)
        report = analyze(subset, market_values)
        row = report.metrics.query("company == @company and end == @end").iloc[0]
        if pd.notna(row.altman_z):
            st.metric("Altman Z-Score", f"{row.altman_z:.2f}")
        else:
            st.caption(
                "Unavailable until market equity and all required accounting inputs are present."
            )
    pending = report.evidence.status.eq("review").sum()
    failed = report.checks.status.eq("Review").sum()
    if pending or failed:
        st.warning(
            f"{pending} source records withheld • {failed} accounting checks require review"
        )
    summary, tables, audit, model = st.tabs(
        ["Comparison", "Statements", "Checks & sources", "DCF valuation"]
    )
    with summary:
        compare(report)
    with tables:
        st.caption(
            f"{company} • {currency} in base units. Blank cells have no eligible value."
        )
        df = report.statements.query("company == @company").set_index("end")
        for title, items in STATEMENTS.items():
            st.subheader(title)
            st.dataframe(df[list(items)].T, width="stretch")
    with audit:
        st.subheader("Accounting checks")
        st.dataframe(report.checks, hide_index=True)
        st.subheader("Original observations")
        st.dataframe(report.evidence, hide_index=True)
    with model:
        st.caption(f"{company} • {end} • {currency}")
        scenario = valuation(row)
    st.download_button(
        "Download Excel report",
        workbook(report, scenario),
        "financial-statements.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        on_click="ignore",
    )
    st.caption(
        "Includes all companies in the selected currency and the active valuation, when available. For research only."
    )


if __name__ == "__main__":
    main()
