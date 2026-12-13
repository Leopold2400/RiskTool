# Financial Statement Intelligence

Review annual US GAAP financials, compare companies in a single currency, and follow a standardized number back to its filing or printed row. The application runs independently of the portfolio and earnings dashboards.

## Start

From the repository root, use Python 3.11 or newer. The test environment used Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell activation uses .venv\Scripts\Activate.ps1
python -m pip install -r statements/requirements.txt
python -m streamlit run statements_app.py
python -m pytest -q statements/tests
```

The initial dashboard uses offline SEC extracts. **Comparison** displays the latest annual results and a historical chart. Choose a line item or metric above the chart. The company selector controls **Statements** and **DCF valuation**. **Checks & sources** lists reconciliations and source records for the selected currency. A warning indicates unresolved items. A blank cell means unavailable.

The app keeps imports and confirmations in the current Streamlit session. Export a workbook before leaving. No login, persistent review database or cross-session sharing is provided. Run privately with trusted documents. A live SEC request transmits the requested CIK and your contact in the User-Agent header. The app does not send PDFs to an external extraction service.

## Ingestion

### SEC EDGAR

- Select **SEC EDGAR**, enter a CIK, identifying name and contact email, then choose a history length and fetch. A process-wide lock spaces requests by at least 250 ms. Observe the [SEC fair access policy](https://www.sec.gov/about/developer-resources). If blocked, wait and check contact details. Alternatively upload downloaded files through **Company Facts JSON**.
- The [Company Facts API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) provides structured XBRL facts as JSON. This adapter covers US GAAP annual 10-K and 10-K/A reports with FY focus. It accepts Company Facts JSON, excluding raw XML, Inline XBRL HTML, IFRS, quarterly forms, custom-extension and segment-only concepts. The [mapping](model.py) lists the supported monetary concepts and tag priority. The result is a standardized subset of each statement.
- An accession's latest mapped annual duration end anchors its year. Earlier comparative columns within that accession are ignored. Balance sheet instants must match the end. Annual flows span 330–380 inclusive days, including 52/53-week years. Short transition years and filings lacking a mapped annual flow are outside scope. Grouping by exact date avoids confusing the fiscal year of a filing with an earlier comparative period.
- Among eligible rows for the same end, currency and concept, use the latest filing date, then the first available mapped tag in priority order. Identical records are deduplicated. A later amendment can replace an item. This is a historical reporting view and cannot reconstruct every point-in-time restatement. Check the accession link before relying on a number.
- Example JSON files retain original SEC observations from [Apple](https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json) and [Microsoft](https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json) for the mapped fiscal years 2022–2024. The extracts omit unrelated tags and comparative repeats. They contain 87 and 82 facts respectively. Importing the same CIK replaces its example for this session.

### Annual report PDFs

Choose **Annual report PDF**. Upload a searchable English PDF. Enter a consistent company identifier across pages, the one-based PDF page, statement type, three-letter currency and scale printed on the page. Enter all printed column periods in order from left to right, one per line. Enter dates as YYYY-MM-DD. A balance sheet uses just the end date. Each income and cash flow column uses an inclusive start/end pair.

For example, the [Apple 2024 annual report](https://www.annualreports.com/HostedData/AnnualReportArchive/a/NASDAQ_AAPL_2024.pdf) has USD monetary amounts in millions. PDF pages 32 and 36 use these three flow periods.

```text
2023-10-01/2024-09-28
2022-09-25/2023-09-30
2021-09-26/2022-09-24
```

Page 34 is the balance sheet. Use these two dates.

```text
2024-09-28
2023-09-30
```

Extract each page separately. Expand its review table and check only the rows verified against the original. To correct metadata, reimport the same page and statement or remove it first. To reconcile a PDF with an SEC entity, enter the exact displayed company label including the parenthesized CIK. Distinct labels remain separate.

The parser recognizes selected English labels and US-style decimals, thousands separators and parentheses for negatives. It skips mismatched column counts and flags dashes as unavailable. Unknown labels, footnotes, wrapped rows, complex layouts and scanned images may require manual work. OCR is outside scope. Check the original document for omitted rows. The model stores the printed row, page, column, filename, file digest, raw signed value, scale, currency and dates. **Every PDF candidate starts in review**. Unchecked values cannot feed financial calculations.

## Data quality and accounting

[Fact](model.py) is a frozen Pydantic model. It validates source-specific fields, currency-code format, monetary unit, finite decimal value and instant or duration. Currency is supplied by the SEC unit or PDF reviewer. No currency conversion or automatic scale inference occurs. Standard amounts equal raw value times scale. PDF capex and dividends paid become positive outlay magnitudes while retaining their printed sign in the evidence. SEC payments tags use the reported sign. Financing and investing totals remain signed.

Different accepted amounts for one concept, company, currency and period end are quarantined. Inconsistent duration starts at the same end withhold affected flows. Review the conflicting sources and remove or uncheck incorrect observations. No averaging, carry-forward or zero filling is used. Calculations convert validated amounts to floating point for analysis. Exact decimal strings remain in the workbook.

| Check | Residual |
| --- | --- |
| Balance sheet | Assets − liabilities − equity |
| Gross profit | Revenue − cost of sales − gross profit |
| Operating income | Gross profit − operating expenses − operating income |
| Cash movement | Operating + investing + financing cash flows + FX effect − reported cash change |

Checks are unavailable when any required operand is missing. In particular, an omitted FX line does not imply zero. The rounding tolerance is half the sum of participating display scales. Company Facts values are in base units and may have coarser original precision. Review failures for rounding, attribution of noncontrolling interests and differences in presentation. A failed identity is flagged and the original amounts remain visible.

## Metrics and risk indicators

- Gross, operating and net margins divide the corresponding profit by revenue. Return on assets and equity divide net income by period-end balances. Ending balances can distort returns when capital changes sharply.
- Current and cash ratios divide current assets and cash respectively by current liabilities. Leverage uses total liabilities divided by equity or by assets. These measures include non-interest-bearing obligations.
- Growth in revenue, net income and operating cash flow is current / prior − 1. The start must immediately follow the preceding annual end. Ratios with missing or nonpositive denominators are unavailable. Free cash flow is operating cash flow less capex.
- The dashboard highlights a current ratio below one and negative free cash flow. These are screening signals subject to industry and seasonality.
- Enter period-end market capitalization in the same currency and base units for Altman's original public-manufacturer Z specification. With TA = total assets and TL = total liabilities, the score is `1.2 × working capital / TA + 1.4 × retained earnings / TA + 3.3 × operating income / TA + 0.6 × market equity / TL + revenue / TA`. Operating income is an explicit proxy for EBIT. Working capital is current assets less current liabilities. Market capitalization is an analyst input. Missing inputs or nonpositive TA, TL or market value suppress the score. Scores below 1.81 and above 2.99 mark the traditional distress and upper zones, respectively. Treat the middle range as inconclusive. The model has limited applicability to nonmanufacturers and financial institutions.

## Discounted cash flow

The default basis discounts the reported operating cash flow less capex as a **cash generation proxy**. It may include financing effects and does not determine enterprise or equity value. For an enterprise valuation, select **Analyst-supplied FCFF**, supply normalized annual free cash flow to the firm and use a consistent WACC. Equity value is displayed only if net debt is explicitly provided and equals enterprise value less net debt. No missing debt, market capitalization, share count or cash flow is inferred.

The scenario defaults of five years, 4% annual growth, 10% discount and 2% perpetual growth are editable assumptions. They do not represent company guidance. Year-end cash flows grow at the chosen constant rate. With positive base B, horizon N, growth g, discount r and terminal growth h, the calculation is

```text
CF(t) = B × (1 + g)^t
TV(N) = CF(N) × (1 + h) / (r − h)
PV = sum over t = 1…N of CF(t) / (1 + r)^t + TV(N) / (1 + r)^N
```

The horizon is 1–30 years. Discount must be positive and exceed terminal growth. Negative or zero base flows require an independently justified normalized input. Sensitivity varies discount by one percentage point and terminal growth by half a point per step around the chosen values. Invalid combinations stay blank. The model omits midyear discounting, changing margins and explicit multistage reinvestment assumptions.

## Export and development

**Download Excel report** exports the selected currency across companies. Sheets contain the three standardized statements, ratios, checks and per-observation source records. When a valid DCF exists, the workbook also includes its inputs, forecast and sensitivity grid. It contains a snapshot of calculated values. Source strings are written as text. Raw amounts are preserved as strings to avoid Excel precision loss.

| Module | Responsibility |
| --- | --- |
| model.py | Taxonomy and validated observations |
| edgar.py | SEC requests, annual period and accession selection |
| pdf.py | Text extraction and review candidates |
| analysis.py | Conflict handling, accounting identities, ratios and Z-Score |
| valuation.py | Scenario validation, DCF and sensitivity |
| excel.py | Workbook generation |
| ../statements_app.py | Streamlit workflows and Plotly charts |

Tests use offline SEC excerpts, a generated PDF containing selected reported figures, controlled arithmetic cases, a mocked HTTP client, workbook readback and Streamlit AppTest. To test all applications together, install all three requirements files and run `python -m pytest -q` from the repository root.
