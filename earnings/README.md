# Earnings Intelligence

Explore how the tone of English earnings calls varies across fiscal quarters and how it relates to historical stock returns around each call. The dashboard starts with four Microsoft excerpts. You can inspect each sentence, its probabilities and the risk keywords it matched.

## Run locally

From the repository root with Python 3.12 and a writable working directory, run the following commands. The portfolio application has its own dependencies and entry point.

```bash
python -m venv .venv
source .venv/bin/activate
# In Windows PowerShell use .venv\Scripts\Activate.ps1 instead
python -m pip install -r earnings/requirements.txt
python -m streamlit run earnings_app.py
```

For a smaller Linux CPU installation, install PyTorch from the [official CPU wheel index](https://pytorch.org/get-started/locally/) before installing the requirements. The bundled results work offline after installation. Analyzing new transcripts downloads [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) on first use (about 438 MB of weights). Inference runs on CPU on the Streamlit host. Allow time for long calls. If the download fails, verify access to Hugging Face and write permissions for the Hugging Face cache.

1. Choose **Microsoft excerpts** to explore the charts and download the two CSV templates.
2. Choose **My calls**, upload a calls CSV and click **Analyze & save**. A batch commits atomically. Reimporting a ticker and quarter replaces its previous record. A conflicting event date for another quarter rolls back the batch.
3. Pick one ticker. **Quarterly view** shows the latest metrics and the history. **Sentence evidence** filters one call by topic and exposes the original transcript and source.
4. In **Event study**, upload aligned closes for that ticker and one benchmark. Move the window endpoints around session zero. Inspect individual events, the scatter plot and the cumulative paths. Download quarterly metrics or session-level returns as CSV. Exported returns are decimals.

The local file `earnings.sqlite3` holds plaintext transcripts, sources, model revision and sentence results. Prices are read for the session only. The sample is separate. All sessions using the same working directory share the database. Use a private, trusted environment with licensed inputs. Back up the database before replacing data. With Streamlit stopped, moving it aside starts a fresh library. Do not expose this single-user app publicly with sensitive data.

## Input contracts

Use UTF-8 comma-separated files with headers. Quote text containing commas or newlines and double embedded quotes. See [calls.csv](samples/calls.csv) and [prices.csv](samples/prices.csv).

| Calls field | Meaning |
| --- | --- |
| ticker | Symbol, normalized to uppercase. A file may contain several companies. |
| quarter | Issuer fiscal year and quarter in YYYYQ1 through YYYYQ4 format. |
| event_date | YYYY-MM-DD, the first regular trading session able to react to the call. |
| transcript | English text, one complete call or clearly identified excerpt per row. |
| source | Optional reference or provenance. |

Use the exchange's local date for a pre-open or intraday call and the next trading session for an after-close or non-trading-day call. For intraday calls, the daily return also includes earlier trading. Check times yourself. The application never shifts a supplied date. Fiscal labels can differ from the calendar quarter of the call.

| Prices field | Meaning |
| --- | --- |
| ticker, benchmark | One constant, distinct pair of symbols. |
| date | YYYY-MM-DD, unique per row. |
| stock_close, benchmark_close | Positive, finite closes for the same trading session. |

Supply every XNYS regular session in the price range, including the close before the first requested return. The US calendar is a proxy for stocks sharing NYSE trading holidays. Early closes count as sessions. Internal gaps and extra dates reject the file. Check corporate actions, currencies, calendars and dividend treatment before import. Prefer comparable adjusted series. No conversion, adjustment or forward filling occurs here.

## Measurement

**Sentiment.** PySBD splits English text into sentences. Speaker names, questions and disclaimers remain unless removed upstream. FinBERT processes batches of up to 16 sentences, truncating each to 512 tokens including special tokens. The full sentence remains visible. Softmax probabilities are ordered using the model configuration. The largest probability sets the label. For sentence i, score = P(positive) − P(negative). The call score is the equal-weight mean over all sentences, including neutral labels, in [−1, 1]. Negative share counts negative labels divided by sentence count. Change is the current score minus the preceding fiscal quarter for that ticker and is blank across gaps. Model probabilities can be miscalibrated. Language, speaker mix, selection and transcription errors can move the results.

**Risk topics.** Case-insensitive word-boundary patterns in [nlp.py](nlp.py) cover liquidity, credit and leverage, profitability, market and FX, operations, demand, and legal and regulatory issues. A sentence may count once in several categories and once in the overall tagged count. Negation and direction are ignored. For example, “no defaults” still matches credit. Review the sentence before drawing conclusions.

**Market-adjusted event study.** Simple close-to-close return for series j on session t is `R(j,t) = close(j,t) / close(j,t−1) − 1`. The benchmark is the expected return, implicitly setting alpha to zero and beta to one. No estimation window is fitted.

- `AR(t) = R(stock,t) − R(benchmark,t)`.
- `CAR[a,b] = sum of AR(t) from a through b`, inclusive. The default [−1,+1] uses three trading returns and four closes. Each plotted path starts accumulating at the left endpoint. This arithmetic sum differs from compounded buy-and-hold performance.
- Missing session-zero returns and incomplete windows are excluded with reasons. Overlaps are retained with a warning. Pearson correlation pairs one call score with one final CAR per complete event. It is omitted for fewer than three pairs or either constant variable. The minimum is a display rule with no claim of statistical significance.

Earnings releases, guidance and other news can precede the call. The transcript may become available after the window. Overlap, serial dependence, market exposure, small samples and window selection can distort correlations. The model may have trained on later material. This is retrospective research, with no causal inference, trade simulation, forecast or investment recommendation.

## Sample provenance and reproduction

Two selected sentences per call cover company revenue and gross margin. The FY2015 Q4 selection omits intervening commentary. Whitespace was normalized. The source documents contain further context on accounting adjustments. All four webcasts began at 5:30 pm Eastern, after the regular close.

| Fiscal quarter | Microsoft webcast | First reaction session | Original transcript |
| --- | --- | --- | --- |
| 2015Q3 | [2015-04-23](https://www.microsoft.com/en-us/investor/earnings/fy-2015-q3/press-release-webcast) | 2015-04-24 | [DOCX](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY15Q3) |
| 2015Q4 | [2015-07-21](https://www.microsoft.com/en-us/investor/earnings/fy-2015-q4/press-release-webcast) | 2015-07-22 | [DOCX](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY15Q4) |
| 2016Q1 | [2015-10-22](https://www.microsoft.com/en-us/investor/earnings/fy-2016-q1/press-release-webcast) | 2015-10-23 | [DOCX](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY16Q1) |
| 2016Q2 | [2016-01-28](https://www.microsoft.com/en-us/investor/earnings/fy-2016-q2/press-release-webcast) | 2016-01-29 | [DOCX](https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/TranscriptFY16Q2) |

Prices come from [Plotly stockdata.csv](https://raw.githubusercontent.com/plotly/datasets/master/stockdata.csv), original SHA-256 `60bf505fec160ce05ba959382adee32ea6e53ce14fe22886db27c58fe1b0d26b`. The sample retains Date, MSFT and GSPC (S&P 500) values from 2015-04-01 through 2016-02-19 inclusive, with renamed fields and symbol columns. The file does not establish a common dividend-adjustment basis. Use this slice to verify the calculation and obtain documented, comparable series for substantive research.

[scores.json](samples/scores.json) contains actual CPU inference on those excerpts with Transformers 4.57.6 and PyTorch 2.15.0+cpu. The model revision is pinned in code. Small floating-point differences can occur across environments. To regenerate from the CSV and run the offline suite from the repository root, use

```bash
python -m earnings.sample  # downloads weights if uncached and rewrites scores.json
python -m pytest -q earnings/tests
```

## Module map

| File | Responsibility |
| --- | --- |
| ingestion.py | CSV parsing, symbol, date, duplicate and price checks |
| nlp.py | Segmentation, FinBERT, sentence scoring and keyword rules |
| storage.py | Batch processing, SQLite transaction and reload |
| analytics.py | Quarterly metrics, exchange calendar and abnormal returns |
| backtest.py | Event alignment, exclusions, CAR paths and correlation |
| sample.py | Example generation and offline loading |
| ../earnings_app.py | Streamlit controls, Plotly figures and downloads |

Tests use the bundled observations and controlled classifier outputs for arithmetic checks. They include a Streamlit smoke test and SQLite rollback checks. To run both projects' tests, install both requirements files first and run `python -m pytest -q`.
