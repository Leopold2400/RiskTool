"""Run from the repository root with python -m streamlit run earnings_app.py."""

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from earnings import ingestion, storage
from earnings.analytics import quarterly
from earnings.backtest import event_study
from earnings.nlp import FinBERT
from earnings.sample import SAMPLES, example

DB = Path("earnings.sqlite3")
TEAL = "#008779"
CORAL = "#D45A42"


@st.cache_resource
def classifier() -> FinBERT:
    return FinBERT()


def library() -> pd.DataFrame:
    st.sidebar.caption("English transcripts • local SQLite")
    upload = st.sidebar.file_uploader("Calls CSV", type="csv")
    if upload and st.sidebar.button("Analyze & save", type="primary"):
        try:
            upload.seek(0)
            batch = ingestion.calls(upload)
            with st.spinner("Running FinBERT locally…"):
                storage.save(DB, storage.process(batch, classifier()))
            st.sidebar.success(f"Saved {len(batch)} calls.")
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as err:
            st.sidebar.error(str(err))
    st.sidebar.caption(
        "Saving replaces matching ticker / fiscal quarter pairs. The first run downloads FinBERT."
    )
    return storage.load(DB)


def overview(history: pd.DataFrame) -> None:
    latest = history.iloc[-1]
    a, b, c, d = st.columns(4)
    a.metric(f"{latest.quarter} sentiment", f"{latest.score:+.3f}")
    b.metric(
        "Quarterly change", "—" if pd.isna(latest.change) else f"{latest.change:+.3f}"
    )
    c.metric("Negative sentences", f"{latest.negative_share:.0%}")
    d.metric("Tagged sentences", f"{latest.tagged} / {latest['count']}")
    st.subheader("Sentiment by fiscal quarter")
    fig = px.bar(
        history,
        x="quarter",
        y="score",
        text_auto=".3f",
        hover_data=["event_date", "count", "tagged"],
    )
    fig.update_traces(
        marker_color=[TEAL if s >= 0 else CORAL for s in history.score], width=0.55
    )
    fig.update_yaxes(range=[-1.08, 1.08], zeroline=True, title="Mean sentiment")
    fig.update_xaxes(title=None, type="category")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Mean P(positive) − P(negative) across sentences. All four metrics refer to the latest available quarter."
    )
    st.download_button(
        "Download quarterly metrics",
        history.to_csv(index=False),
        "quarters.csv",
        "text/csv",
    )


def evidence(data: pd.DataFrame) -> None:
    quarter = st.selectbox("Fiscal quarter", data.quarter.tolist()[::-1])
    row = data.loc[data.quarter == quarter].iloc[0]
    df = pd.DataFrame(row.sentences)
    topics = df.topics.explode().value_counts()
    st.caption(
        "Keywords flag potential risk topics. Positive statements can also match."
    )
    if not topics.empty:
        st.write(" · ".join(f"{topic} ({count})" for topic, count in topics.items()))
    choice = st.selectbox("Risk topic", ["All sentences", *topics.index])
    if choice != "All sentences":
        df = df[df.topics.map(lambda items: choice in items)]
    st.dataframe(
        df[["sentence", "topics", "label", "score", "positive", "neutral", "negative"]],
        hide_index=True,
        use_container_width=True,
        column_config={"sentence": st.column_config.TextColumn(width="large")},
    )
    with st.expander("Transcript and source"):
        st.text(row.transcript)
        st.text(row.source or "Source unspecified")
        st.text(f"ProsusAI/finbert @ {row.revision}")


def study_panel(history: pd.DataFrame, sample: bool) -> None:
    if sample:
        prices = ingestion.prices(SAMPLES / "prices.csv")
    else:
        upload = st.file_uploader("Daily closes CSV", type="csv")
        if not upload:
            st.info(
                "Upload stock and benchmark closes for the selected ticker. Include the close before the earliest window."
            )
            return
        upload.seek(0)
        prices = ingestion.prices(upload)
    left, right = st.slider("Trading sessions relative to the event", -10, 10, (-1, 1))
    if left > 0 or right < 0:
        st.warning("Include session zero.")
        return
    study = event_study(history, prices, -left, right)
    st.caption(
        f"Benchmark • {prices.benchmark.iat[0]}  |  Daily AR = stock return − benchmark return. CAR sums AR over the inclusive window."
    )
    for quarter, reason in study.excluded.items():
        st.warning(f"{quarter} excluded. {reason}")
    if study.events.empty:
        return
    if study.daily.date.duplicated().any():
        st.warning("Overlapping windows share returns.")
    corr = study.correlation
    st.subheader("Sentiment and cumulative abnormal return")
    st.caption(
        f"{len(study.events)} complete events  ·  Pearson r = {corr:.3f}"
        if corr is not None
        else "Pearson r requires ≥3 complete events and variation in both series."
    )
    fig = px.scatter(
        study.events,
        x="score",
        y="car",
        text="quarter",
        hover_data=["event_date"],
        labels={"score": "Quarterly sentiment", "car": "CAR"},
        color_discrete_sequence=[TEAL],
    )
    fig.update_traces(marker_size=12, textposition="top center")
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Descriptive only. Prices can reflect earnings news before the transcript is available. Small samples and concurrent news limit interpretation."
    )
    st.subheader("CAR by trading session")
    paths = px.line(
        study.daily,
        x="session",
        y="car",
        color="quarter",
        markers=True,
        hover_data=["date", "ar"],
        labels={
            "session": "Session relative to event",
            "car": "CAR",
            "quarter": "Fiscal quarter",
        },
    )
    paths.update_yaxes(tickformat=".1%")
    paths.update_xaxes(dtick=1)
    st.plotly_chart(paths, use_container_width=True)
    st.dataframe(
        study.events[["quarter", "event_date", "score", "car"]], hide_index=True
    )
    st.download_button(
        "Download daily returns",
        study.daily.to_csv(index=False),
        "windows.csv",
        "text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="Earnings Intelligence", layout="wide")
    st.sidebar.header("Research library")
    sample = (
        st.sidebar.radio("Dataset", ["Microsoft excerpts", "My calls"])
        == "Microsoft excerpts"
    )
    for filename in ["calls.csv", "prices.csv"]:
        st.sidebar.download_button(
            f"Example {filename}",
            (SAMPLES / filename).read_bytes(),
            filename,
            "text/csv",
        )
    st.title("Earnings Intelligence")
    if sample:
        st.info(
            "Historical example • Two selected sentences per Microsoft call, scored with FinBERT. These scores describe excerpts only."
        )
        data = example()
    else:
        data = library()
    if data.empty:
        st.info(
            "Import a calls CSV in the sidebar. Use the example files as templates."
        )
        return
    ticker = st.sidebar.selectbox("Ticker", sorted(data.ticker.unique()))
    data = data[data.ticker == ticker].sort_values("quarter")
    history = quarterly(data)
    st.caption(f"{ticker}   /   {len(history)} fiscal quarters   /   ProsusAI FinBERT")
    trend, detail, study = st.tabs(
        ["Quarterly view", "Sentence evidence", "Event study"]
    )
    with trend:
        overview(history)
    with detail:
        evidence(data)
    with study:
        try:
            study_panel(history, sample)
        except (ValueError, OverflowError) as err:
            st.error(str(err))


if __name__ == "__main__":
    main()
