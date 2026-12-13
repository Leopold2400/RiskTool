"""CSV contracts. Each price file describes a single security and index."""

from io import BytesIO
from pathlib import Path

import pandas as pd

Source = Path | BytesIO


def _read(source: Source, columns: list[str]) -> pd.DataFrame:
    df = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if df.empty or not set(columns).issubset(df.columns):
        raise ValueError(f"Expected data with columns {', '.join(columns)}")
    for col in df:
        df[col] = df[col].str.strip()
    if df[columns].eq("").any().any():
        raise ValueError("Required fields cannot be blank.")
    for col in ["ticker", "benchmark"]:
        if col in df:
            df[col] = df[col].str.upper()
            if not df[col].str.fullmatch(r"[A-Z0-9^][A-Z0-9.^=-]{0,24}").all():
                raise ValueError(f"Invalid {col} symbol.")
    return df


def calls(source: Source) -> pd.DataFrame:
    df = _read(source, ["ticker", "quarter", "event_date", "transcript"])
    if not df.quarter.str.fullmatch(r"\d{4}Q[1-4]").all():
        raise ValueError("Use fiscal quarters such as 2016Q1.")
    df["event_date"] = pd.to_datetime(df.event_date, format="%Y-%m-%d")
    if df.event_date.isna().any():
        raise ValueError("Missing event date.")
    for key in ["quarter", "event_date"]:
        if df.duplicated(["ticker", key]).any():
            raise ValueError(f"Duplicate {key} for a ticker.")
    if "source" not in df:
        df["source"] = ""
    return df[["ticker", "quarter", "event_date", "transcript", "source"]].sort_values(
        ["ticker", "quarter"]
    )


def prices(source: Source) -> pd.DataFrame:
    df = _read(
        source, ["ticker", "benchmark", "date", "stock_close", "benchmark_close"]
    )
    if (
        df.ticker.nunique() != 1
        or df.benchmark.nunique() != 1
        or df.ticker.iat[0] == df.benchmark.iat[0]
    ):
        raise ValueError("Supply one stock and one distinct benchmark.")
    df["date"] = pd.to_datetime(df.date, format="%Y-%m-%d")
    if df.date.isna().any():
        raise ValueError("Missing price date.")
    for col in ["stock_close", "benchmark_close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not df[col].between(0, float("inf"), inclusive="neither").all():
            raise ValueError("Closes must be finite and positive.")
    if df.date.duplicated().any():
        raise ValueError("Duplicate price date.")
    return df.set_index("date").sort_index()
