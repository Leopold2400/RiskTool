"""Transactional, local storage of calls and their sentence evidence."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from .nlp import REVISION, Scorer, analyze


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS calls(
        ticker TEXT, quarter TEXT, event_date TEXT, transcript TEXT,
        source TEXT, revision TEXT, sentences TEXT,
        PRIMARY KEY (ticker,quarter), UNIQUE(ticker,event_date))""")
    return con


def process(calls: pd.DataFrame, scorer: Scorer) -> pd.DataFrame:
    result = calls.copy()
    result["revision"] = REVISION
    result["sentences"] = [
        analyze(text, scorer).to_dict("records") for text in calls.transcript
    ]
    return result


def save(path: Path, results: pd.DataFrame) -> None:
    with closing(_connect(path)) as con, con:
        con.executemany(
            """INSERT INTO calls VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(ticker,quarter) DO UPDATE SET
          event_date=excluded.event_date, transcript=excluded.transcript,
          source=excluded.source, revision=excluded.revision, sentences=excluded.sentences""",
            [
                (
                    r.ticker,
                    r.quarter,
                    r.event_date.date().isoformat(),
                    r.transcript,
                    r.source,
                    r.revision,
                    json.dumps(r.sentences, allow_nan=False),
                )
                for r in results.itertuples()
            ],
        )


def load(path: Path) -> pd.DataFrame:
    with closing(_connect(path)) as con:
        df = pd.read_sql_query(
            "SELECT * FROM calls ORDER BY ticker,quarter",
            con,
            parse_dates=["event_date"],
        )
    df["sentences"] = df.sentences.map(json.loads)
    return df
