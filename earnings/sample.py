"""Reproduce the bundled offline example from the pinned model."""

import json
from pathlib import Path

import pandas as pd

from .ingestion import calls
from .nlp import REVISION, FinBERT
from .storage import process

SAMPLES = Path(__file__).parent / "samples"


def generate(model_path: str | None = None) -> None:
    data = process(calls(SAMPLES / "calls.csv"), FinBERT(model_path))
    (SAMPLES / "scores.json").write_text(
        data.to_json(
            orient="records",
            date_format="iso",
            indent=2,
            double_precision=15,
            force_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def example() -> pd.DataFrame:
    df = pd.DataFrame(json.loads((SAMPLES / "scores.json").read_text(encoding="utf-8")))
    df["event_date"] = pd.to_datetime(df.event_date)
    if not df.revision.eq(REVISION).all():
        raise ValueError("Rebuild sample scores with python -m earnings.sample.")
    return df


if __name__ == "__main__":
    generate()
