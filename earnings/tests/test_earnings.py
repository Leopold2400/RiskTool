"""Offline regression tests. No network or weight downloads."""

import sqlite3
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pysbd")
pytest.importorskip("exchange_calendars")

from earnings import ingestion, storage
from earnings.analytics import abnormal_returns, quarterly
from earnings.backtest import event_study
from earnings.nlp import analyze, topics
from earnings.sample import SAMPLES, example


class Stub:
    """Controlled classifier output for testing arithmetic only."""

    def predict(self, sentences: list[str]) -> np.ndarray:
        assert len(sentences) == 2
        return np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]])


def test_sentence_probabilities() -> None:
    output = analyze("One. Two?", Stub())
    assert output.label.tolist() == ["positive", "negative"]
    assert output.score.mean() == pytest.approx(0.2)
    assert topics("No default or liquidity concerns.") == [
        "Liquidity",
        "Credit & leverage",
    ]
    assert topics("A marginal effect.") == []


def test_import_and_real_scores() -> None:
    raw = ingestion.calls(SAMPLES / "calls.csv")
    scored = example()
    assert raw.transcript.tolist() == scored.transcript.tolist()
    for row in scored.itertuples():
        assert " ".join(s["sentence"] for s in row.sentences) == row.transcript
        for s in row.sentences:
            assert s["score"] == pytest.approx(s["positive"] - s["negative"], abs=1e-7)
            assert s["positive"] + s["negative"] + s["neutral"] == pytest.approx(1.0)


@pytest.mark.parametrize("bad", ["", "2015Q5", "Q3"])
def test_invalid_quarter(bad: str) -> None:
    data = (SAMPLES / "calls.csv").read_bytes().replace(b"2015Q3", bad.encode())
    with pytest.raises(ValueError):
        ingestion.calls(BytesIO(data))


def test_duplicate_call() -> None:
    lines = (SAMPLES / "calls.csv").read_bytes().splitlines()
    with pytest.raises(ValueError, match="Duplicate"):
        ingestion.calls(BytesIO(b"\n".join(lines + [lines[1]])))


@pytest.mark.parametrize("bad", ["0", "-1", "inf", "NaN", ""])
def test_invalid_price(bad: str) -> None:
    data = (SAMPLES / "prices.csv").read_bytes().replace(b"39.638339", bad.encode())
    with pytest.raises(ValueError):
        ingestion.prices(BytesIO(data))


def test_store_atomic(tmp_path: Path) -> None:
    db = tmp_path / "calls.sqlite3"
    batch = storage.process(ingestion.calls(SAMPLES / "calls.csv"), Stub())
    storage.save(db, batch)
    storage.save(db, batch)
    assert len(storage.load(db)) == 4
    batch.loc[0, "source"] = "replacement"
    batch.loc[1, "event_date"] = batch.loc[2, "event_date"]
    with pytest.raises(sqlite3.IntegrityError):
        storage.save(db, batch)
    assert storage.load(db).source.iat[0] != "replacement"


def test_quarter_gaps() -> None:
    q = quarterly(example().drop(index=1))
    assert q.change.isna().tolist() == [True, True, False]
    assert q.change.iat[-1] == pytest.approx(q.score.iat[-1] - q.score.iat[-2])


def test_sessions_and_car() -> None:
    prices = ingestion.prices(SAMPLES / "prices.csv")
    study = event_study(quarterly(example()), prices)
    first = study.daily.iloc[:3]
    assert first.date.dt.day.tolist() == [23, 24, 27]
    expected = 46.598409 / 42.188742 - 2117.689941 / 2112.929932
    assert first.ar.iat[1] == pytest.approx(expected)
    assert study.events.car.iat[0] == pytest.approx(first.ar.sum())
    assert study.correlation == pytest.approx(
        np.corrcoef(study.events.score, study.events.car)[0, 1]
    )


def test_missing_session() -> None:
    prices = ingestion.prices(SAMPLES / "prices.csv")
    with pytest.raises(ValueError, match="XNYS"):
        abnormal_returns(prices.drop(prices.index[3]))


def test_exclusions_and_correlation_guards() -> None:
    prices = ingestion.prices(SAMPLES / "prices.csv")
    history = quarterly(example())
    assert event_study(history.assign(score=0), prices).correlation is None
    limited = event_study(history, prices.loc["2015-04-23":"2015-10-23"])
    assert set(limited.excluded) == {"2015Q3", "2016Q1", "2016Q2"}
    assert limited.correlation is None
    with pytest.raises(ValueError, match="ticker"):
        event_study(history.assign(ticker="GSPC"), prices)


def test_dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[2] / "earnings_app.py"), default_timeout=20
    ).run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    app.radio[0].set_value("My calls").run()
    assert not app.exception
    storage.save(tmp_path / "earnings.sqlite3", example())
    app.run()
    assert not app.exception and len(app.metric) == 4


def test_duplicate_price_date() -> None:
    data = (SAMPLES / "prices.csv").read_bytes()
    with pytest.raises(ValueError, match="Duplicate price"):
        ingestion.prices(BytesIO(data + data.splitlines()[1]))


def test_event_day_only() -> None:
    prices = ingestion.prices(SAMPLES / "prices.csv")
    study = event_study(quarterly(example()), prices, 0, 0)
    assert study.daily.session.tolist() == [0] * 4
    np.testing.assert_allclose(study.daily.ar, study.events.car)
