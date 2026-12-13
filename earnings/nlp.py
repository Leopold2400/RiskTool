"""Local English FinBERT inference and independent risk-topic matching."""

import re
from typing import Protocol

import numpy as np
import pandas as pd
import pysbd

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
LABELS = ["positive", "negative", "neutral"]
TOPICS = {
    "Liquidity": r"liquidity|cash flows?|working capital|cash burn",
    "Credit & leverage": r"debts?|leverage|defaults?|refinancing|credit losses?",
    "Profitability": r"margins?|cost pressures?|impairments?|write[- ]downs?",
    "Market & FX": r"interest rates?|currenc(?:y|ies)|fx|inflation|foreign exchange",
    "Operations": r"supply chains?|shortages?|disruptions?|outages?",
    "Demand": r"demand|churn|cancellations?|competition",
    "Legal & regulatory": r"litigation|lawsuits?|regulatory|regulation|fines?",
}


def topics(text: str) -> list[str]:
    return [
        k for k, v in TOPICS.items() if re.search(rf"\b(?:{v})\b", text, re.IGNORECASE)
    ]


class Scorer(Protocol):
    def predict(self, sentences: list[str]) -> np.ndarray:
        """Return probabilities in LABELS order."""


class FinBERT:
    def __init__(self, path: str | None = None) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = path or MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, revision=REVISION, use_safetensors=True
        ).eval()
        mapping = {name.lower(): i for i, name in self.model.config.id2label.items()}
        self.order = [mapping[name] for name in LABELS]

    def predict(self, sentences: list[str]) -> np.ndarray:
        import torch

        batches = []
        with torch.inference_mode():
            for i in range(0, len(sentences), 16):
                tokens = self.tokenizer(
                    sentences[i : i + 16],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                logits = self.model(**tokens).logits[:, self.order]
                batches.append(logits.softmax(dim=1).cpu().numpy())
        return np.vstack(batches)


def analyze(transcript: str, scorer: Scorer) -> pd.DataFrame:
    segmenter = pysbd.Segmenter(language="en", clean=False)
    sentences = [s.strip() for s in segmenter.segment(transcript) if s.strip()]
    if not sentences:
        raise ValueError("No sentences found.")
    p = scorer.predict(sentences)
    if (
        p.shape != (len(sentences), 3)
        or not np.all((p >= 0) & (p <= 1))
        or not np.allclose(p.sum(axis=1), 1)
    ):
        raise ValueError("Invalid classifier probabilities.")
    df = pd.DataFrame(p, columns=LABELS)
    df.insert(0, "sentence", sentences)
    df["label"] = df[LABELS].idxmax(axis=1)
    df["score"] = df.positive - df.negative
    df["topics"] = df.sentence.map(topics)
    return df
