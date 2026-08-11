"""Model construction, data validation, persistence, and inference helpers."""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .features import EmailSignalExtractor

LABEL_MAP = {"phishing": 1, "safe": 0, "1": 1, "0": 0, "true": 1, "false": 0}


def clean_training_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate the public CSV schema and return de-duplicated features/labels."""
    required = {"email_text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required column(s): {', '.join(sorted(missing))}")
    data = frame.loc[:, ["email_text", "label"]].dropna().copy()
    data["email_text"] = data["email_text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["email_text"].str.len() > 0].drop_duplicates(subset=["email_text"])
    labels = data["label"].map(LABEL_MAP)
    if labels.isna().any():
        bad = sorted(data.loc[labels.isna(), "label"].unique())
        raise ValueError(f"Unsupported label(s): {bad}. Use phishing/safe or 1/0.")
    if labels.nunique() != 2:
        raise ValueError("Training data must contain both phishing and safe examples.")
    return data[["email_text"]], labels.astype(int)


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Build a sparse feature union and regularised linear classifier."""
    features = ColumnTransformer(
        transformers=[
            ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, max_df=0.995, sublinear_tf=True), "email_text"),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=100_000, sublinear_tf=True), "email_text"),
            ("signals", EmailSignalExtractor(), "email_text"),
        ],
        sparse_threshold=0.2,
    )
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(C=2.0, max_iter=2_000, class_weight="balanced", random_state=random_state, solver="liblinear")),
    ])


def predict_records(model: Pipeline, messages: Iterable[str], threshold: float = 0.5) -> list[dict[str, object]]:
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    inputs = pd.DataFrame({"email_text": list(messages)})
    probabilities = model.predict_proba(inputs)[:, 1]
    return [
        {"label": "Phishing" if probability >= threshold else "Safe", "phishing_probability": round(float(probability), 6), "threshold": threshold}
        for probability in probabilities
    ]


def save_artifact(model: Pipeline, path: str | Path, threshold: float, metadata: dict[str, object]) -> None:
    """Write the trained artifact atomically to avoid corrupt half-written models."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "threshold": threshold,
        "metadata": {**metadata, "created_at_utc": datetime.now(UTC).isoformat(), "artifact_format": 1},
    }
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        joblib.dump(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def load_artifact(path: str | Path) -> dict[str, object]:
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "model" not in payload or "threshold" not in payload:
        raise ValueError("This file is not a supported phishing detector artifact.")
    return payload
