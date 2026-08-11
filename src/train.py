"""Train and evaluate the phishing-email detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from .model import build_pipeline, clean_training_data, save_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a URL-aware phishing email classifier.")
    parser.add_argument("--data", required=True, help="CSV containing email_text and label columns")
    parser.add_argument("--model", default="artifacts/phishing_detector.joblib", help="Output model artifact path")
    parser.add_argument("--metrics", default="artifacts/metrics.json", help="Output evaluation JSON path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out evaluation fraction (default: 0.2)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability at or above which to label Phishing")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be strictly between 0 and 1")
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be strictly between 0 and 1")
    X, y = clean_training_data(pd.read_csv(args.data))
    if min(y.value_counts()) < 2:
        raise ValueError("Each class needs at least two examples for a stratified train/test split.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, stratify=y, random_state=args.random_state)
    model = build_pipeline(args.random_state)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= args.threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="binary", zero_division=0)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 6),
        "precision_phishing": round(float(precision), 6),
        "recall_phishing": round(float(recall), 6),
        "f1_phishing": round(float(f1), 6),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
        "threshold": args.threshold,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "confusion_matrix": {"labels": ["Safe", "Phishing"], "values": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()},
        "classification_report": classification_report(y_test, predictions, target_names=["Safe", "Phishing"], output_dict=True, zero_division=0),
    }
    metrics_path = Path(args.metrics)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_artifact(model, args.model, args.threshold, {"training_rows": len(X), "metrics": metrics})
    print(json.dumps({key: metrics[key] for key in ("accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "roc_auc", "confusion_matrix")}, indent=2))
    print(f"Saved model: {args.model}")
    print(f"Saved metrics: {args.metrics}")


if __name__ == "__main__":
    main()
