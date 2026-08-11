"""Classify email text with a saved detector artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .model import load_artifact, predict_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe.")
    parser.add_argument("--model", required=True, help="Path to the saved joblib artifact")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Email subject/body text")
    source.add_argument("--file", help="UTF-8 text file containing one email")
    parser.add_argument("--threshold", type=float, help="Optional decision threshold override")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = load_artifact(args.model)
    text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8", errors="replace")
    threshold = args.threshold if args.threshold is not None else float(artifact["threshold"])
    print(json.dumps(predict_records(artifact["model"], [text], threshold)[0], indent=2))


if __name__ == "__main__":
    main()
