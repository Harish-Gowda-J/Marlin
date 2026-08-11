# Phishing Email Detection Model

A URL-aware Scikit-learn classifier for classifying email content as **Phishing** or **Safe**. It combines word and character TF-IDF features with deterministic signals extracted from links and message structure. The result is a portable `joblib` artifact with a command-line training and prediction interface.

## Features

- Word and character n-grams to detect phishing language, obfuscation, and misspellings.
- URL and email-structure signals: URL counts, IP-hosted links, punycode, URL shorteners, suspicious TLDs, forms, HTML, urgency wording, and credential/payment keywords.
- Stratified evaluation with accuracy, precision, recall, F1 score, ROC-AUC, and a labelled confusion matrix.
- Threshold-based classification; tune the threshold towards high phishing recall when false negatives are expensive.
- Input validation, atomic model writes, fixed random seed, and persisted model metadata for repeatable deployment.

## Quick start

```powershell
pip install -r requirements.txt

python -m src.train --data data/sample_emails.csv --model artifacts/phishing_detector.joblib --metrics artifacts/metrics.json
python -m src.predict --model artifacts/phishing_detector.joblib --text "Your Microsoft account will be deleted. Verify at http://198.51.100.42/login"
```

Train on a CSV with these columns:

```csv
email_text,label
"Full subject and body text",phishing
"Full subject and body text",safe
```

Accepted labels are `phishing`/`safe` (case-insensitive), plus `1`/`0` and `true`/`false`. Use a representative, deduplicated data set from your own email environment before deployment. The bundled data only verifies the pipeline; it is not suitable for a real deployment.

## Commands

```powershell
# 20% held-out test split, default threshold 0.50
python -m src.train --data path\emails.csv --model artifacts\detector.joblib

# Emphasize recall by lowering the phishing decision threshold
python -m src.train --data path\emails.csv --threshold 0.35 --model artifacts\detector.joblib

# Classify literal text or a file
python -m src.predict --model artifacts\detector.joblib --text "..."
python -m src.predict --model artifacts\detector.joblib --file path\message.txt
```

The prediction command emits JSON such as:

```json
{"label": "Phishing", "phishing_probability": 0.97, "threshold": 0.5}
```

## Production notes

Use time-based splits (not random splits) for a final validation set, keep sender/domain reputation and attachment-analysis services separate from this text model, monitor precision/recall per mailbox population, and retrain from reviewed outcomes. Do not automatically delete mail based solely on this classifier: quarantine and analyst review are safer for high-risk predictions.

## Test

```powershell
pytest -q
```

## Prerequisites

- Python 3.11 or higher is required.
