import pandas as pd

from src.features import EmailSignalExtractor
from src.model import build_pipeline, clean_training_data, predict_records


def test_url_signals_detect_common_phishing_indicators():
    features = EmailSignalExtractor().fit_transform([
        "URGENT verify at http://198.51.100.4/login and https://xn--paypa-9ta.example/now"
    ]).toarray()[0]
    names = list(EmailSignalExtractor.feature_names)
    assert features[names.index("url_count")] == 2
    assert features[names.index("ip_url_count")] == 1
    assert features[names.index("punycode_url_count")] == 1
    assert features[names.index("urgency_terms")] >= 1


def test_pipeline_predicts_both_label_shapes():
    frame = pd.DataFrame({
        "email_text": [
            "Team lunch at noon in the conference room",
            "Quarterly planning meeting moved to Friday",
            "Verify password now at http://198.51.100.5/login",
            "URGENT account suspended visit https://reset.top/auth",
        ],
        "label": ["safe", "safe", "phishing", "phishing"],
    })
    X, y = clean_training_data(frame)
    model = build_pipeline().fit(X, y)
    results = predict_records(model, ["Your password expires today, verify at http://198.51.100.4/auth"])
    assert results[0]["label"] in {"Phishing", "Safe"}
    assert 0 <= results[0]["phishing_probability"] <= 1
