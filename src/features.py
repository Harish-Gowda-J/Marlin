"""Sparse, explainable feature extraction for email text."""

from __future__ import annotations

import html
import re
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
IP_HOST_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
SUSPICIOUS_TLDS = {"zip", "mov", "top", "xyz", "click", "gq", "country", "stream", "download", "work"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "ow.ly", "buff.ly", "rebrand.ly"}

KEYWORD_GROUPS = {
    "credential_terms": ("password", "login", "sign in", "verify your account", "credential", "webmail"),
    "urgency_terms": ("urgent", "immediately", "action required", "suspended", "expire", "final notice", "within 24"),
    "payment_terms": ("invoice", "payment", "wire transfer", "gift card", "bank account", "refund"),
    "impersonation_terms": ("microsoft", "paypal", "docusign", "office 365", "google", "amazon"),
}


def _normalise_text(value: object) -> str:
    """Safely convert message input to visible, decoded text."""
    return html.unescape(str(value or "")).replace("\x00", " ")


def _url_host(url: str) -> str:
    candidate = url if re.match(r"https?://", url, re.IGNORECASE) else f"http://{url}"
    try:
        return (urlparse(candidate).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""

class EmailSignalExtractor(BaseEstimator, TransformerMixin):
    """Turn each email into stable numeric URL, HTML, and keyword signals."""

    feature_names = (
        "url_count",
        "unique_domain_count",
        "ip_url_count",
        "punycode_url_count",
        "shortener_url_count",
        "suspicious_tld_url_count",
        "long_url_count",
        "at_sign_url_count",
        "html_tag_count",
        "form_tag_count",
        "html_entity_count",
        "exclamation_count",
        "uppercase_ratio",
        "text_length_log",
        "credential_terms",
        "urgency_terms",
        "payment_terms",
        "impersonation_terms",
    )

    def fit(self, X: Iterable[object], y: object = None) -> "EmailSignalExtractor":
        return self

    def transform(self, X: Iterable[object]) -> sparse.csr_matrix:
        rows: list[list[float]] = []
        for raw_text in X:
            text = _normalise_text(raw_text)
            lower = text.lower()
            urls = URL_RE.findall(text)
            hosts = [_url_host(url) for url in urls]
            hosts = [host for host in hosts if host]
            suspicious_tlds = sum(host.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS for host in hosts if "." in host)
            shorteners = sum(host in SHORTENERS or any(host.endswith(f".{item}") for item in SHORTENERS) for host in hosts)
            letters = [character for character in text if character.isalpha()]
            uppercase_ratio = sum(character.isupper() for character in letters) / len(letters) if letters else 0.0
            keyword_counts = [sum(lower.count(term) for term in terms) for terms in KEYWORD_GROUPS.values()]
            rows.append([
                len(urls),
                len(set(hosts)),
                sum(bool(IP_HOST_RE.match(host)) for host in hosts),
                sum("xn--" in host for host in hosts),
                shorteners,
                suspicious_tlds,
                sum(len(url) >= 80 for url in urls),
                sum("@" in url for url in urls),
                len(re.findall(r"<[^>]{1,200}>", text)),
                len(re.findall(r"<\s*form\b", text, flags=re.IGNORECASE)),
                text.count("&") + text.count("&#"),
                min(text.count("!"), 25),
                uppercase_ratio,
                np.log1p(len(text)),
                *keyword_counts,
            ])
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)
