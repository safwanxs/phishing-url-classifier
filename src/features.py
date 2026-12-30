"""Lexical and structural feature extraction for defensive URL classification."""

import math
import re
from urllib.parse import urlparse

SUSPICIOUS_TOKENS = (
    "login", "verify", "update", "secure", "account", "bank", "signin",
    "confirm", "wallet", "auth", "support", "billing", "suspend",
)

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_digits",
    "has_at_symbol",
    "has_ip_host",
    "is_https",
    "suspicious_token_count",
    "url_entropy",
]

_IPV4_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_url_features(url: str) -> dict:
    """Extract numeric lexical features from a URL string."""
    if not url or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    cleaned = url.strip()
    if "://" not in cleaned:
        cleaned = "http://" + cleaned

    parsed = urlparse(cleaned)
    host = parsed.hostname or ""
    path = parsed.path or ""
    lowered = cleaned.lower()

    return {
        "url_length": len(cleaned),
        "host_length": len(host),
        "path_length": len(path),
        "num_dots": cleaned.count("."),
        "num_hyphens": cleaned.count("-"),
        "num_digits": sum(ch.isdigit() for ch in cleaned),
        "has_at_symbol": int("@" in cleaned),
        "has_ip_host": int(bool(_IPV4_RE.match(host))),
        "is_https": int(parsed.scheme.lower() == "https"),
        "suspicious_token_count": sum(tok in lowered for tok in SUSPICIOUS_TOKENS),
        "url_entropy": round(_shannon_entropy(cleaned), 4),
    }


def heuristic_phishing_score(url: str) -> float:
    """Simple rule-based baseline returning a 0..1 risk score."""
    feats = extract_url_features(url)
    score = 0.0
    if feats["url_length"] > 65:
        score += 0.25
    if feats["num_hyphens"] >= 2:
        score += 0.20
    if feats["has_at_symbol"] or feats["has_ip_host"]:
        score += 0.30
    if not feats["is_https"]:
        score += 0.15
    if feats["suspicious_token_count"] >= 2:
        score += 0.30
    elif feats["suspicious_token_count"] == 1:
        score += 0.15
    return round(min(1.0, score), 4)
