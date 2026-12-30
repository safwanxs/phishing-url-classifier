"""Tests for phishing-url-classifier."""

import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.features import extract_url_features, heuristic_phishing_score
from src.train import train_and_evaluate


def test_extract_url_features_and_validation():
    feats = extract_url_features("https://github.com/safwanxs")
    assert feats["is_https"] == 1
    assert feats["has_ip_host"] == 0

    with pytest.raises(ValueError):
        extract_url_features("   ")


def test_heuristic_flags_suspicious_url():
    benign = heuristic_phishing_score("https://docs.python.org/3/")
    suspicious = heuristic_phishing_score("http://192.168.1.10/login/verify/account?token=123")
    assert suspicious > benign


def test_train_beats_or_matches_baseline(tmp_path):
    report = train_and_evaluate(artifacts_dir=tmp_path, seed=42)
    assert report["models"]["random_forest"]["roc_auc"] >= 0.95
    assert report["models"]["random_forest"]["f1"] >= report["models"]["heuristic_baseline"]["f1"]


def test_fastapi_predict_endpoint():
    client = TestClient(app)
    resp = client.post("/predict", json={"url": "https://github.com/safwanxs"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] in {"benign", "phishing"}
    assert 0.0 <= body["phishing_probability"] <= 1.0
