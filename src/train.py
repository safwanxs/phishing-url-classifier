"""Synthetic benign & phishing URL dataset generator and model trainer."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES, extract_url_features, heuristic_phishing_score

BENIGN_DOMAINS = [
    "github.com", "python.org", "wikipedia.org", "docs.microsoft.com", "stackoverflow.com",
    "nytimes.com", "bbc.co.uk", "mit.edu", "kaggle.com", "pypi.org",
]
BENIGN_PATHS = [
    "/docs/getting-started", "/about", "/blog/release-notes", "/search?q=python",
    "/users/profile", "/articles/data-science", "/help/faq", "/projects/overview",
]
PHISH_WORDS = ["login", "verify", "secure", "update", "account", "wallet", "signin", "confirm"]
TLDS = ["com", "net", "xyz", "info", "top", "online"]


def generate_url_dataset(n_samples: int = 1600, seed: int = 42) -> pd.DataFrame:
    """Generate balanced synthetic benign and phishing-style URLs for defensive training."""
    rng = np.random.default_rng(seed)
    rows = []
    half = n_samples // 2

    for _ in range(half):
        dom = rng.choice(BENIGN_DOMAINS)
        path = rng.choice(BENIGN_PATHS)
        scheme = "https" if rng.random() < 0.92 else "http"
        url = f"{scheme}://{dom}{path}"
        if rng.random() < 0.25:
            url += f"?id={rng.integers(10, 999)}"
        rows.append({"url": url, "label": 0})

    for _ in range(n_samples - half):
        w1, w2 = rng.choice(PHISH_WORDS, size=2, replace=False)
        brand = rng.choice(["paypa1", "micros0ft", "amaz0n", "bank-portal", "cloud-auth"])
        tld = rng.choice(TLDS)
        scheme = "http" if rng.random() < 0.65 else "https"
        if rng.random() < 0.25:
            ip = f"{rng.integers(10, 220)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"
            url = f"{scheme}://{ip}/{w1}/{w2}?token={rng.integers(10000, 99999)}"
        else:
            sub = f"{w1}-{brand}-{w2}.{rng.choice(['service', 'portal', 'check'])}.{tld}"
            url = f"{scheme}://{sub}/auth/{w2}/session-{rng.integers(1000, 99999)}"
            if rng.random() < 0.2:
                url = url.replace("/auth/", "@login/")
        rows.append({"url": url, "label": 1})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def train_and_evaluate(artifacts_dir: str | Path = "artifacts", seed: int = 42) -> dict:
    """Train Logistic Regression & Random Forest vs heuristic baseline."""
    df = generate_url_dataset(n_samples=1600, seed=seed)
    feat_df = pd.DataFrame([extract_url_features(u) for u in df["url"]])
    X = feat_df[FEATURE_NAMES]
    y = df["label"].values
    urls = df["url"].values

    X_train, X_test, y_train, y_test, _, urls_test = train_test_split(
        X, y, urls, test_size=0.2, random_state=seed, stratify=y
    )

    heuristic_probs = np.array([heuristic_phishing_score(u) for u in urls_test])

    lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))])
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=seed)

    lr_pipe.fit(X_train, y_train)
    rf_clf.fit(X_train, y_train)

    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    rf_probs = rf_clf.predict_proba(X_test)[:, 1]

    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_clf, out_dir / "url_model.joblib")

    report = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {
            "heuristic_baseline": _eval_metrics(y_test, heuristic_probs),
            "logistic_regression": _eval_metrics(y_test, lr_probs),
            "random_forest": _eval_metrics(y_test, rf_probs),
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train phishing URL classifier.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    args = parser.parse_args()
    print(json.dumps(train_and_evaluate(artifacts_dir=args.artifacts_dir), indent=2))


if __name__ == "__main__":
    main()
