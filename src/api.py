"""FastAPI service for defensive phishing URL classification."""

from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import FEATURE_NAMES, extract_url_features, heuristic_phishing_score
from src.train import train_and_evaluate

MODEL_PATH = Path("artifacts/url_model.joblib")

app = FastAPI(title="Phishing URL Classifier", version="1.0.0")


class UrlRequest(BaseModel):
    url: str = Field(..., min_length=4, description="URL to inspect")


def _load_model():
    if not MODEL_PATH.exists():
        train_and_evaluate(artifacts_dir=MODEL_PATH.parent)
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict_url(payload: UrlRequest) -> dict:
    try:
        feats = extract_url_features(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = _load_model()
    row = pd.DataFrame([feats])[FEATURE_NAMES]
    prob = float(model.predict_proba(row)[0, 1])
    verdict = "phishing" if prob >= 0.5 else "benign"
    return {
        "url": payload.url,
        "verdict": verdict,
        "phishing_probability": round(prob, 4),
        "heuristic_baseline_score": heuristic_phishing_score(payload.url),
        "features": feats,
    }
