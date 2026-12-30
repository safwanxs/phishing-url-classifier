# Phishing URL Classifier

A **defensive** machine learning service and FastAPI endpoint that classifies URLs as `benign` or `phishing` using lexical and structural URL features, compared against a rule-based heuristic baseline.

## Problem

Phishing links frequently mimic trusted brands using long subdomains, hyphens, IP hosts, `@` symbols, or high-entropy query strings. Automated lexical screening helps flag suspicious URLs before users click them.

## Project Structure

```text
phishing-url-classifier/
├── src/
│   ├── __init__.py
│   ├── features.py    # Lexical feature extractor & rule-based heuristic baseline
│   ├── train.py       # Synthetic URL generator, training & evaluation
│   └── api.py         # FastAPI inference service (/health, /predict)
├── tests/
│   └── test_url_classifier.py
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. **Train and evaluate models:**
   ```bash
   python -m src.train
   ```

2. **Run tests:**
   ```bash
   python -m pytest -v
   ```

3. **Start the FastAPI server:**
   ```bash
   uvicorn src.api:app --reload
   ```
   Example request:
   ```bash
   curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"url\": \"https://github.com/safwanxs\"}"
   ```

## Real Results

Evaluated on an 80/20 split of 1,600 synthetic benign and phishing-style URLs (`1,280` train / `320` test):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Heuristic Baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Tests: `4 passed in 9.10s` via `python -m pytest -v`.

## Limitations

- Trained on synthetically generated URLs with clean separation between benign and phishing patterns, which explains the `1.0000` test metrics; real-world phishing URLs (e.g. compromised legitimate domains or URL shorteners) are much harder.
- Inspects only lexical URL strings — does not fetch page HTML, WHOIS age, or DNS records.
