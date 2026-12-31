# Customer Churn Prediction API

Containerized **FastAPI** service that predicts customer churn probability and risk tier (`low` / `medium` / `high`), packaged with **Docker** and tested via **pytest** + **GitHub Actions CI**.

## Architecture

```text
Client / curl -> HTTP JSON (Pydantic CustomerFeatures)
              -> Uvicorn / FastAPI (src.api:app, port 8000)
                 - GET  /health   -> artifact status check
                 - POST /predict  -> probability, prediction, risk tier
              -> models/churn_model.joblib (trained via src/train.py at Docker build)
```

## Project Structure

```text
docker-fastapi-churn-predictor/
├── .github/workflows/ci.yml      # CI: install deps, train, run pytest (Python 3.11)
├── Dockerfile                    # python:3.11-slim image, builds & trains model
├── models/                       # Serialized churn_model.joblib artifact
├── reports/
│   ├── metrics.json              # Verified evaluation metrics
│   └── figures/evaluation.png    # ROC, PR, and feature importance plots
├── requirements.txt              # Runtime and test dependencies
├── src/
│   ├── api.py                    # FastAPI app, Pydantic schemas, endpoints
│   └── train.py                  # Training and artifact export
└── tests/
    └── test_api.py               # pytest endpoint and validation tests
```

## Metrics

From `reports/metrics.json` (2,500 rows · 2,000 train / 500 test · 0.516 churn rate):

| Accuracy | F1 | ROC-AUC |
| :--- | :--- | :--- |
| `0.734` | `0.7377` | `0.8041` |

![Evaluation Plots](reports/figures/evaluation.png)

## Endpoints

Interactive Swagger UI is available at `http://localhost:8000/docs` when running.

- `GET /health` — returns `{"status": "ok", "model_loaded": true}`
- `POST /predict` — returns `churn_probability` (rounded to 4 decimals), `churn_prediction` (`>= 0.5`), and `risk_tier` (`high >= 0.7`, `medium >= 0.4`, `low < 0.4`). Returns `422` for invalid inputs and `503` if the model artifact is missing.

### Input Constraints (`CustomerFeatures`)

- `tenure_months` (`int`): `0`–`120`
- `monthly_charges` (`float`): `0.0`–`500.0`
- `support_tickets` (`int`): `0`–`50`
- `contract_type`: `"Month-to-Month"` | `"One-Year"` | `"Two-Year"`
- `payment_method`: `"Electronic Check"` | `"Credit Card"` | `"Bank Transfer"`

### Example Request & Response Format

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 2,
    "monthly_charges": 105.0,
    "support_tickets": 5,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check"
  }'
```

```json
{
  "churn_probability": 0.0,
  "churn_prediction": 0,
  "risk_tier": "low"
}
```
*(Illustrative schema; actual values depend on the trained model.)*

## Run

**Docker** (trains `models/churn_model.joblib` during build):
```bash
docker build -t churn-predictor-api .
docker run --rm -p 8000:8000 churn-predictor-api
```

**Local**
```bash
pip install -r requirements.txt
python src/train.py
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Test

```bash
python -m pytest -v
```

CI (`.github/workflows/ci.yml`) runs dependency install, training, and `pytest` on pushes and PRs to `main`.
