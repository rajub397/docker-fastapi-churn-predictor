# Customer Churn Prediction API

Containerized **FastAPI** service that predicts customer churn probability and risk tier (`low` / `medium` / `high`), packaged with **Docker** and tested via **pytest** + **GitHub Actions CI**.

## Metrics

From `reports/metrics.json` (2,500 rows · 2,000 train / 500 test · 0.516 churn rate):

| Accuracy | F1 | ROC-AUC |
| :--- | :--- | :--- |
| `0.734` | `0.7377` | `0.8041` |

![Evaluation Plots](reports/figures/evaluation.png)

## Endpoints

- `GET /health` — returns `{"status": "ok", "model_loaded": true}`
- `POST /predict` — returns `churn_probability`, `churn_prediction` (`>= 0.5`), and `risk_tier` (`high >= 0.7`, `medium >= 0.4`, `low < 0.4`)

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
