# Fraud Detection System — Deployment Guide

## Quick Start (Local)

```bash
# 1. Clone / extract the project
cd fraud-detection-system

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run full training pipeline (approx 5–15 min on full dataset)
python main.py

# Quick smoke-test (2–3 min)
python main.py --quick

# 5. Start API server
uvicorn api.app:app --reload --port 8000

# 6. Start dashboard (separate terminal)
streamlit run dashboard/streamlit_app.py

# 7. Run tests
pytest tests/ -v
```

Open:
- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- Default login: `admin` / `admin123`

---

## Docker Deployment

```bash
# Build image
docker build -t fraud-detection .

# Train pipeline first (creates models/saved/)
docker run --rm \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  fraud-detection pipeline --quick

# Run API
docker run -d -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  --name fraud-api \
  fraud-detection api

# Run Dashboard
docker run -d -p 8501:8501 \
  -v $(pwd)/models:/app/models \
  --name fraud-dashboard \
  fraud-detection dashboard

# Using Docker Compose (full stack)
docker compose up -d
```

---

## Cloud Deployment

### AWS ECS / Fargate

```bash
# Build and push to ECR
aws ecr create-repository --repository-name fraud-detection
docker tag fraud-detection:latest <account>.dkr.ecr.<region>.amazonaws.com/fraud-detection
docker push <account>.dkr.ecr.<region>.amazonaws.com/fraud-detection

# Deploy task definition + service via AWS console or terraform
```

### Google Cloud Run

```bash
gcloud builds submit --tag gcr.io/$PROJECT_ID/fraud-detection
gcloud run deploy fraud-api \
  --image gcr.io/$PROJECT_ID/fraud-detection \
  --platform managed \
  --port 8000 \
  --set-env-vars SECRET_KEY=$SECRET_KEY
```

### Heroku

```bash
heroku create fraud-detection-api
heroku container:push web
heroku container:release web
heroku open
```

---

## Environment Variables

| Variable           | Default                        | Description               |
|--------------------|--------------------------------|---------------------------|
| `SECRET_KEY`       | `fraud-detect-secret-2025`     | JWT signing key           |
| `DB_HOST`          | `localhost`                    | MySQL host (if using MySQL)|
| `DB_PORT`          | `3306`                         | MySQL port                |
| `DB_USER`          | `root`                         | MySQL user                |
| `DB_PASS`          | `` (empty)                     | MySQL password            |
| `SMTP_HOST`        | `smtp.gmail.com`               | Email alert SMTP host     |
| `ALERT_EMAIL`      | `alerts@frauddetect.com`       | Sender email              |
| `ALERT_EMAIL_PASS` | `` (empty)                     | Sender email password     |
| `ALERT_RECIPIENTS` | `admin@company.com`            | Comma-separated recipients|

Create a `.env` file in the project root:

```env
SECRET_KEY=your-super-secret-key-here
ALERT_EMAIL=your-email@gmail.com
ALERT_EMAIL_PASS=your-app-password
ALERT_RECIPIENTS=admin@yourcompany.com
```

---

## API Reference

### Authentication

```bash
# Login
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"admin","password":"admin123"}'

# Response: {"access_token": "eyJ...", "token_type": "bearer"}
```

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_amount": 4500.0,
    "transaction_hour": 2,
    "transaction_day": 6,
    "merchant_category": 1,
    "num_transactions_1h": 9,
    "distance_from_home": 450.0,
    "card_present": 0,
    "foreign_transaction": 1,
    "chip_used": 0,
    "online_order": 1,
    "customer_age": 28,
    "account_age_days": 15,
    "avg_transaction_amount": 85.0,
    "num_declined_last_24h": 4
  }'
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"transactions": [{...}, {...}]}'
```

---

## Project Structure

```
fraud-detection-system/
├── config.py                    # Central configuration
├── main.py                      # Pipeline orchestrator
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── data/
│   ├── data_pipeline.py         # Stage 1: Data ingestion & splitting
│   ├── eda.py                   # Stage 2: Exploratory data analysis
│   └── feature_engineering.py  # Stage 3: Feature creation & scaling
│
├── models/
│   ├── ml_models.py             # Stage 4: IF, RF, LR, XGB
│   ├── deep_learning.py         # Stage 5: Autoencoder
│   ├── explainability.py        # Stage 6: SHAP, LIME, reasons
│   └── saved/                   # Persisted model artefacts
│
├── api/
│   └── app.py                   # FastAPI REST backend
│
├── dashboard/
│   └── streamlit_app.py         # Interactive Streamlit UI
│
├── database/
│   └── db_manager.py            # SQLite / MySQL manager
│
├── auth/
│   └── auth_manager.py          # JWT + RBAC
│
├── alerts/
│   └── alert_system.py          # Email / webhook alerts
│
├── utils/
│   └── logger.py                # Rotating log setup
│
├── tests/
│   └── test_pipeline.py         # pytest suite
│
├── outputs/                     # Generated plots & reports
│   ├── eda/
│   └── models/
│
└── logs/
    └── fraud_system.log
```

---

## Model Performance (Typical on Full Dataset)

| Model               | Precision | Recall | F1    | ROC-AUC |
|---------------------|-----------|--------|-------|---------|
| XGBoost             | 0.94      | 0.91   | 0.92  | 0.98    |
| Random Forest       | 0.93      | 0.89   | 0.91  | 0.97    |
| Logistic Regression | 0.87      | 0.82   | 0.84  | 0.93    |
| Isolation Forest    | 0.71      | 0.74   | 0.72  | 0.85    |

*Results vary with dataset and random seed.*
