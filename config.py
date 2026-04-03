"""
config.py — Central configuration for the Fraud Detection System.
All constants, paths, model parameters, and environment settings live here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DATA_DIR      = BASE_DIR / "data"
MODEL_DIR     = BASE_DIR / "models" / "saved"
OUTPUT_DIR    = BASE_DIR / "outputs"
LOG_DIR       = BASE_DIR / "logs"
TEST_DIR      = BASE_DIR / "tests"

for d in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# DATA GENERATION
# ─────────────────────────────────────────────────────────────
DATA_CONFIG = {
    "n_legitimate"  : 97_000,
    "n_fraud"       : 3_000,
    "random_seed"   : 42,
    "test_size"     : 0.20,
    "val_size"      : 0.10,
}

# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
FEATURE_CONFIG = {
    "velocity_window_minutes" : 60,
    "high_velocity_threshold" : 5,
    "high_amount_threshold"   : 500,
    "high_distance_threshold" : 100,
    "night_hours"             : list(range(0, 5)) + list(range(22, 24)),
    "risky_merchants"         : [1, 2, 3, 14, 15],
}

# ─────────────────────────────────────────────────────────────
# MODEL PARAMETERS
# ─────────────────────────────────────────────────────────────
MODEL_CONFIG = {
    "isolation_forest": {
        "n_estimators"  : 200,
        "max_samples"   : "auto",
        "random_state"  : 42,
        "n_jobs"        : -1,
    },
    "random_forest": {
        "n_estimators"  : 300,
        "max_depth"     : 15,
        "min_samples_split": 5,
        "class_weight"  : "balanced",
        "random_state"  : 42,
        "n_jobs"        : -1,
    },
    "logistic_regression": {
        "C"             : 0.1,
        "class_weight"  : "balanced",
        "max_iter"      : 1000,
        "random_state"  : 42,
        "solver"        : "lbfgs",
    },
    "xgboost": {
        "n_estimators"  : 300,
        "max_depth"     : 6,
        "learning_rate" : 0.05,
        "subsample"     : 0.8,
        "scale_pos_weight": 32,
        "use_label_encoder": False,
        "eval_metric"   : "logloss",
        "random_state"  : 42,
        "n_jobs"        : -1,
    },
    "autoencoder": {
        "encoding_dims" : [64, 32, 16, 8],
        "epochs"        : 50,
        "batch_size"    : 256,
        "learning_rate" : 0.001,
        "dropout_rate"  : 0.2,
        "patience"      : 10,
    },
}

# ─────────────────────────────────────────────────────────────
# THRESHOLD OPTIMIZATION
# ─────────────────────────────────────────────────────────────
THRESHOLD_CONFIG = {
    "n_thresholds"  : 500,
    "metric"        : "f1",
    "business_weights": {
        "fn_cost"   : 10,
        "fp_cost"   : 1,
    },
}

# ─────────────────────────────────────────────────────────────
# API
# ─────────────────────────────────────────────────────────────
API_CONFIG = {
    "host"          : "0.0.0.0",
    "port"          : 8000,
    "debug"         : False,
    "secret_key"    : os.getenv("SECRET_KEY", "fraud-detect-secret-2025"),
    "jwt_expiry_hours": 24,
    "rate_limit"    : "100/minute",
}

# ─────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────
DB_CONFIG = {
    "type"          : "sqlite",
    "sqlite_path"   : str(BASE_DIR / "fraud_system.db"),
    "mysql": {
        "host"      : os.getenv("DB_HOST", "localhost"),
        "port"      : int(os.getenv("DB_PORT", 3306)),
        "user"      : os.getenv("DB_USER", "root"),
        "password"  : os.getenv("DB_PASS", ""),
        "database"  : "fraud_detection",
    },
}

# ─────────────────────────────────────────────────────────────
# ALERT SYSTEM
# ─────────────────────────────────────────────────────────────
ALERT_CONFIG = {
    "email": {
        "enabled"   : False,
        "smtp_host" : os.getenv("SMTP_HOST", "smtp.gmail.com"),
        "smtp_port" : 587,
        "sender"    : os.getenv("ALERT_EMAIL", "alerts@frauddetect.com"),
        "password"  : os.getenv("ALERT_EMAIL_PASS", ""),
        "recipients": os.getenv("ALERT_RECIPIENTS", "admin@company.com").split(","),
    },
    "fraud_score_threshold": 0.85,
    "alert_cooldown_seconds": 60,
}

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
LOG_CONFIG = {
    "level"         : "INFO",
    "format"        : "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    "date_format"   : "%Y-%m-%d %H:%M:%S",
    "file"          : str(LOG_DIR / "fraud_system.log"),
    "max_bytes"     : 10 * 1024 * 1024,
    "backup_count"  : 5,
}

# ─────────────────────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────────────────────
DASHBOARD_CONFIG = {
    "port"          : 8501,
    "theme"         : "dark",
    "refresh_interval_seconds": 30,
}

# ─────────────────────────────────────────────────────────────
# FEATURE COLUMNS (after engineering)
# ─────────────────────────────────────────────────────────────
RAW_FEATURES = [
    "transaction_amount", "transaction_hour", "transaction_day",
    "transaction_month", "merchant_category", "num_transactions_1h",
    "distance_from_home", "card_present", "foreign_transaction",
    "chip_used", "online_order", "customer_age", "account_age_days",
    "avg_transaction_amount", "num_declined_last_24h",
]

ENGINEERED_FEATURES = [
    "amount_log", "amount_zscore", "night_transaction",
    "weekend_transaction", "high_velocity", "high_distance",
    "no_card_present", "suspicious_merchant", "foreign_no_chip",
    "amount_vs_avg_ratio", "risk_score", "velocity_score",
    "behavioral_score", "time_risk_score",
]

ALL_FEATURES = RAW_FEATURES + ENGINEERED_FEATURES
