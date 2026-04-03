"""
tests/test_pipeline.py
──────────────────────
Unit tests for every major pipeline component.

Run with:
  pytest tests/ -v
  pytest tests/ -v --tb=short -q   (quiet mode)
"""

import sys
import json
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))


# ─────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_df():
    """Small synthetic DataFrame for fast tests."""
    from data.data_pipeline import simulate_transactions
    return simulate_transactions(n_legit=500, n_fraud=50, seed=0)


@pytest.fixture(scope="session")
def split_dfs(small_df):
    from data.data_pipeline import clean_data, split_data
    df = clean_data(small_df)
    return split_data(df)


@pytest.fixture(scope="session")
def feature_arrays(split_dfs):
    train, val, test = split_dfs
    from data.feature_engineering import build_feature_pipeline
    return build_feature_pipeline(train, val, test)


# ─────────────────────────────────────────────────────────────
# DATA PIPELINE TESTS
# ─────────────────────────────────────────────────────────────

class TestDataPipeline:

    def test_simulate_shape(self, small_df):
        assert len(small_df) == 550
        assert "is_fraud" in small_df.columns
        assert "transaction_id" in small_df.columns

    def test_fraud_rate(self, small_df):
        rate = small_df["is_fraud"].mean()
        assert 0.05 < rate < 0.20, f"Unexpected fraud rate: {rate:.2%}"

    def test_no_nulls_after_simulation(self, small_df):
        assert small_df.isnull().sum().sum() == 0

    def test_transaction_ids_unique(self, small_df):
        assert small_df["transaction_id"].nunique() == len(small_df)

    def test_clean_removes_duplicates(self, small_df):
        from data.data_pipeline import clean_data
        df_with_dups = pd.concat([small_df, small_df.head(10)], ignore_index=True)
        cleaned = clean_data(df_with_dups)
        assert len(cleaned) == len(small_df)

    def test_split_sizes(self, split_dfs):
        train, val, test = split_dfs
        total = len(train) + len(val) + len(test)
        # Allow rounding tolerance
        assert abs(total - 550) <= 2

    def test_split_stratification(self, split_dfs):
        train, val, test = split_dfs
        for df in [train, val, test]:
            rate = df["is_fraud"].mean()
            assert 0.04 < rate < 0.25, f"Fraud rate out of range: {rate:.2%}"

    def test_ingest_missing_file(self):
        from data.data_pipeline import ingest_file
        with pytest.raises(FileNotFoundError):
            ingest_file("/nonexistent/path.csv")

    def test_quality_report_keys(self, small_df):
        from data.data_pipeline import assess_quality
        report = assess_quality(small_df)
        for key in ["shape", "missing", "duplicates", "class_balance"]:
            assert key in report


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING TESTS
# ─────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_engineer_adds_columns(self, small_df):
        from data.feature_engineering import engineer_features
        df_fe = engineer_features(small_df)
        new_cols = {"amount_log", "night_transaction", "risk_score",
                    "behavioral_score", "anomaly_index"}
        for col in new_cols:
            assert col in df_fe.columns, f"Missing column: {col}"

    def test_amount_log_non_negative(self, small_df):
        from data.feature_engineering import engineer_features
        df_fe = engineer_features(small_df)
        assert (df_fe["amount_log"] >= 0).all()

    def test_night_transaction_binary(self, small_df):
        from data.feature_engineering import engineer_features
        df_fe = engineer_features(small_df)
        assert set(df_fe["night_transaction"].unique()).issubset({0, 1})

    def test_risk_score_non_negative(self, small_df):
        from data.feature_engineering import engineer_features
        df_fe = engineer_features(small_df)
        assert (df_fe["risk_score"] >= 0).all()

    def test_feature_pipeline_shapes(self, feature_arrays):
        X_tr, X_v, X_te, y_tr, y_v, y_te, cols, scaler = feature_arrays
        assert X_tr.shape[1] == X_v.shape[1] == X_te.shape[1]
        assert len(cols) == X_tr.shape[1]
        assert len(y_tr) == X_tr.shape[0]

    def test_get_feature_columns_excludes_label(self, small_df):
        from data.feature_engineering import get_feature_columns, engineer_features
        df_fe = engineer_features(small_df)
        cols = get_feature_columns(df_fe)
        assert "is_fraud" not in cols
        assert "transaction_id" not in cols


# ─────────────────────────────────────────────────────────────
# ML MODEL TESTS
# ─────────────────────────────────────────────────────────────

class TestMLModels:

    @pytest.fixture(autouse=True)
    def arrays(self, feature_arrays):
        X_tr, X_v, X_te, y_tr, y_v, y_te, cols, _ = feature_arrays
        self.X_tr  = X_tr
        self.X_v   = X_v
        self.X_te  = X_te
        self.y_tr  = y_tr
        self.y_v   = y_v
        self.y_te  = y_te
        self.cols  = cols

    def test_isolation_forest_trains(self):
        from models.ml_models import IsolationForestModel
        m = IsolationForestModel()
        m.train(self.X_tr, self.y_tr)
        assert m.trained

    def test_isolation_forest_predict_proba_range(self):
        from models.ml_models import IsolationForestModel
        m = IsolationForestModel()
        m.train(self.X_tr, self.y_tr)
        probs = m.predict_proba(self.X_te)
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_random_forest_trains(self):
        from models.ml_models import RandomForestModel
        m = RandomForestModel()
        m.train(self.X_tr, self.y_tr)
        assert m.trained

    def test_random_forest_evaluate_keys(self):
        from models.ml_models import RandomForestModel
        m = RandomForestModel()
        m.train(self.X_tr, self.y_tr)
        result = m.evaluate(self.X_te, self.y_te)
        for k in ["precision", "recall", "f1", "roc_auc"]:
            assert k in result
            assert 0.0 <= result[k] <= 1.0

    def test_logistic_regression_trains(self):
        from models.ml_models import LogisticRegressionModel
        m = LogisticRegressionModel()
        m.train(self.X_tr, self.y_tr)
        assert m.trained

    def test_logistic_regression_predict_binary(self):
        from models.ml_models import LogisticRegressionModel
        m = LogisticRegressionModel()
        m.train(self.X_tr, self.y_tr)
        preds = m.predict(self.X_te)
        assert set(preds).issubset({0, 1})

    def test_threshold_optimizer(self):
        from models.ml_models import ThresholdOptimizer, LogisticRegressionModel
        m = LogisticRegressionModel()
        m.train(self.X_tr, self.y_tr)
        probs = m.predict_proba(self.X_v)
        opt = ThresholdOptimizer(metric="f1")
        t = opt.fit(self.y_v, probs)
        assert 0.05 <= t <= 0.95

    def test_model_comparator(self):
        from models.ml_models import (
            ModelComparator, RandomForestModel, LogisticRegressionModel
        )
        rf = RandomForestModel(); rf.train(self.X_tr, self.y_tr)
        lr = LogisticRegressionModel(); lr.train(self.X_tr, self.y_tr)
        comp = ModelComparator()
        df = comp.compare({"rf": rf, "lr": lr}, self.X_te, self.y_te)
        assert len(df) == 2
        assert "ROC-AUC" in df.columns


# ─────────────────────────────────────────────────────────────
# EXPLAINABILITY TESTS
# ─────────────────────────────────────────────────────────────

class TestExplainability:

    def test_generate_fraud_reasons_fraud(self):
        from models.explainability import generate_fraud_reasons
        txn = pd.Series({
            "night_transaction": 1, "high_velocity": 1,
            "foreign_no_chip": 1,  "no_card_present": 1,
            "risk_score": 10,
        })
        result = generate_fraud_reasons(txn, 0.9)
        assert result["verdict"] == "FRAUD"
        assert result["risk_level"] in ("CRITICAL", "HIGH")
        assert len(result["reasons"]) > 0

    def test_generate_fraud_reasons_legit(self):
        from models.explainability import generate_fraud_reasons
        txn = pd.Series({
            "night_transaction": 0, "high_velocity": 0,
            "foreign_no_chip": 0,  "no_card_present": 0,
            "risk_score": 0,
        })
        result = generate_fraud_reasons(txn, 0.1)
        assert result["verdict"] == "LEGITIMATE"

    def test_local_explainer_shape(self, feature_arrays):
        from models.ml_models import LogisticRegressionModel
        from models.explainability import LocalExplainer
        X_tr, _, X_te, y_tr, _, _, cols, _ = feature_arrays
        m = LogisticRegressionModel()
        m.train(X_tr, y_tr)
        exp = LocalExplainer(m, cols, n_samples=100)
        contribs = exp.explain(X_te[0])
        assert len(contribs) == len(cols)


# ─────────────────────────────────────────────────────────────
# DATABASE TESTS
# ─────────────────────────────────────────────────────────────

class TestDatabase:

    @pytest.fixture(autouse=True)
    def db(self, tmp_path, monkeypatch):
        """Use a fresh in-memory SQLite DB for each test."""
        import config
        monkeypatch.setattr(config.DB_CONFIG, "__getitem__",
                            lambda self, k: ":memory:" if k == "sqlite_path"
                            else dict.__getitem__(self, k))
        # Patch at module level
        import database.db_manager as dbm
        dbm._db_instance = None
        from database.db_manager import DatabaseManager
        db = DatabaseManager("sqlite")
        db.db_path = str(tmp_path / "test.db")
        db.initialize_schema()
        return db

    def test_create_and_authenticate_user(self, db):
        db.create_user("testuser", "test@test.com", "password123", "analyst")
        user = db.authenticate_user("testuser", "password123")
        assert user is not None
        assert user["username"] == "testuser"

    def test_wrong_password_returns_none(self, db):
        db.create_user("user2", "u2@test.com", "correct123", "analyst")
        result = db.authenticate_user("user2", "wrongpassword")
        assert result is None

    def test_insert_and_retrieve_transaction(self, db):
        txn_id = db.insert_transaction({
            "transaction_id"    : "TXN001",
            "transaction_amount": 150.0,
            "transaction_hour"  : 14,
            "is_fraud"          : 0,
        })
        txn = db.get_transaction(txn_id)
        assert txn is not None
        assert txn["transaction_amount"] == 150.0

    def test_insert_and_retrieve_prediction(self, db):
        pred_id = db.insert_prediction({
            "transaction_id": "TXN001",
            "model_name"    : "xgboost",
            "fraud_score"   : 0.82,
            "prediction"    : 1,
            "threshold"     : 0.5,
            "confidence"    : 82.0,
            "risk_level"    : "HIGH",
            "reasons"       : [],
        })
        preds = db.get_predictions(limit=10)
        assert len(preds) >= 1

    def test_fraud_stats(self, db):
        for i in range(5):
            db.insert_prediction({
                "transaction_id": f"TXN{i:03d}",
                "model_name"    : "rf",
                "fraud_score"   : 0.9 if i < 2 else 0.1,
                "prediction"    : 1 if i < 2 else 0,
                "threshold"     : 0.5,
            })
        stats = db.get_fraud_stats()
        assert stats["total_predictions"] == 5
        assert stats["total_fraud"] == 2

    def test_create_and_acknowledge_alert(self, db):
        aid = db.create_alert("TXN001", 0.95, "CRITICAL", "Test alert")
        assert aid > 0
        db.acknowledge_alert(aid)
        alerts = db.get_recent_alerts()
        acked = [a for a in alerts if a["id"] == aid]
        assert acked[0]["acknowledged"] == 1

    def test_audit_log(self, db):
        db.log_event("test_event", endpoint="/test", status_code=200)
        log_entries = db.get_audit_log(limit=10)
        assert any(e["event_type"] == "test_event" for e in log_entries)


# ─────────────────────────────────────────────────────────────
# AUTH TESTS
# ─────────────────────────────────────────────────────────────

class TestAuth:

    def test_create_and_verify_token(self):
        from auth.auth_manager import create_token, verify_token
        user = {"id": "usr001", "username": "manjeet", "role": "analyst"}
        token = create_token(user)
        payload = verify_token(token)
        assert payload is not None
        assert payload["username"] == "manjeet"
        assert payload["role"] == "analyst"

    def test_invalid_token_returns_none(self):
        from auth.auth_manager import verify_token
        result = verify_token("not.a.valid.token")
        assert result is None

    def test_extract_bearer_token(self):
        from auth.auth_manager import extract_token_from_header
        token = extract_token_from_header("Bearer my.jwt.token")
        assert token == "my.jwt.token"

    def test_extract_missing_header(self):
        from auth.auth_manager import extract_token_from_header
        assert extract_token_from_header("") is None
        assert extract_token_from_header(None) is None

    def test_permissions(self):
        from auth.auth_manager import PERMISSIONS
        assert "train_model" in PERMISSIONS["admin"]
        assert "train_model" not in PERMISSIONS["analyst"]
        assert "predict" in PERMISSIONS["analyst"]
        assert "predict" not in PERMISSIONS["viewer"]


# ─────────────────────────────────────────────────────────────
# ALERT SYSTEM TESTS
# ─────────────────────────────────────────────────────────────

class TestAlertSystem:

    def test_risk_level_mapping(self):
        from alerts.alert_system import AlertManager
        mgr = AlertManager.__new__(AlertManager)
        assert mgr._compute_risk_level(0.90) == "CRITICAL"
        assert mgr._compute_risk_level(0.70) == "HIGH"
        assert mgr._compute_risk_level(0.50) == "MEDIUM"
        assert mgr._compute_risk_level(0.20) == "LOW"

    def test_cooldown_logic(self):
        import time
        from alerts.alert_system import AlertManager
        mgr = AlertManager.__new__(AlertManager)
        mgr.cooldown_s = 60
        mgr._last_alert_time = {}
        import threading
        mgr._lock = threading.Lock()

        assert not mgr._in_cooldown("TXN_X")
        mgr._mark_cooldown("TXN_X")
        assert mgr._in_cooldown("TXN_X")

    def test_build_message(self):
        from alerts.alert_system import AlertManager
        alert = {
            "transaction_id": "TXN999",
            "fraud_score": 0.95,
            "risk_level": "CRITICAL",
            "reasons": [{"reason": "Night transaction"}, {"reason": "No chip"}],
        }
        msg = AlertManager._build_message(alert)
        assert "TXN999" in msg
        assert "CRITICAL" in msg


# ─────────────────────────────────────────────────────────────
# CONFIG TESTS
# ─────────────────────────────────────────────────────────────

class TestConfig:

    def test_required_config_keys(self):
        from config import (DATA_CONFIG, MODEL_CONFIG, API_CONFIG,
                             ALERT_CONFIG, LOG_CONFIG, FEATURE_CONFIG)
        assert "n_legitimate" in DATA_CONFIG
        assert "random_forest" in MODEL_CONFIG
        assert "port" in API_CONFIG
        assert "fraud_score_threshold" in ALERT_CONFIG

    def test_feature_lists_non_empty(self):
        from config import RAW_FEATURES, ENGINEERED_FEATURES, ALL_FEATURES
        assert len(RAW_FEATURES) > 0
        assert len(ENGINEERED_FEATURES) > 0
        assert len(ALL_FEATURES) == len(RAW_FEATURES) + len(ENGINEERED_FEATURES)

    def test_directories_created(self):
        from config import DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR
        for d in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR]:
            assert d.exists()


# ─────────────────────────────────────────────────────────────
# PREDICTION ENGINE (API) TESTS
# ─────────────────────────────────────────────────────────────

class TestPredictionEngine:

    def test_engineer_for_inference(self):
        from api.app import PredictionEngine
        engine = PredictionEngine()
        txn_df = pd.DataFrame([{
            "transaction_amount"    : 250.0,
            "transaction_hour"      : 2,
            "transaction_day"       : 6,
            "transaction_month"     : 3,
            "merchant_category"     : 1,
            "num_transactions_1h"   : 8,
            "distance_from_home"    : 450.0,
            "card_present"          : 0,
            "foreign_transaction"   : 1,
            "chip_used"             : 0,
            "online_order"          : 1,
            "customer_age"          : 28,
            "account_age_days"      : 30,
            "avg_transaction_amount": 90.0,
            "num_declined_last_24h" : 4,
        }])
        result = engine._engineer_for_inference(txn_df)
        assert "night_transaction" in result.columns
        assert "risk_score" in result.columns
        assert result["night_transaction"].iloc[0] == 1

    def test_high_risk_transaction_features(self):
        from api.app import PredictionEngine
        engine = PredictionEngine()
        high_risk = pd.DataFrame([{
            "transaction_amount"    : 5000.0,
            "transaction_hour"      : 3,
            "transaction_day"       : 0,
            "transaction_month"     : 1,
            "merchant_category"     : 1,
            "num_transactions_1h"   : 10,
            "distance_from_home"    : 800.0,
            "card_present"          : 0,
            "foreign_transaction"   : 1,
            "chip_used"             : 0,
            "online_order"          : 1,
            "customer_age"          : 25,
            "account_age_days"      : 10,
            "avg_transaction_amount": 85.0,
            "num_declined_last_24h" : 5,
        }])
        result = engine._engineer_for_inference(high_risk)
        assert result["night_transaction"].iloc[0] == 1
        assert result["high_velocity"].iloc[0] == 1
        assert result["no_card_present"].iloc[0] == 1
        assert result["foreign_no_chip"].iloc[0] == 1
        assert result["risk_score"].iloc[0] >= 10


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
