import time, json
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
import sys

# Standard path setup
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config import API_CONFIG, MODEL_DIR
from utils.logger import get_logger
from database.db_manager import get_db
from auth.auth_manager import get_auth, verify_token, extract_token_from_header, PERMISSIONS
from alerts.alert_system import get_alert_manager
from models.explainability import generate_fraud_reasons

log = get_logger(__name__)

try:
    from fastapi import FastAPI, HTTPException, Request, Depends, Header
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel as PydanticModel, Field, validator
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    log.warning("FastAPI not installed. Run: pip install fastapi uvicorn")

# =========================
# SAFE SERIES HELPER
# =========================
def _safe_series(df: pd.DataFrame, col: str, default: Any = 0) -> pd.Series:
    return df[col] if col in df.columns else pd.Series(default, index=df.index)

# =========================
# PREDICTION ENGINE
# =========================
class PredictionEngine:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_name = ""
        self.feature_cols = []
        self.scaler = None
        self._loaded = False

    def load(self) -> bool:
        import joblib
        try:
            scaler_path = MODEL_DIR / "scaler.joblib"
            if not scaler_path.exists():
                log.warning("Scaler not found"); return False
            self.scaler = joblib.load(scaler_path)

            for name in ["xgboost", "random_forest", "logistic_regression", "isolation_forest"]:
                path = MODEL_DIR / f"{name}.joblib"
                if path.exists():
                    self.models[name] = joblib.load(path)
                    log.info(f"Loaded: {name}")

            if not self.models: return False

            # Selection logic
            for pref in ["xgboost", "random_forest", "logistic_regression"]:
                if pref in self.models:
                    self.best_model = self.models[pref]
                    self.best_name = pref
                    break
            
            feat_path = MODEL_DIR / "feature_cols.json"
            if feat_path.exists():
                with open(feat_path) as f: self.feature_cols = json.load(f)

            self._loaded = True
            return True
        except Exception as e:
            log.error(f"Loading failed: {e}")
            return False

    def predict_one(self, transaction: Dict, model_name: str = None) -> Dict:
        """Wrapper for predict_batch to ensure logic consistency."""
        res = self.predict_batch([transaction], model_name)
        return res[0]

    def predict_batch(self, transactions: List[Dict], model_name: str = None) -> List[Dict]:
        """Vectorized batch prediction with guaranteed schema output."""
        if not self._loaded and not self.load():
            raise RuntimeError("Models not loaded")

        model = self.models.get(model_name or self.best_name)
        threshold = getattr(model, "threshold", 0.5)
        
        df_raw = pd.DataFrame(transactions)
        if df_raw.empty: return []

        # 1. Feature Engineering
        df_eng = self._engineer_for_inference(df_raw)
        for col in self.feature_cols:
            if col not in df_eng.columns: df_eng[col] = 0.0
        
        df_final = df_eng[self.feature_cols]
        X = self.scaler.transform(df_final)

        # 2. Vectorized Probability (handles 1D and 2D arrays)
        probs_raw = model.predict_proba(X)
        probs = probs_raw[:, 1] if len(probs_raw.shape) == 2 else probs_raw.flatten()
        preds = (probs >= threshold).astype(int)

        # 3. Build Results (Guaranteeing 'summary' key presence)
        results = []
        for i in range(len(probs)):
            try:
                # Explanation logic
                explanation = generate_fraud_reasons(df_final.iloc[i], float(probs[i]))
                
                results.append({
                    "transaction_id": transactions[i].get("transaction_id", f"txn_{i}"),
                    "model_used": model_name or self.best_name,
                    "fraud_score": round(float(probs[i]), 6),
                    "prediction": int(preds[i]),
                    "risk_level": explanation.get("risk_level", "Unknown"),
                    "summary": explanation.get("summary", "No summary provided"),
                    "reasons": explanation.get("reasons", []),
                    "confidence": explanation.get("confidence", 0.5),
                    "timestamp": datetime.utcnow().isoformat()
                })
            except Exception as e:
                # Fallback dictionary so DataFrame column selection doesn't crash
                results.append({
                    "transaction_id": transactions[i].get("transaction_id", f"txn_{i}"),
                    "model_used": "error",
                    "fraud_score": 0.0,
                    "prediction": 0,
                    "risk_level": "Error",
                    "summary": f"Processing failed: {str(e)}",
                    "reasons": [],
                    "confidence": 0,
                    "timestamp": datetime.utcnow().isoformat()
                })
        return results

    def _engineer_for_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Amount features
        amt = _safe_series(df, "transaction_amount")
        df["is_high_amount"] = (amt > 500).astype(int)
        df["amount_log"] = np.log1p(amt)
        
        # Velocity & Behavior
        df["high_velocity"] = (_safe_series(df, "num_transactions_1h") >= 5).astype(int)
        df["many_declines"] = (_safe_series(df, "num_declined_last_24h") >= 3).astype(int)
        df["new_account"] = (_safe_series(df, "account_age_days") < 90).astype(int)
        
        # Tech features
        df["no_card_present"] = (1 - _safe_series(df, "card_present", 1)).astype(int)
        df["no_chip_used"] = (1 - _safe_series(df, "chip_used", 1)).astype(int)
        
        # Time features
        hour = _safe_series(df, "transaction_hour")
        df["night_transaction"] = hour.isin([0,1,2,3,4,22,23]).astype(int)
        
        # Risk Score (Matching your logic)
        df["risk_score"] = (
            df["no_card_present"]*3 + df["high_velocity"]*2 + 
            df["night_transaction"]*1 + df["many_declines"]*3
        )
        df["risk_score_norm"] = (df["risk_score"] / 10).clip(0, 1)
        
        return df

# Initialize singleton
_engine = None
def get_engine():
    global _engine
    if _engine is None: 
        _engine = PredictionEngine()
        _engine.load()
    return _engine

# =========================
# FASTAPI APP DEFINITION
# =========================
if FASTAPI_AVAILABLE:
    app = FastAPI(title="Fraud Detection API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    class TransactionIn(PydanticModel):
        transaction_id: Optional[str] = None
        transaction_amount: float
        transaction_hour: int
        num_transactions_1h: int = 0
        card_present: int = 1
        chip_used: int = 1
        account_age_days: int = 365
        num_declined_last_24h: int = 0
        model_name: Optional[str] = None

    class BatchRequest(PydanticModel):
        transactions: List[TransactionIn]
        model_name: Optional[str] = None

    @app.post("/predict/batch", tags=["Prediction"])
    def predict_batch_endpoint(body: BatchRequest):
        engine = get_engine()
        txns = [t.dict() for t in body.transactions]
        results = engine.predict_batch(txns, body.model_name)
        return {"predictions": results}

# Script entry
if __name__ == "__main__":
    if FASTAPI_AVAILABLE:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)