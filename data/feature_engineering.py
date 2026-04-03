"""
data/feature_engineering.py
────────────────────────────
Stage 3 of the fraud detection pipeline.

Creates engineered features from raw transaction data:
  * Log transforms (amount skew reduction)
  * Z-scores (statistical outlier flags)
  * Time-based risk flags (night, weekend)
  * Velocity flags (high transaction rate)
  * Behavioral features (amount vs customer average)
  * Geographic risk (distance from home)
  * Composite risk scores
  * User behavior profiling
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    FEATURE_CONFIG, MODEL_DIR, ALL_FEATURES,
    ENGINEERED_FEATURES, RAW_FEATURES
)
from utils.logger import get_logger

log = get_logger(__name__)
SCALER_PATH = MODEL_DIR / "scaler.joblib"


# ─────────────────────────────────────────────────────────────
# CORE FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, fit_scaler: bool = False) -> pd.DataFrame:
    """
    Apply the full feature engineering pipeline.

    Parameters
    ----------
    df          : Raw transaction DataFrame.
    fit_scaler  : If True, fit and save the StandardScaler (training mode).
                  If False, load an existing scaler (inference mode).

    Returns
    -------
    pd.DataFrame with original + engineered columns.
    """
    log.info(f"Engineering features (fit_scaler={fit_scaler}) …")
    df = df.copy()

    df = _amount_features(df)
    df = _time_features(df)
    df = _velocity_features(df)
    df = _geographic_features(df)
    df = _behavioral_features(df)
    df = _interaction_features(df)
    df = _composite_risk_scores(df)

    log.info(f"  Feature engineering complete — {len(df.columns)} total columns")
    return df


def _amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_log"] = np.log1p(df["transaction_amount"])
    mu  = df["transaction_amount"].mean()
    std = df["transaction_amount"].std()
    df["amount_zscore"] = (df["transaction_amount"] - mu) / (std + 1e-9)
    threshold = df["transaction_amount"].quantile(0.95)
    df["is_high_amount"] = (df["transaction_amount"] > threshold).astype(int)
    if "avg_transaction_amount" in df.columns:
        df["amount_vs_avg_ratio"] = (
            df["transaction_amount"] / (df["avg_transaction_amount"] + 1e-9)
        ).clip(0, 50)
        df["amount_above_avg"] = (df["amount_vs_avg_ratio"] > 3).astype(int)
    else:
        df["amount_vs_avg_ratio"] = 1.0
        df["amount_above_avg"]    = 0
    return df


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    night_hours = FEATURE_CONFIG["night_hours"]
    df["night_transaction"] = df["transaction_hour"].isin(night_hours).astype(int)
    if "transaction_day" in df.columns:
        df["weekend_transaction"] = df["transaction_day"].isin([5, 6]).astype(int)
    else:
        df["weekend_transaction"] = 0
    df["hour_sin"] = np.sin(2 * np.pi * df["transaction_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["transaction_hour"] / 24)
    if "transaction_month" in df.columns:
        df["month_sin"] = np.sin(2 * np.pi * df["transaction_month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["transaction_month"] / 12)
    else:
        df["month_sin"] = 0.0
        df["month_cos"] = 1.0
    df["time_risk_score"] = (
        df["night_transaction"] * 3 +
        df["weekend_transaction"] * 1
    )
    return df


def _velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    thresh = FEATURE_CONFIG["high_velocity_threshold"]
    if "num_transactions_1h" in df.columns:
        df["high_velocity"] = (df["num_transactions_1h"] >= thresh).astype(int)
        df["velocity_score"] = pd.cut(
            df["num_transactions_1h"],
            bins=[0, 2, 5, 10, np.inf],
            labels=[0, 1, 2, 3],
            include_lowest=True,
        ).astype(int)
    else:
        df["high_velocity"]  = 0
        df["velocity_score"] = 0
    if "num_declined_last_24h" in df.columns:
        df["has_recent_declines"] = (df["num_declined_last_24h"] > 0).astype(int)
        df["many_declines"]       = (df["num_declined_last_24h"] >= 3).astype(int)
    else:
        df["has_recent_declines"] = 0
        df["many_declines"]       = 0
    return df


def _geographic_features(df: pd.DataFrame) -> pd.DataFrame:
    dist_thresh = FEATURE_CONFIG["high_distance_threshold"]
    if "distance_from_home" in df.columns:
        df["high_distance"]      = (df["distance_from_home"] > dist_thresh).astype(int)
        df["very_high_distance"] = (df["distance_from_home"] > 500).astype(int)
        df["distance_log"]       = np.log1p(df["distance_from_home"])
        df["distance_score"] = pd.cut(
            df["distance_from_home"],
            bins=[0, 20, 100, 500, np.inf],
            labels=[0, 1, 2, 3],
            include_lowest=True,
        ).astype(int)
    else:
        df["high_distance"]      = 0
        df["very_high_distance"] = 0
        df["distance_log"]       = 0.0
        df["distance_score"]     = 0
    return df


def _behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    df["no_card_present"] = (1 - df.get("card_present", pd.Series(1, index=df.index))).astype(int)
    df["no_chip_used"]    = (1 - df.get("chip_used",    pd.Series(1, index=df.index))).astype(int)
    df["is_online_order"] = df.get("online_order", pd.Series(0, index=df.index)).astype(int)
    if "account_age_days" in df.columns:
        df["new_account"]     = (df["account_age_days"] < 90).astype(int)
        df["account_age_log"] = np.log1p(df["account_age_days"])
    else:
        df["new_account"]     = 0
        df["account_age_log"] = 7.0
    df["behavioral_score"] = (
        df["no_card_present"]  * 3 +
        df["no_chip_used"]     * 2 +
        df["new_account"]      * 2 +
        df["is_online_order"]  * 1
    )
    return df


def _interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df["foreign_no_chip"] = (
        df.get("foreign_transaction", pd.Series(0, index=df.index)) &
        df["no_chip_used"]
    ).astype(int)
    df["night_high_amount"]  = (df["night_transaction"] & df["is_high_amount"]).astype(int)
    df["velocity_no_card"]   = (df["high_velocity"] & df["no_card_present"]).astype(int)
    risky = FEATURE_CONFIG["risky_merchants"]
    if "merchant_category" in df.columns:
        df["suspicious_merchant"] = df["merchant_category"].isin(risky).astype(int)
    else:
        df["suspicious_merchant"] = 0
    return df


def _composite_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    df["risk_score"] = (
        df.get("no_card_present",     0) * 3 +
        df.get("foreign_transaction", 0) * 2 +
        df.get("high_velocity",       0) * 2 +
        df.get("night_transaction",   0) * 1 +
        df.get("high_distance",       0) * 2 +
        df.get("suspicious_merchant", 0) * 1 +
        df.get("foreign_no_chip",     0) * 3 +
        df.get("many_declines",       0) * 3 +
        df.get("new_account",         0) * 2 +
        df.get("night_high_amount",   0) * 2 +
        df.get("amount_above_avg",    0) * 1
    )
    max_risk = 22
    df["risk_score_norm"] = (df["risk_score"] / max_risk).clip(0, 1)
    df["anomaly_index"] = (
        df.get("amount_zscore",    0).abs() * 0.3 +
        df.get("velocity_score",   0)       * 0.2 +
        df.get("distance_score",   0)       * 0.2 +
        df.get("time_risk_score",  0)       * 0.15 +
        df.get("behavioral_score", 0)       * 0.15
    )
    return df


# ─────────────────────────────────────────────────────────────
# SCALING
# ─────────────────────────────────────────────────────────────

def scale_features(
    X_train : pd.DataFrame,
    X_val   : pd.DataFrame,
    X_test  : pd.DataFrame,
    fit     : bool = True,
) -> tuple:
    """Standard-scale feature matrices."""
    if fit:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        joblib.dump(scaler, SCALER_PATH)
        log.info(f"  Scaler fitted and saved → {SCALER_PATH}")
    else:
        if not SCALER_PATH.exists():
            raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}. Run training first.")
        scaler = joblib.load(SCALER_PATH)
        X_train_s = scaler.transform(X_train)
        log.info(f"  Scaler loaded ← {SCALER_PATH}")

    X_val_s  = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler


def scale_single(X: pd.DataFrame) -> np.ndarray:
    """Scale a single inference sample using the saved scaler."""
    if not SCALER_PATH.exists():
        raise FileNotFoundError("Scaler not found. Run training pipeline first.")
    scaler = joblib.load(SCALER_PATH)
    return scaler.transform(X)


# ─────────────────────────────────────────────────────────────
# FEATURE SELECTION
# ─────────────────────────────────────────────────────────────

def get_feature_columns(df: pd.DataFrame, exclude: list = None) -> list:
    """Return the final list of feature columns to use for modelling."""
    exclude  = exclude or []
    non_feat = {"transaction_id", "is_fraud"} | set(exclude)
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in num_cols if c not in non_feat]


# ─────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────

def build_feature_pipeline(
    train : pd.DataFrame,
    val   : pd.DataFrame,
    test  : pd.DataFrame,
) -> tuple:
    """
    Full feature pipeline: engineer → select → scale.

    Returns
    -------
    (X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, feature_cols, scaler)
    """
    log.info("=" * 60)
    log.info("FEATURE PIPELINE — START")
    log.info("=" * 60)

    train_fe = engineer_features(train, fit_scaler=True)
    val_fe   = engineer_features(val,   fit_scaler=False)
    test_fe  = engineer_features(test,  fit_scaler=False)

    feature_cols = get_feature_columns(train_fe)
    log.info(f"  Using {len(feature_cols)} features")

    X_train = train_fe[feature_cols]
    X_val   = val_fe[feature_cols]
    X_test  = test_fe[feature_cols]

    y_train = train["is_fraud"].values
    y_val   = val["is_fraud"].values
    y_test  = test["is_fraud"].values

    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test, fit=True)

    log.info("FEATURE PIPELINE — COMPLETE")
    return X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, feature_cols, scaler


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from data.data_pipeline import simulate_transactions, split_data
    df = simulate_transactions(n_legit=9700, n_fraud=300)
    train, val, test = split_data(df)
    result = build_feature_pipeline(train, val, test)
    X_tr, X_v, X_te, y_tr, y_v, y_te, cols, scaler = result
    print(f"X_train: {X_tr.shape}  features: {len(cols)}")
