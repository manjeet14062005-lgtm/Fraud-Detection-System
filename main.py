"""
main.py
───────
Master orchestration script for the Fraud Detection System.

Runs the full pipeline end-to-end:
  Stage 1 — Data Pipeline     (simulate / ingest → clean → split)
  Stage 2 — EDA               (statistics + plots)
  Stage 3 — Feature Engineering
  Stage 4 — ML Model Training  (IF, RF, LR, XGB)
  Stage 5 — Deep Learning      (Autoencoder, optional)
  Stage 6 — Explainable AI     (SHAP, LIME, feature importance)
  Stage 7 — Persist artefacts  (feature cols, model metrics to DB)

After running main.py you can start the API and dashboard:
  uvicorn api.app:app --reload
  streamlit run dashboard/streamlit_app.py
"""

import json
import argparse
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_DIR, OUTPUT_DIR
from utils.logger import get_logger

log = get_logger("main")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Fraud Detection System — full pipeline runner"
    )
    p.add_argument("--data",    default=None,  help="Path to external CSV/Parquet")
    p.add_argument("--no-eda",  action="store_true", help="Skip EDA plots")
    p.add_argument("--no-dl",   action="store_true", help="Skip deep learning")
    p.add_argument("--no-xai",  action="store_true", help="Skip XAI pipeline")
    p.add_argument("--quick",   action="store_true",
                   help="Fast mode: smaller dataset, fewer estimators")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────
# QUICK-MODE PATCHING
# ─────────────────────────────────────────────────────────────

def apply_quick_mode():
    """Reduce dataset and estimator counts for a fast smoke-test run."""
    import config as cfg
    cfg.DATA_CONFIG["n_legitimate"] = 9_700
    cfg.DATA_CONFIG["n_fraud"]      = 300
    cfg.MODEL_CONFIG["random_forest"]["n_estimators"]  = 50
    cfg.MODEL_CONFIG["xgboost"]["n_estimators"]        = 50
    cfg.MODEL_CONFIG["isolation_forest"]["n_estimators"]= 50
    cfg.MODEL_CONFIG["autoencoder"]["epochs"]           = 5
    log.info("Quick mode enabled — reduced dataset & estimators")


# ─────────────────────────────────────────────────────────────
# PIPELINE STAGES
# ─────────────────────────────────────────────────────────────

def stage_data(external_path=None):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 1 — DATA PIPELINE")
    log.info("█" * 60)
    from data.data_pipeline import build_pipeline
    return build_pipeline(external_path)


def stage_eda(train_df):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 2 — EXPLORATORY DATA ANALYSIS")
    log.info("█" * 60)
    from data.eda import run_eda
    run_eda(train_df)


def stage_features(train, val, test):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 3 — FEATURE ENGINEERING")
    log.info("█" * 60)
    from data.feature_engineering import build_feature_pipeline
    return build_feature_pipeline(train, val, test)


def stage_ml(X_tr, X_v, X_te, y_tr, y_v, y_te, feature_cols):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 4 — ML MODEL TRAINING")
    log.info("█" * 60)
    from models.ml_models import train_all_models
    return train_all_models(X_tr, X_v, X_te, y_tr, y_v, y_te, feature_cols)


def stage_deep_learning(X_tr, X_v, X_te, y_tr, y_v, y_te):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 5 — DEEP LEARNING (Autoencoder)")
    log.info("█" * 60)
    from models.deep_learning import train_autoencoder
    return train_autoencoder(X_tr, X_v, X_te, y_tr, y_v, y_te)


def stage_xai(best_model, X_tr, X_te, y_te, feature_cols):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 6 — EXPLAINABLE AI")
    log.info("█" * 60)
    from models.explainability import run_xai_pipeline
    return run_xai_pipeline(best_model, X_tr, X_te, y_te, feature_cols)


def stage_persist(models, comp_df, feature_cols):
    log.info("\n" + "█" * 60)
    log.info("  STAGE 7 — PERSISTING ARTEFACTS")
    log.info("█" * 60)

    # Save feature columns list for inference
    feat_path = MODEL_DIR / "feature_cols.json"
    with open(feat_path, "w") as f:
        json.dump(feature_cols, f)
    log.info(f"  Feature columns saved → {feat_path}")

    # Save metrics to DB
    try:
        from database.db_manager import get_db
        db = get_db()
        for _, row in comp_df.iterrows():
            db.save_model_metrics({
                "model"    : row["Model"],
                "precision": row["Precision"],
                "recall"   : row["Recall"],
                "f1"       : row["F1"],
                "roc_auc"  : row["ROC-AUC"],
                "threshold": getattr(models.get(row["Model"]), "threshold", 0.5),
                "n_samples": None,
                "metadata" : {},
            })
        log.info("  Model metrics saved to database ✓")
    except Exception as e:
        log.warning(f"  DB persist skipped: {e}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    if args.quick:
        apply_quick_mode()

    log.info("=" * 60)
    log.info("  FRAUD DETECTION SYSTEM — FULL PIPELINE")
    log.info("=" * 60)

    # Stage 1 — Data
    train, val, test = stage_data(args.data)

    # Stage 2 — EDA
    if not args.no_eda:
        stage_eda(train)

    # Stage 3 — Features
    X_tr, X_v, X_te, y_tr, y_v, y_te, feature_cols, scaler = \
        stage_features(train, val, test)

    # Stage 4 — ML models
    models, best_name, comp_df = stage_ml(
        X_tr, X_v, X_te, y_tr, y_v, y_te, feature_cols
    )

    # Stage 5 — Deep learning
    if not args.no_dl:
        ae_model = stage_deep_learning(X_tr, X_v, X_te, y_tr, y_v, y_te)

    # Stage 6 — XAI
    if not args.no_xai:
        best_model = models[best_name]
        stage_xai(best_model, X_tr, X_te, y_te, feature_cols)

    # Stage 7 — Persist
    stage_persist(models, comp_df, feature_cols)

    # ── Summary ───────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  PIPELINE COMPLETE ✅")
    log.info("=" * 60)
    log.info(f"  Best model : {best_name}")
    log.info(f"  Features   : {len(feature_cols)}")
    log.info(f"  Outputs    : {OUTPUT_DIR}")
    log.info("")
    log.info("  Next steps:")
    log.info("    Start API  : uvicorn api.app:app --reload --port 8000")
    log.info("    Dashboard  : streamlit run dashboard/streamlit_app.py")
    log.info("=" * 60)

    return models, best_name


if __name__ == "__main__":
    main()
