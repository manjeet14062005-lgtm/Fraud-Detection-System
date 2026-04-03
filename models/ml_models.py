"""
models/ml_models.py
───────────────────
Implements, trains, evaluates and compares four ML models:
  1. Isolation Forest   (unsupervised anomaly detection)
  2. Random Forest      (ensemble classifier)
  3. Logistic Regression (linear baseline)
  4. XGBoost            (gradient boosting)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional, Tuple
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, auc,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_CONFIG, MODEL_DIR, OUTPUT_DIR
from utils.logger import get_logger

log = get_logger(__name__)
PLOT_DIR = OUTPUT_DIR / "models"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# BASE MODEL
# ─────────────────────────────────────────────────────────────

class BaseModel:
    name      : str    = "base"
    model     : object = None
    threshold : float  = 0.5
    trained   : bool   = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        t = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X) >= t).astype(int)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict:
        y_prob = self.predict_proba(X)
        y_pred = self.predict(X)
        return {
            "model"    : self.name,
            "threshold": self.threshold,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall"   : recall_score(y_true, y_pred, zero_division=0),
            "f1"       : f1_score(y_true, y_pred, zero_division=0),
            "roc_auc"  : roc_auc_score(y_true, y_prob),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(
                y_true, y_pred, target_names=["Legit", "Fraud"], output_dict=True
            ),
        }

    def save(self) -> Path:
        path = MODEL_DIR / f"{self.name}.joblib"
        joblib.dump(self, path)
        log.info(f"  Model saved → {path}")
        return path

    @classmethod
    def load(cls, name: str) -> "BaseModel":
        path = MODEL_DIR / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        obj = joblib.load(path)
        log.info(f"  Model loaded ← {path}")
        return obj


# ─────────────────────────────────────────────────────────────
# 1. ISOLATION FOREST
# ─────────────────────────────────────────────────────────────

class IsolationForestModel(BaseModel):
    name = "isolation_forest"

    def __init__(self):
        cfg = MODEL_CONFIG["isolation_forest"]
        self.model = IsolationForest(**cfg)
        log.info(f"IsolationForestModel created  n_estimators={cfg['n_estimators']}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        fraud_rate = y_train.mean()
        self.model.set_params(contamination=float(fraud_rate))
        log.info(f"  Training Isolation Forest (contamination={fraud_rate:.4f}) ...")
        self.model.fit(X_train)
        self.trained = True
        log.info("  Isolation Forest trained")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw  = self.model.score_samples(X)
        norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
        return 1.0 - norm


# ─────────────────────────────────────────────────────────────
# 2. RANDOM FOREST
# ─────────────────────────────────────────────────────────────

class RandomForestModel(BaseModel):
    name = "random_forest"

    def __init__(self):
        cfg = MODEL_CONFIG["random_forest"]
        self.model = RandomForestClassifier(**cfg)
        log.info(f"RandomForestModel created  n_estimators={cfg['n_estimators']}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        log.info("  Training Random Forest ...")
        self.model.fit(X_train, y_train)
        self.trained = True
        log.info("  Random Forest trained")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def feature_importances(self, feature_names: list) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────
# 3. LOGISTIC REGRESSION
# ─────────────────────────────────────────────────────────────

class LogisticRegressionModel(BaseModel):
    name = "logistic_regression"

    def __init__(self):
        cfg = MODEL_CONFIG["logistic_regression"]
        self.model = LogisticRegression(**cfg)
        log.info("LogisticRegressionModel created")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        log.info("  Training Logistic Regression ...")
        self.model.fit(X_train, y_train)
        self.trained = True
        log.info("  Logistic Regression trained")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def coefficients(self, feature_names: list) -> pd.Series:
        return pd.Series(
            self.model.coef_[0], index=feature_names
        ).sort_values(key=abs, ascending=False)


# ─────────────────────────────────────────────────────────────
# 4. XGBOOST
# ─────────────────────────────────────────────────────────────

class XGBoostModel(BaseModel):
    name = "xgboost"

    def __init__(self):
        if not XGBOOST_AVAILABLE:
            raise ImportError("xgboost not installed. Run: pip install xgboost")
        cfg = {k: v for k, v in MODEL_CONFIG["xgboost"].items()
               if k not in ("use_label_encoder",)}
        self.model = XGBClassifier(**cfg, verbosity=0)
        log.info(f"XGBoostModel created  n_estimators={cfg['n_estimators']}")

    def train(self, X_train, y_train, X_val=None, y_val=None) -> None:
        log.info("  Training XGBoost ...")
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        self.trained = True
        log.info("  XGBoost trained")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def feature_importances(self, feature_names: list) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────
# THRESHOLD OPTIMIZER
# ─────────────────────────────────────────────────────────────

class ThresholdOptimizer:
    """Finds optimal classification threshold by sweeping a grid."""

    def __init__(self, metric="f1", n_thresholds=500,
                 business_fn_cost=10, business_fp_cost=1):
        self.metric           = metric
        self.n_thresholds     = n_thresholds
        self.business_fn_cost = business_fn_cost
        self.business_fp_cost = business_fp_cost
        self.best_threshold   : float = 0.5
        self.best_score       : float = 0.0

    def fit(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        thresholds = np.linspace(0.05, 0.95, self.n_thresholds)
        scores = [self._score(y_true, (y_prob >= t).astype(int), y_prob)
                  for t in thresholds]
        best_idx            = int(np.argmax(scores))
        self.best_threshold = float(thresholds[best_idx])
        self.best_score     = float(scores[best_idx])
        log.info(f"  Optimal threshold: {self.best_threshold:.4f}  "
                 f"({self.metric.upper()}={self.best_score:.4f})")
        return self.best_threshold

    def _score(self, y_true, y_pred, y_prob) -> float:
        if self.metric == "f1":
            return f1_score(y_true, y_pred, zero_division=0)
        if self.metric == "precision":
            return precision_score(y_true, y_pred, zero_division=0)
        if self.metric == "recall":
            return recall_score(y_true, y_pred, zero_division=0)
        if self.metric == "business":
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            return -(fn * self.business_fn_cost + fp * self.business_fp_cost)
        return roc_auc_score(y_true, y_prob)

    def plot_threshold_curve(self, y_true, y_prob, save_path=None) -> None:
        thresholds = np.linspace(0.05, 0.95, self.n_thresholds)
        f1s, precs, recs = [], [], []
        for t in thresholds:
            yp = (y_prob >= t).astype(int)
            f1s.append(f1_score(y_true, yp, zero_division=0))
            precs.append(precision_score(y_true, yp, zero_division=0))
            recs.append(recall_score(y_true, yp, zero_division=0))
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        ax.plot(thresholds, f1s,   label="F1",       color="#4CAF50", lw=2)
        ax.plot(thresholds, precs, label="Precision", color="#2196F3", lw=2)
        ax.plot(thresholds, recs,  label="Recall",    color="#FF9800", lw=2)
        ax.axvline(self.best_threshold, color="white", linestyle="--", lw=1.5,
                   label=f"Optimal = {self.best_threshold:.3f}")
        ax.set_xlabel("Threshold", color="#E0E0E0"); ax.set_ylabel("Score", color="#E0E0E0")
        ax.set_title("Threshold Optimization Curve", fontsize=13, color="#E0E0E0", fontweight="bold")
        ax.tick_params(colors="#AAA"); ax.spines[["top","right"]].set_visible(False)
        ax.legend(labelcolor="#E0E0E0", facecolor="#1A1D27")
        path = save_path or PLOT_DIR / "threshold_optimization.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        log.info(f"  Threshold plot saved -> {path}")


# ─────────────────────────────────────────────────────────────
# MODEL COMPARATOR
# ─────────────────────────────────────────────────────────────

class ModelComparator:
    def __init__(self):
        self.results         : Dict[str, Dict] = {}
        self.best_model_name : str             = ""

    def compare(self, models: Dict[str, BaseModel],
                X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
        log.info("Comparing models ...")
        rows = []
        for name, model in models.items():
            metrics = model.evaluate(X_test, y_test)
            self.results[name] = metrics
            rows.append({"Model": name,
                         "Precision": round(metrics["precision"], 4),
                         "Recall"   : round(metrics["recall"],    4),
                         "F1"       : round(metrics["f1"],        4),
                         "ROC-AUC"  : round(metrics["roc_auc"],   4)})
        df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
        self.best_model_name = df.iloc[0]["Model"]
        log.info("\n" + df.to_string(index=False))
        log.info(f"\n  Best model: {self.best_model_name}")
        df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
        return df

    def plot_comparison(self, df: pd.DataFrame) -> None:
        metrics = ["Precision", "Recall", "F1", "ROC-AUC"]
        colors  = ["#4CAF50", "#2196F3", "#FF9800", "#E91E63"]
        fig, axes = plt.subplots(1, 4, figsize=(18, 6))
        fig.suptitle("Model Comparison", fontsize=15, fontweight="bold", color="#E0E0E0")
        fig.patch.set_facecolor("#0F1117")
        for ax, metric, color in zip(axes, metrics, colors):
            ax.set_facecolor("#1A1D27")
            bars = ax.bar(df["Model"], df[metric], color=color, alpha=0.85,
                          edgecolor="#444", linewidth=0.8)
            for bar, val in zip(bars, df[metric]):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", fontsize=9, color="#E0E0E0")
            ax.set_title(metric, fontsize=11, color="#E0E0E0")
            ax.set_ylim(0, 1.1); ax.tick_params(axis="x", rotation=20, labelsize=8)
            ax.tick_params(colors="#AAA"); ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        path = PLOT_DIR / "model_comparison.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

    def plot_roc_curves(self, models, X_test, y_test) -> None:
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        colors = ["#4CAF50", "#2196F3", "#FF9800", "#E91E63"]
        for (name, model), color in zip(models.items(), colors):
            fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test))
            ax.plot(fpr, tpr, lw=2, color=color, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        ax.plot([0,1],[0,1], "w--", alpha=0.4, lw=1)
        ax.set_xlabel("False Positive Rate", color="#E0E0E0")
        ax.set_ylabel("True Positive Rate",  color="#E0E0E0")
        ax.set_title("ROC Curves", fontsize=14, fontweight="bold", color="#E0E0E0")
        ax.legend(facecolor="#1A1D27", labelcolor="#E0E0E0"); ax.tick_params(colors="#AAA")
        ax.spines[["top","right"]].set_visible(False)
        path = PLOT_DIR / "roc_curves.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  ROC curves saved -> {path}")

    def plot_pr_curves(self, models, X_test, y_test) -> None:
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        colors = ["#4CAF50", "#2196F3", "#FF9800", "#E91E63"]
        for (name, model), color in zip(models.items(), colors):
            prec, rec, _ = precision_recall_curve(y_test, model.predict_proba(X_test))
            ax.plot(rec, prec, lw=2, color=color, label=f"{name} (AUC={auc(rec,prec):.3f})")
        ax.axhline(y_test.mean(), color="white", linestyle="--", alpha=0.4)
        ax.set_xlabel("Recall", color="#E0E0E0"); ax.set_ylabel("Precision", color="#E0E0E0")
        ax.set_title("PR Curves", fontsize=14, fontweight="bold", color="#E0E0E0")
        ax.legend(facecolor="#1A1D27", labelcolor="#E0E0E0"); ax.tick_params(colors="#AAA")
        ax.spines[["top","right"]].set_visible(False)
        path = PLOT_DIR / "pr_curves.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  PR curves saved -> {path}")

    def plot_confusion_matrices(self, models, X_test, y_test) -> None:
        import seaborn as sns
        n = len(models)
        fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
        fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", color="#E0E0E0")
        fig.patch.set_facecolor("#0F1117")
        if n == 1: axes = [axes]
        for ax, (name, model) in zip(axes, models.items()):
            cm = confusion_matrix(y_test, model.predict(X_test))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax,
                        xticklabels=["Legit","Fraud"], yticklabels=["Legit","Fraud"],
                        linewidths=1, linecolor="#0F1117", annot_kws={"size": 13}, cbar=False)
            ax.set_facecolor("#1A1D27"); ax.set_title(name, fontsize=11, color="#E0E0E0")
            ax.set_xlabel("Predicted", color="#E0E0E0"); ax.set_ylabel("Actual", color="#E0E0E0")
            ax.tick_params(colors="#AAA")
        plt.tight_layout()
        path = PLOT_DIR / "confusion_matrices.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  Confusion matrices saved -> {path}")


# ─────────────────────────────────────────────────────────────
# FULL TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────

def train_all_models(
    X_train, X_val, X_test, y_train, y_val, y_test, feature_cols
) -> Tuple[Dict[str, BaseModel], str, pd.DataFrame]:
    log.info("=" * 60)
    log.info("ML TRAINING PIPELINE — START")
    log.info("=" * 60)

    models    : Dict[str, BaseModel] = {}
    optimizer = ThresholdOptimizer(metric="f1")

    log.info("\n[1/4] Isolation Forest")
    iso = IsolationForestModel()
    iso.train(X_train, y_train)
    iso.threshold = optimizer.fit(y_val, iso.predict_proba(X_val))
    optimizer.plot_threshold_curve(y_val, iso.predict_proba(X_val),
        save_path=PLOT_DIR / "threshold_isolation_forest.png")
    iso.save(); models["isolation_forest"] = iso

    log.info("\n[2/4] Random Forest")
    rf = RandomForestModel()
    rf.train(X_train, y_train)
    rf.threshold = optimizer.fit(y_val, rf.predict_proba(X_val))
    rf.save(); models["random_forest"] = rf

    log.info("\n[3/4] Logistic Regression")
    lr = LogisticRegressionModel()
    lr.train(X_train, y_train)
    lr.threshold = optimizer.fit(y_val, lr.predict_proba(X_val))
    lr.save(); models["logistic_regression"] = lr

    if XGBOOST_AVAILABLE:
        log.info("\n[4/4] XGBoost")
        xgb = XGBoostModel()
        xgb.train(X_train, y_train, X_val, y_val)
        xgb.threshold = optimizer.fit(y_val, xgb.predict_proba(X_val))
        xgb.save(); models["xgboost"] = xgb
    else:
        log.warning("[4/4] XGBoost not available — skipping")

    comparator = ModelComparator()
    comp_df = comparator.compare(models, X_test, y_test)
    comparator.plot_comparison(comp_df)
    comparator.plot_roc_curves(models, X_test, y_test)
    comparator.plot_pr_curves(models, X_test, y_test)
    comparator.plot_confusion_matrices(models, X_test, y_test)
    _plot_feature_importances(models, feature_cols)

    best = comparator.best_model_name
    log.info("=" * 60)
    log.info(f"ML TRAINING PIPELINE — COMPLETE  (best={best})")
    log.info("=" * 60)
    return models, best, comp_df


def _plot_feature_importances(models, feature_cols) -> None:
    import seaborn as sns
    tree_models = {n: m for n, m in models.items()
                   if hasattr(m, "feature_importances") and n != "isolation_forest"}
    if not tree_models: return
    n = len(tree_models)
    fig, axes = plt.subplots(1, n, figsize=(10*n, 8))
    fig.suptitle("Feature Importances", fontsize=15, fontweight="bold", color="#E0E0E0")
    fig.patch.set_facecolor("#0F1117")
    if n == 1: axes = [axes]
    for ax, (name, model) in zip(axes, tree_models.items()):
        importances = model.feature_importances(feature_cols).head(20)
        ax.set_facecolor("#1A1D27")
        importances.sort_values().plot(kind="barh", ax=ax, color="#4CAF50", edgecolor="#333")
        ax.set_title(name, fontsize=12, color="#E0E0E0")
        ax.set_xlabel("Importance", color="#E0E0E0")
        ax.tick_params(colors="#AAA", labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    path = PLOT_DIR / "feature_importances.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info(f"  Feature importances saved -> {path}")
