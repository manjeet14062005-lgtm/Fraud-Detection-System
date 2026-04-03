"""
models/explainability.py — XAI: SHAP, LIME-style local explainer, fraud reasons.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings; warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import OUTPUT_DIR
from utils.logger import get_logger
log = get_logger(__name__)
XAI_DIR = OUTPUT_DIR / "explanations"
XAI_DIR.mkdir(parents=True, exist_ok=True)

try:
    import shap; SHAP_AVAILABLE = True; log.info("SHAP library available")
except ImportError:
    SHAP_AVAILABLE = False; log.warning("SHAP not installed.")


class GlobalExplainer:
    def __init__(self, model, feature_names):
        self.model = model; self.feature_names = feature_names; self.importances = None

    def compute(self, X, y, n_rep=10):
        if hasattr(self.model, "feature_importances"):
            try:
                self.importances = self.model.feature_importances(self.feature_names)
                log.info("  Using model-native feature importances"); return self.importances
            except Exception: pass
        log.info(f"  Computing permutation importance (n_rep={n_rep}) ...")
        base_score = self._score(X, y)
        vals = []
        for i in range(len(self.feature_names)):
            scores = []
            for _ in range(n_rep):
                Xp = X.copy(); np.random.shuffle(Xp[:, i])
                scores.append(self._score(Xp, y))
            vals.append(base_score - np.mean(scores))
        self.importances = pd.Series(vals, index=self.feature_names).sort_values(ascending=False)
        return self.importances

    def _score(self, X, y):
        from sklearn.metrics import roc_auc_score
        try: return roc_auc_score(y, self.model.predict_proba(X))
        except Exception: return 0.0

    def plot(self, top_n=20, title="Global Feature Importance"):
        if self.importances is None: return None
        top = self.importances.head(top_n).sort_values()
        colors = ["#F44336" if v > 0 else "#90A4AE" for v in top.values]
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        bars = ax.barh(top.index, top.values, color=colors, edgecolor="#333")
        ax.axvline(0, color="white", lw=0.8)
        ax.set_title(title, fontsize=13, fontweight="bold", color="#E0E0E0")
        ax.set_xlabel("Importance (ROC-AUC drop)", color="#E0E0E0")
        ax.tick_params(colors="#AAA", labelsize=9); ax.spines[["top","right"]].set_visible(False)
        for bar, val in zip(bars, top.values):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", ha="left", fontsize=8, color="#E0E0E0")
        plt.tight_layout()
        model_name = getattr(self.model, "name", "model")
        path = XAI_DIR / f"global_importance_{model_name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  Global importance plot saved -> {path}"); return path


class LocalExplainer:
    def __init__(self, model, feature_names, n_samples=1000, sigma=0.1):
        self.model = model; self.feature_names = feature_names
        self.n_samples = n_samples; self.sigma = sigma

    def explain(self, x):
        from sklearn.linear_model import Ridge
        x = x.flatten()
        noise = np.random.normal(0, self.sigma, size=(self.n_samples, len(x)))
        X_pert = x + noise
        y_pert = self.model.predict_proba(X_pert)
        distances = np.sqrt(np.sum(noise ** 2, axis=1))
        weights   = np.exp(-distances / (2 * self.sigma ** 2))
        lm = Ridge(alpha=1.0); lm.fit(X_pert, y_pert, sample_weight=weights)
        return pd.Series(lm.coef_, index=self.feature_names).sort_values(key=abs, ascending=False)

    def plot_explanation(self, x, fraud_prob, sample_id="sample", top_n=10):
        contribs = self.explain(x).head(top_n).sort_values()
        colors = ["#F44336" if v > 0 else "#4CAF50" for v in contribs.values]
        fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.5)))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        ax.barh(contribs.index, contribs.values, color=colors, edgecolor="#333")
        ax.axvline(0, color="white", lw=1)
        verdict = "FRAUD" if fraud_prob >= 0.5 else "LEGITIMATE"
        color   = "#F44336" if fraud_prob >= 0.5 else "#4CAF50"
        ax.set_title(f"Local Explanation — {sample_id}\nFraud Prob: {fraud_prob:.1%}  {verdict}",
                     fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("Feature Contribution", color="#E0E0E0")
        ax.tick_params(colors="#AAA", labelsize=9); ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        path = XAI_DIR / f"local_explanation_{sample_id}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); return path, contribs


class ShapExplainer:
    def __init__(self, model, feature_names):
        self.model = model; self.feature_names = feature_names
        self.explainer = None; self.shap_values = None

    def fit(self, X_background):
        if not SHAP_AVAILABLE: return
        raw = getattr(self.model, "model", None)
        if raw is None: return
        model_type = type(raw).__name__
        try:
            if "XGB" in model_type or "Forest" in model_type:
                self.explainer = shap.TreeExplainer(raw)
            else:
                bg = shap.sample(X_background, min(100, len(X_background)))
                self.explainer = shap.KernelExplainer(self.model.predict_proba, bg)
            log.info(f"  SHAP explainer initialised ({model_type})")
        except Exception as e:
            log.warning(f"  SHAP init failed: {e}")

    def compute(self, X, max_samples=500):
        if not SHAP_AVAILABLE or self.explainer is None: return None
        try:
            vals = self.explainer.shap_values(X[:max_samples])
            self.shap_values = vals[1] if isinstance(vals, list) else vals
            return self.shap_values
        except Exception as e:
            log.warning(f"  SHAP compute failed: {e}"); return None

    def plot_summary(self, X):
        if not SHAP_AVAILABLE or self.shap_values is None: return None
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(self.shap_values, X[:len(self.shap_values)],
                          feature_names=self.feature_names, show=False, plot_type="bar")
        path = XAI_DIR / "shap_summary.png"
        plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
        log.info(f"  SHAP summary saved -> {path}"); return path


FRAUD_RULES = [
    {"feature": "night_transaction",    "threshold": 0.5, "weight": 3,
     "reason": "Transaction at high-risk hours (late night/early morning)"},
    {"feature": "high_velocity",        "threshold": 0.5, "weight": 3,
     "reason": "Unusually high number of transactions in a short window"},
    {"feature": "foreign_no_chip",      "threshold": 0.5, "weight": 3,
     "reason": "Foreign transaction without chip verification"},
    {"feature": "no_card_present",      "threshold": 0.5, "weight": 3,
     "reason": "Card not physically present during transaction"},
    {"feature": "many_declines",        "threshold": 0.5, "weight": 3,
     "reason": "Multiple recent transaction declines on this account"},
    {"feature": "foreign_transaction",  "threshold": 0.5, "weight": 2,
     "reason": "Transaction from a foreign location"},
    {"feature": "high_distance",        "threshold": 0.5, "weight": 2,
     "reason": "Transaction far from customer's home location"},
    {"feature": "amount_above_avg",     "threshold": 0.5, "weight": 2,
     "reason": "Transaction amount significantly above customer average"},
    {"feature": "new_account",          "threshold": 0.5, "weight": 2,
     "reason": "Account is relatively new (less than 90 days old)"},
    {"feature": "suspicious_merchant",  "threshold": 0.5, "weight": 1,
     "reason": "Merchant category associated with elevated fraud risk"},
    {"feature": "amount_zscore",        "threshold": 2.0, "weight": 2,
     "reason": "Transaction amount is a statistical outlier"},
    {"feature": "risk_score",           "threshold": 6.0, "weight": 2,
     "reason": "High composite risk score from multiple risk factors"},
]


def generate_fraud_reasons(transaction: pd.Series, fraud_prob: float) -> Dict:
    reasons = []
    for rule in FRAUD_RULES:
        feat = rule["feature"]
        if feat not in transaction.index: continue
        val = transaction[feat]
        if pd.isna(val): continue
        if val >= rule["threshold"]:
            reasons.append({"reason": rule["reason"], "feature": feat,
                            "value": float(val), "weight": rule["weight"]})
    reasons.sort(key=lambda r: r["weight"], reverse=True)
    if fraud_prob >= 0.85:   risk_level, risk_color = "CRITICAL", "#F44336"
    elif fraud_prob >= 0.65: risk_level, risk_color = "HIGH",     "#FF9800"
    elif fraud_prob >= 0.45: risk_level, risk_color = "MEDIUM",   "#FFC107"
    else:                    risk_level, risk_color = "LOW",       "#4CAF50"
    verdict = "FRAUD" if fraud_prob >= 0.5 else "LEGITIMATE"
    top3 = reasons[:3]
    if not top3:
        summary = (f"Transaction flagged as {verdict} ({fraud_prob:.0%} confidence) "
                   f"based on statistical anomaly patterns.")
    else:
        phrases = "; ".join(r["reason"].lower() for r in top3[:2])
        summary = (f"Transaction {verdict} ({fraud_prob:.0%} confidence). "
                   f"Key factors: {phrases}.")
    return {"verdict": verdict, "confidence": round(fraud_prob * 100, 1),
            "risk_level": risk_level, "risk_color": risk_color,
            "risk_points": sum(r["weight"] for r in reasons),
            "reasons": reasons[:5], "reason_count": len(reasons), "summary": summary}


def run_xai_pipeline(model, X_train, X_test, y_test, feature_names, n_local=5):
    log.info("=" * 60); log.info("XAI PIPELINE — START"); log.info("=" * 60)
    results = {}

    log.info("[1/3] Global feature importance ...")
    ge = GlobalExplainer(model, feature_names)
    imp = ge.compute(X_test, y_test)
    results["global_importances"] = imp.to_dict()
    results["global_plot"] = str(ge.plot())

    log.info("[2/3] SHAP ...")
    se = ShapExplainer(model, feature_names); se.fit(X_train)
    sv = se.compute(X_test)
    if sv is not None:
        results["shap_plot"] = str(se.plot_summary(X_test))

    log.info(f"[3/3] Local explanations for {n_local} samples ...")
    le = LocalExplainer(model, feature_names)
    fraud_idx = np.where(y_test == 1)[0][:n_local]
    local_results = []
    for idx in fraud_idx:
        x    = X_test[idx:idx+1]
        prob = float(model.predict_proba(x)[0])
        path, contribs = le.plot_explanation(x[0], prob, sample_id=f"fraud_{idx}")
        local_results.append({"index": int(idx), "fraud_prob": round(prob, 4),
                              "plot": str(path), "top_features": contribs.head(5).to_dict()})
    results["local_explanations"] = local_results
    log.info("XAI PIPELINE — COMPLETE")
    return results
