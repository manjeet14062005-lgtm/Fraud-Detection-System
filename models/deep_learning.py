"""
models/deep_learning.py — Autoencoder anomaly detection.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
import joblib, warnings
warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import MODEL_CONFIG, MODEL_DIR, OUTPUT_DIR
from utils.logger import get_logger
log = get_logger(__name__)
PLOT_DIR = OUTPUT_DIR / "models"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks, regularizers
    TF_AVAILABLE = True
    tf.get_logger().setLevel("ERROR")
    import os; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    log.info(f"TensorFlow {tf.__version__} available")
except ImportError:
    TF_AVAILABLE = False
    log.warning("TensorFlow not installed — deep learning models unavailable.")


class AutoencoderModel:
    name = "autoencoder"

    def __init__(self, input_dim: int):
        self.input_dim      = input_dim
        self.cfg            = MODEL_CONFIG["autoencoder"]
        self.model          = None
        self.threshold      = 0.5
        self.trained        = False
        self.history        = None
        self._mse_threshold = None
        self._mse_scaler    = (0.0, 1.0)
        if TF_AVAILABLE:
            self.model = self._build_model()
            log.info(f"AutoencoderModel created  input_dim={input_dim}")

    def _build_model(self):
        dims = self.cfg["encoding_dims"]
        dr   = self.cfg["dropout_rate"]
        lr   = self.cfg["learning_rate"]
        inp  = keras.Input(shape=(self.input_dim,), name="input")
        x = inp
        for i, dim in enumerate(dims):
            x = layers.Dense(dim, activation="relu",
                             kernel_regularizer=regularizers.l2(1e-4),
                             name=f"encoder_{i}")(x)
            x = layers.BatchNormalization(name=f"bn_enc_{i}")(x)
            if i < len(dims) - 1:
                x = layers.Dropout(dr, name=f"drop_enc_{i}")(x)
        for i, dim in enumerate(reversed(dims[:-1])):
            x = layers.Dense(dim, activation="relu", name=f"decoder_{i}")(x)
            x = layers.BatchNormalization(name=f"bn_dec_{i}")(x)
            x = layers.Dropout(dr, name=f"drop_dec_{i}")(x)
        out   = layers.Dense(self.input_dim, activation="linear", name="output")(x)
        model = keras.Model(inputs=inp, outputs=out, name="autoencoder")
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse")
        return model

    def train(self, X_train, y_train, X_val=None, y_val=None) -> None:
        if not TF_AVAILABLE or self.model is None:
            log.error("TensorFlow not available — skipping autoencoder training"); return
        legit_mask = y_train == 0
        X_legit    = X_train[legit_mask]
        log.info(f"  Training Autoencoder on {X_legit.shape[0]:,} legitimate samples ...")
        monitor = "val_loss" if X_val is not None else "loss"
        cbs = [
            callbacks.EarlyStopping(monitor=monitor, patience=self.cfg["patience"],
                                    restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=5,
                                        min_lr=1e-6, verbose=0),
        ]
        val_data = None
        if X_val is not None and y_val is not None:
            val_data = (X_val[y_val == 0], X_val[y_val == 0])
        self.history = self.model.fit(
            X_legit, X_legit, epochs=self.cfg["epochs"],
            batch_size=self.cfg["batch_size"], validation_data=val_data,
            callbacks=cbs, verbose=0)
        self.trained = True
        log.info(f"  Autoencoder trained  final_loss={self.history.history['loss'][-1]:.6f}")
        self._fit_mse_threshold(X_train, y_train)

    def _fit_mse_threshold(self, X_train, y_train):
        mse = self._reconstruction_error(X_train)
        self._mse_scaler = (float(mse.min()), float(mse.max()))
        self._mse_threshold = float(np.percentile(mse[y_train == 0], 95))
        low, high = self._mse_scaler
        self.threshold = float((self._mse_threshold - low) / (high - low + 1e-9))
        log.info(f"  MSE threshold (95th pctile): {self._mse_threshold:.6f}")

    def _reconstruction_error(self, X):
        X_pred = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - X_pred), axis=1)

    def predict_proba(self, X):
        if not self.trained or self.model is None:
            return np.zeros(len(X))
        mse = self._reconstruction_error(X)
        low, high = self._mse_scaler
        return np.clip((mse - low) / (high - low + 1e-9), 0, 1)

    def predict(self, X, threshold=None):
        t = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X) >= t).astype(int)

    def evaluate(self, X_test, y_test):
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
        y_prob = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        return {"model": self.name, "threshold": self.threshold,
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall"   : recall_score(y_test, y_pred, zero_division=0),
                "f1"       : f1_score(y_test, y_pred, zero_division=0),
                "roc_auc"  : roc_auc_score(y_test, y_prob),
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()}

    def save(self):
        keras_path = MODEL_DIR / "autoencoder_keras"
        meta_path  = MODEL_DIR / "autoencoder_meta.joblib"
        if self.model: self.model.save(str(keras_path))
        joblib.dump({"threshold": self.threshold, "trained": self.trained,
                     "input_dim": self.input_dim, "_mse_threshold": self._mse_threshold,
                     "_mse_scaler": self._mse_scaler, "cfg": self.cfg}, meta_path)
        log.info(f"  Autoencoder saved -> {keras_path}")
        return keras_path

    @classmethod
    def load(cls, input_dim: int):
        meta_path = MODEL_DIR / "autoencoder_meta.joblib"
        if not meta_path.exists():
            raise FileNotFoundError(f"Autoencoder metadata not found: {meta_path}")
        meta = joblib.load(meta_path)
        obj  = cls(input_dim=meta["input_dim"])
        keras_path = MODEL_DIR / "autoencoder_keras"
        if TF_AVAILABLE and keras_path.exists():
            obj.model = keras.models.load_model(str(keras_path))
        obj.threshold = meta["threshold"]; obj.trained = meta["trained"]
        obj._mse_threshold = meta["_mse_threshold"]; obj._mse_scaler = meta["_mse_scaler"]
        return obj

    def plot_training_history(self):
        if self.history is None: return
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor("#0F1117"); ax.set_facecolor("#1A1D27")
        ax.plot(self.history.history["loss"], color="#4CAF50", lw=2, label="Train Loss")
        if "val_loss" in self.history.history:
            ax.plot(self.history.history["val_loss"], color="#FF9800", lw=2,
                    linestyle="--", label="Val Loss")
        ax.set_xlabel("Epoch", color="#E0E0E0"); ax.set_ylabel("MSE Loss", color="#E0E0E0")
        ax.set_title("Autoencoder Training History", fontsize=13, fontweight="bold", color="#E0E0E0")
        ax.legend(facecolor="#1A1D27", labelcolor="#E0E0E0"); ax.tick_params(colors="#AAA")
        ax.spines[["top","right"]].set_visible(False)
        path = PLOT_DIR / "autoencoder_training.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  Training history plot saved -> {path}")

    def plot_reconstruction_error(self, X, y_true):
        if not self.trained: return
        mse = self._reconstruction_error(X)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Autoencoder Reconstruction Error", fontsize=14, fontweight="bold", color="#E0E0E0")
        fig.patch.set_facecolor("#0F1117")
        palette = {0: "#2196F3", 1: "#F44336"}
        ax = axes[0]; ax.set_facecolor("#1A1D27")
        for cls, lbl in [(0,"Legitimate"),(1,"Fraud")]:
            ax.hist(mse[y_true==cls], bins=60, alpha=0.65, color=palette[cls], label=lbl, density=True)
        ax.axvline(self._mse_threshold, color="yellow", linestyle="--", lw=2, label="Threshold")
        ax.set_xlabel("Reconstruction MSE", color="#E0E0E0"); ax.set_ylabel("Density", color="#E0E0E0")
        ax.legend(labelcolor="#E0E0E0", facecolor="#1A1D27"); ax.tick_params(colors="#AAA")
        ax.spines[["top","right"]].set_visible(False)
        ax = axes[1]; ax.set_facecolor("#1A1D27")
        bp = ax.boxplot([mse[y_true==0], mse[y_true==1]], labels=["Legitimate","Fraud"],
                        patch_artist=True, notch=True, medianprops={"color":"yellow","linewidth":2})
        for patch, col in zip(bp["boxes"], [palette[0], palette[1]]):
            patch.set_facecolor(col); patch.set_alpha(0.7)
        ax.set_ylabel("MSE", color="#E0E0E0"); ax.tick_params(colors="#AAA")
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        path = PLOT_DIR / "autoencoder_reconstruction_error.png"
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig); log.info(f"  Reconstruction error plot saved -> {path}")


def train_autoencoder(X_train, X_val, X_test, y_train, y_val, y_test):
    if not TF_AVAILABLE:
        log.warning("TensorFlow not available — skipping deep learning step"); return None
    log.info("=" * 60); log.info("DEEP LEARNING PIPELINE — Autoencoder"); log.info("=" * 60)
    ae = AutoencoderModel(input_dim=X_train.shape[1])
    ae.train(X_train, y_train, X_val, y_val)
    ae.plot_training_history()
    ae.plot_reconstruction_error(X_test, y_test)
    metrics = ae.evaluate(X_test, y_test)
    log.info(f"  Autoencoder Results: Precision={metrics['precision']:.4f} "
             f"Recall={metrics['recall']:.4f} F1={metrics['f1']:.4f} AUC={metrics['roc_auc']:.4f}")
    ae.save()
    log.info("DEEP LEARNING PIPELINE — COMPLETE")
    return ae
