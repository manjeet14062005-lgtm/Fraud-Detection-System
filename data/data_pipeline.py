"""
data/data_pipeline.py  —  Stage 1 of the fraud detection pipeline.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_CONFIG, DATA_DIR, RAW_FEATURES
from utils.logger import get_logger
log = get_logger(__name__)

def simulate_transactions(
    n_legit: int = DATA_CONFIG["n_legitimate"],
    n_fraud: int = DATA_CONFIG["n_fraud"],
    seed: int    = DATA_CONFIG["random_seed"],
) -> pd.DataFrame:
    log.info(f"Simulating {n_legit:,} legitimate + {n_fraud:,} fraudulent transactions ...")
    rng = np.random.default_rng(seed)
    legit = {
        "transaction_amount"    : rng.exponential(scale=85, size=n_legit).clip(1, 5_000),
        "transaction_hour"      : rng.normal(13, 4, n_legit).clip(0, 23).astype(int),
        "transaction_day"       : rng.integers(0, 7, n_legit),
        "transaction_month"     : rng.integers(1, 13, n_legit),
        "merchant_category"     : rng.integers(1, 20, n_legit),
        "num_transactions_1h"   : rng.poisson(2, n_legit),
        "distance_from_home"    : rng.exponential(20, n_legit).clip(0, 2_000),
        "card_present"          : rng.choice([0, 1], p=[0.08, 0.92], size=n_legit),
        "foreign_transaction"   : rng.choice([0, 1], p=[0.94, 0.06], size=n_legit),
        "chip_used"             : rng.choice([0, 1], p=[0.10, 0.90], size=n_legit),
        "online_order"          : rng.choice([0, 1], p=[0.70, 0.30], size=n_legit),
        "customer_age"          : rng.integers(18, 80, n_legit),
        "account_age_days"      : rng.integers(30, 3_650, n_legit),
        "avg_transaction_amount": rng.normal(90, 30, n_legit).clip(5, 500),
        "num_declined_last_24h" : rng.poisson(0.1, n_legit),
        "is_fraud"              : np.zeros(n_legit, dtype=int),
    }
    fraud = {
        "transaction_amount"    : rng.exponential(scale=350, size=n_fraud).clip(1, 10_000),
        "transaction_hour"      : rng.choice(list(range(0, 5)) + list(range(22, 24)), size=n_fraud),
        "transaction_day"       : rng.integers(0, 7, n_fraud),
        "transaction_month"     : rng.integers(1, 13, n_fraud),
        "merchant_category"     : rng.choice([1, 2, 3, 14, 15], size=n_fraud),
        "num_transactions_1h"   : rng.poisson(8, n_fraud),
        "distance_from_home"    : rng.exponential(250, n_fraud).clip(0, 5_000),
        "card_present"          : rng.choice([0, 1], p=[0.65, 0.35], size=n_fraud),
        "foreign_transaction"   : rng.choice([0, 1], p=[0.35, 0.65], size=n_fraud),
        "chip_used"             : rng.choice([0, 1], p=[0.60, 0.40], size=n_fraud),
        "online_order"          : rng.choice([0, 1], p=[0.25, 0.75], size=n_fraud),
        "customer_age"          : rng.integers(18, 80, n_fraud),
        "account_age_days"      : rng.integers(1, 365, n_fraud),
        "avg_transaction_amount": rng.normal(90, 30, n_fraud).clip(5, 500),
        "num_declined_last_24h" : rng.poisson(3, n_fraud),
        "is_fraud"              : np.ones(n_fraud, dtype=int),
    }
    df = pd.concat(
        [pd.DataFrame(legit), pd.DataFrame(fraud)], ignore_index=True
    ).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TXN{str(i).zfill(8)}" for i in range(len(df))])
    log.info(f"Dataset shape: {df.shape}  |  Fraud rate: {df['is_fraud'].mean():.2%}")
    return df

def ingest_file(path: str) -> pd.DataFrame:
    p = Path(path)
    log.info(f"Ingesting file: {p}")
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    if p.suffix == ".csv":
        df = pd.read_csv(p)
    elif p.suffix in (".parquet", ".pq"):
        df = pd.read_parquet(p)
    else:
        raise ValueError(f"Unsupported file format: {p.suffix}")
    _validate_schema(df)
    log.info(f"Ingested {len(df):,} rows from {p.name}")
    return df

def _validate_schema(df: pd.DataFrame) -> None:
    required = set(RAW_FEATURES + ["is_fraud"])
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

def assess_quality(df: pd.DataFrame) -> dict:
    log.info("Running data quality assessment ...")
    report = {
        "shape"        : df.shape,
        "dtypes"       : df.dtypes.astype(str).to_dict(),
        "missing"      : df.isnull().sum().to_dict(),
        "missing_pct"  : (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicates"   : int(df.duplicated().sum()),
        "class_balance": df["is_fraud"].value_counts(normalize=True).round(4).to_dict(),
        "numeric_stats": df.describe().round(3).to_dict(),
    }
    missing_cols = [c for c, v in report["missing"].items() if v > 0]
    if missing_cols:
        log.warning(f"Columns with missing values: {missing_cols}")
    if report["duplicates"] > 0:
        log.warning(f"Found {report['duplicates']} duplicate rows")
    log.info(f"Quality check complete — {df.shape[0]:,} rows, "
             f"{report['duplicates']} duplicates, "
             f"fraud rate {report['class_balance'].get(1, 0):.2%}")
    return report

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Cleaning dataset ...")
    df = df.copy()
    before = len(df)
    df.drop_duplicates(inplace=True)
    log.info(f"  Removed {before - len(df)} duplicates")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    cap = df["transaction_amount"].quantile(0.999)
    df["transaction_amount"] = df["transaction_amount"].clip(upper=cap)
    log.info("Cleaning complete")
    return df

def split_data(
    df       : pd.DataFrame,
    test_size: float = DATA_CONFIG["test_size"],
    val_size : float = DATA_CONFIG["val_size"],
    seed     : int   = DATA_CONFIG["random_seed"],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log.info(f"Splitting data — test={test_size:.0%}  val={val_size:.0%} ...")
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["is_fraud"]
    )
    train, val = train_test_split(
        train_val, test_size=val_size, random_state=seed, stratify=train_val["is_fraud"]
    )
    for name, subset in [("Train", train), ("Val", val), ("Test", test)]:
        log.info(f"  {name:5}: {len(subset):6,} rows  |  fraud {subset['is_fraud'].mean():.2%}")
    return train, val, test

def save_splits(train, val, test, prefix=""):
    tag = f"{prefix}_" if prefix else ""
    for name, subset in [("train", train), ("val", val), ("test", test)]:
        path = DATA_DIR / f"{tag}{name}.parquet"
        subset.to_parquet(path, index=False)
        log.info(f"  Saved {name} → {path}")

def load_splits(prefix=""):
    tag = f"{prefix}_" if prefix else ""
    sets = []
    for name in ["train", "val", "test"]:
        path = DATA_DIR / f"{tag}{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        sets.append(pd.read_parquet(path))
        log.info(f"  Loaded {name} ← {path}")
    return tuple(sets)

def build_pipeline(external_path: Optional[str] = None):
    log.info("=" * 60)
    log.info("DATA PIPELINE — START")
    log.info("=" * 60)
    if external_path:
        df = ingest_file(external_path)
    else:
        df = simulate_transactions()
    assess_quality(df)
    df = clean_data(df)
    train, val, test = split_data(df)
    save_splits(train, val, test)
    full_path = DATA_DIR / "transactions_full.parquet"
    df.to_parquet(full_path, index=False)
    log.info(f"Full dataset saved → {full_path}")
    log.info("DATA PIPELINE — COMPLETE")
    return train, val, test

if __name__ == "__main__":
    train, val, test = build_pipeline()
    print(f"\nTrain: {train.shape}  Val: {val.shape}  Test: {test.shape}")
