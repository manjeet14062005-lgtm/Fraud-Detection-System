"""database/db_manager.py — SQLite/MySQL database manager with 6 tables."""
import sqlite3, json, hashlib, secrets, uuid
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DB_CONFIG
from utils.logger import get_logger
log = get_logger(__name__)


class DatabaseManager:
    def __init__(self, db_type=None):
        self.db_type = db_type or DB_CONFIG["type"]
        self._conn: Optional[sqlite3.Connection] = None
        if self.db_type == "sqlite":
            self.db_path = DB_CONFIG["sqlite_path"]
            log.info(f"DatabaseManager using SQLite: {self.db_path}")
        else:
            raise NotImplementedError(f"DB type '{self.db_type}' not implemented. Use 'sqlite'.")

    def connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False,
                                          detect_types=sqlite3.PARSE_DECLTYPES)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def close(self):
        if self._conn: self._conn.close(); self._conn = None

    def _exec(self, sql, params=()):
        conn = self.connect()
        try:
            cur = conn.execute(sql, params); conn.commit(); return cur
        except Exception as e:
            conn.rollback(); log.error(f"DB error: {e}"); raise

    def _fetchall(self, sql, params=()) -> List[Dict]:
        cur = self.connect().execute(sql, params)
        return [dict(row) for row in cur.fetchall()]

    def _fetchone(self, sql, params=()) -> Optional[Dict]:
        cur = self.connect().execute(sql, params)
        row = cur.fetchone(); return dict(row) if row else None

    def initialize_schema(self):
        log.info("Initializing database schema ...")
        stmts = [
            """CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
                username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL, salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst', is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, last_login TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS transactions (
                id TEXT PRIMARY KEY, transaction_amount REAL, transaction_hour INTEGER,
                transaction_day INTEGER, merchant_category INTEGER,
                num_transactions_1h INTEGER, distance_from_home REAL,
                card_present INTEGER, foreign_transaction INTEGER, chip_used INTEGER,
                online_order INTEGER, customer_age INTEGER, account_age_days INTEGER,
                is_fraud INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
                transaction_id TEXT, model_name TEXT NOT NULL, fraud_score REAL NOT NULL,
                prediction INTEGER NOT NULL, threshold REAL NOT NULL, confidence REAL,
                risk_level TEXT, reasons TEXT, processing_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (transaction_id) REFERENCES transactions(id))""",
            """CREATE TABLE IF NOT EXISTS model_metrics (
                id TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
                model_name TEXT NOT NULL, precision REAL, recall REAL, f1_score REAL,
                roc_auc REAL, threshold REAL, n_samples INTEGER, metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL,
                user_id TEXT, endpoint TEXT, ip_address TEXT, payload TEXT,
                status_code INTEGER, duration_ms REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT,
                fraud_score REAL, risk_level TEXT, alert_type TEXT, message TEXT,
                sent INTEGER DEFAULT 0, acknowledged INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
        ]
        for stmt in stmts: self._exec(stmt)
        self._create_default_admin()
        log.info("Schema initialized")

    def _create_default_admin(self):
        if not self._fetchone("SELECT id FROM users WHERE username=?", ("admin",)):
            self.create_user("admin", "admin@frauddetect.com", "admin123", role="admin")
            log.info("  Default admin created (admin/admin123)")

    # ── USERS ──────────────────────────────────────────────────
    def create_user(self, username, email, password, role="analyst") -> str:
        salt     = secrets.token_hex(32)
        pwd_hash = self._hash_password(password, salt)
        user_id  = str(uuid.uuid4())[:16]
        self._exec("INSERT INTO users (id,username,email,password_hash,salt,role) VALUES (?,?,?,?,?,?)",
                   (user_id, username, email, pwd_hash, salt, role))
        log.info(f"  User created: {username} (role={role})"); return user_id

    def authenticate_user(self, username, password) -> Optional[Dict]:
        user = self._fetchone("SELECT * FROM users WHERE username=? AND is_active=1", (username,))
        if user is None: return None
        if not secrets.compare_digest(self._hash_password(password, user["salt"]), user["password_hash"]):
            return None
        self._exec("UPDATE users SET last_login=CURRENT_TIMESTAMP WHERE id=?", (user["id"],))
        return {k: v for k, v in user.items() if k not in ("password_hash","salt")}

    def get_user(self, user_id) -> Optional[Dict]:
        return self._fetchone("SELECT id,username,email,role,is_active,created_at,last_login "
                               "FROM users WHERE id=?", (user_id,))

    def list_users(self) -> List[Dict]:
        return self._fetchall("SELECT id,username,email,role,is_active,created_at FROM users")

    @staticmethod
    def _hash_password(password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode(),
                                    salt.encode(), iterations=260_000).hex()

    # ── TRANSACTIONS ───────────────────────────────────────────
    def insert_transaction(self, txn) -> str:
        txn_id = txn.get("transaction_id") or str(uuid.uuid4())[:16]
        self._exec(
            """INSERT OR IGNORE INTO transactions
               (id,transaction_amount,transaction_hour,transaction_day,merchant_category,
                num_transactions_1h,distance_from_home,card_present,foreign_transaction,
                chip_used,online_order,customer_age,account_age_days,is_fraud)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (txn_id, txn.get("transaction_amount"), txn.get("transaction_hour"),
             txn.get("transaction_day"), txn.get("merchant_category"),
             txn.get("num_transactions_1h"), txn.get("distance_from_home"),
             txn.get("card_present"), txn.get("foreign_transaction"),
             txn.get("chip_used"), txn.get("online_order"),
             txn.get("customer_age"), txn.get("account_age_days"), txn.get("is_fraud",0)))
        return txn_id

    def get_transaction(self, txn_id) -> Optional[Dict]:
        return self._fetchone("SELECT * FROM transactions WHERE id=?", (txn_id,))

    def get_recent_transactions(self, limit=100) -> List[Dict]:
        return self._fetchall("SELECT * FROM transactions ORDER BY created_at DESC LIMIT ?", (limit,))

    # ── PREDICTIONS ────────────────────────────────────────────
    def insert_prediction(self, pred) -> str:
        pred_id = str(uuid.uuid4())[:16]
        self._exec(
            """INSERT INTO predictions
               (id,transaction_id,model_name,fraud_score,prediction,threshold,
                confidence,risk_level,reasons,processing_ms)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (pred_id, pred.get("transaction_id"), pred.get("model_name"),
             pred.get("fraud_score"), int(pred.get("prediction",0)),
             pred.get("threshold"), pred.get("confidence"),
             pred.get("risk_level"), json.dumps(pred.get("reasons",[])),
             pred.get("processing_ms")))
        return pred_id

    def get_predictions(self, transaction_id=None, limit=100) -> List[Dict]:
        if transaction_id:
            return self._fetchall("SELECT * FROM predictions WHERE transaction_id=? "
                                   "ORDER BY created_at DESC", (transaction_id,))
        return self._fetchall("SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?", (limit,))

    def get_fraud_stats(self) -> Dict:
        stats = {}
        row = self._fetchone("SELECT COUNT(*) as total, SUM(prediction) as fraud_count FROM predictions")
        if row:
            stats["total_predictions"] = row["total"] or 0
            stats["total_fraud"]       = int(row["fraud_count"] or 0)
            stats["fraud_rate"]        = stats["total_fraud"] / max(stats["total_predictions"],1)
        row = self._fetchone("SELECT AVG(fraud_score) as avg_score, MAX(fraud_score) as max_score FROM predictions")
        if row:
            stats["avg_fraud_score"] = round(row["avg_score"] or 0, 4)
            stats["max_fraud_score"] = round(row["max_score"] or 0, 4)
        return stats

    # ── MODEL METRICS ──────────────────────────────────────────
    def save_model_metrics(self, metrics) -> str:
        rec_id = str(uuid.uuid4())[:16]
        self._exec(
            """INSERT INTO model_metrics
               (id,model_name,precision,recall,f1_score,roc_auc,threshold,n_samples,metadata)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (rec_id, metrics.get("model"), metrics.get("precision"), metrics.get("recall"),
             metrics.get("f1"), metrics.get("roc_auc"), metrics.get("threshold"),
             metrics.get("n_samples"), json.dumps(metrics.get("metadata",{}))))
        return rec_id

    def get_model_metrics_history(self, model_name=None) -> List[Dict]:
        if model_name:
            return self._fetchall("SELECT * FROM model_metrics WHERE model_name=? "
                                   "ORDER BY created_at DESC", (model_name,))
        return self._fetchall("SELECT * FROM model_metrics ORDER BY created_at DESC LIMIT 50")

    # ── AUDIT LOG ──────────────────────────────────────────────
    def log_event(self, event_type, user_id=None, endpoint=None, ip_address=None,
                  payload=None, status_code=None, duration_ms=None):
        self._exec(
            """INSERT INTO audit_log
               (event_type,user_id,endpoint,ip_address,payload,status_code,duration_ms)
               VALUES (?,?,?,?,?,?,?)""",
            (event_type, user_id, endpoint, ip_address,
             json.dumps(payload) if payload else None, status_code, duration_ms))

    def get_audit_log(self, limit=200) -> List[Dict]:
        return self._fetchall("SELECT * FROM audit_log ORDER BY created_at DESC LIMIT ?", (limit,))

    # ── ALERTS ─────────────────────────────────────────────────
    def create_alert(self, transaction_id, fraud_score, risk_level, message,
                     alert_type="fraud_detected") -> int:
        cur = self._exec(
            "INSERT INTO alerts (transaction_id,fraud_score,risk_level,alert_type,message) "
            "VALUES (?,?,?,?,?)", (transaction_id, fraud_score, risk_level, alert_type, message))
        return cur.lastrowid

    def get_pending_alerts(self) -> List[Dict]:
        return self._fetchall("SELECT * FROM alerts WHERE sent=0 ORDER BY created_at ASC")

    def mark_alert_sent(self, alert_id):
        self._exec("UPDATE alerts SET sent=1 WHERE id=?", (alert_id,))

    def acknowledge_alert(self, alert_id):
        self._exec("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))

    def get_recent_alerts(self, limit=50) -> List[Dict]:
        return self._fetchall("SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,))


_db_instance: Optional[DatabaseManager] = None

def get_db() -> DatabaseManager:
    global _db_instance
    if _db_instance is None:
        _db_instance = DatabaseManager()
        _db_instance.initialize_schema()
    return _db_instance


if __name__ == "__main__":
    db = get_db()
    print("Database initialized"); print("Users:", db.list_users())
