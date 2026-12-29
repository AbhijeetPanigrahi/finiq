"""Phase 1: Create and populate SQLite database (`data/finiq.db`) with transactions,
entities, prediction tables, SHAP cache, and model metrics.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DB_PATH = ROOT_DIR / "data" / "finiq.db"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    TransactionID INTEGER PRIMARY KEY,
    TransactionDT INTEGER NOT NULL,
    TransactionAmt REAL NOT NULL,
    isFraud INTEGER NOT NULL,
    split TEXT NOT NULL,
    ProductCD TEXT,
    card1 REAL,
    card2 REAL,
    card3 REAL,
    card4 TEXT,
    card5 REAL,
    card6 TEXT,
    card_key TEXT,
    addr1 REAL,
    addr2 REAL,
    P_emaildomain TEXT,
    R_emaildomain TEXT,
    DeviceType TEXT,
    DeviceInfo TEXT,
    has_identity INTEGER,
    review_status TEXT DEFAULT 'Unreviewed'
);

CREATE INDEX IF NOT EXISTS idx_txn_split ON transactions(split);
CREATE INDEX IF NOT EXISTS idx_txn_card_key ON transactions(card_key);
CREATE INDEX IF NOT EXISTS idx_txn_device ON transactions(DeviceInfo);
CREATE INDEX IF NOT EXISTS idx_txn_email ON transactions(P_emaildomain);
CREATE INDEX IF NOT EXISTS idx_txn_dt ON transactions(TransactionDT);

CREATE TABLE IF NOT EXISTS model_predictions (
    TransactionID INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    raw_score REAL NOT NULL,
    calibrated_score REAL,
    risk_tier TEXT,
    split TEXT NOT NULL,
    PRIMARY KEY (TransactionID, model_name),
    FOREIGN KEY (TransactionID) REFERENCES transactions(TransactionID)
);

CREATE INDEX IF NOT EXISTS idx_pred_model_score
    ON model_predictions(model_name, calibrated_score DESC);

CREATE TABLE IF NOT EXISTS shap_explanations (
    TransactionID INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    feature_value REAL,
    shap_value REAL NOT NULL,
    rank INTEGER NOT NULL,
    PRIMARY KEY (TransactionID, model_name, rank),
    FOREIGN KEY (TransactionID) REFERENCES transactions(TransactionID)
);

CREATE INDEX IF NOT EXISTS idx_shap_txn
    ON shap_explanations(TransactionID, model_name);

CREATE TABLE IF NOT EXISTS model_metrics (
    model_name TEXT PRIMARY KEY,
    pr_auc REAL,
    roc_auc REAL,
    precision REAL,
    recall REAL,
    f1 REAL,
    fpr REAL,
    brier_score REAL,
    calibrated_brier_score REAL,
    threshold REAL,
    train_seconds REAL
);
"""


def main() -> None:
    sample_path = PROCESSED_DIR / "sample_transactions.parquet"
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Missing {sample_path}. Run src/data/prepare_data.py first."
        )

    df = pd.read_parquet(sample_path)
    df["review_status"] = "Unreviewed"

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute("DELETE FROM transactions")
        df.to_sql("transactions", conn, if_exists="append", index=False)
        count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        fraud_rate = conn.execute("SELECT AVG(isFraud) FROM transactions").fetchone()[0]

    print(f"Built SQLite DB at {DB_PATH}")
    print(f"Loaded {count:,} rows (fraud rate: {fraud_rate:.4%})")


if __name__ == "__main__":
    main()
