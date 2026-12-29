"""Phase 1 verification tests for data pipeline, SQLite, ML models, calibration, and SHAP."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DB_PATH = ROOT_DIR / "data" / "finiq.db"


def test_sample_size_and_fraud_rate() -> None:
    meta = json.loads((PROCESSED_DIR / "feature_metadata.json").read_text())
    assert meta["sample_size"] == 50_000
    assert 0.025 <= meta["overall_fraud_rate"] <= 0.045
    assert meta["splits"]["train"]["max_dt"] <= meta["splits"]["val"]["min_dt"]
    assert meta["splits"]["val"]["max_dt"] <= meta["splits"]["test"]["min_dt"]


def test_zero_split_overlap() -> None:
    train_ids = set(pd.read_csv(PROCESSED_DIR / "ids_train.csv")["TransactionID"])
    val_ids = set(pd.read_csv(PROCESSED_DIR / "ids_val.csv")["TransactionID"])
    test_ids = set(pd.read_csv(PROCESSED_DIR / "ids_test.csv")["TransactionID"])
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0


def test_all_four_models_metrics_valid() -> None:
    metrics = json.loads((PROCESSED_DIR / "phase1_metrics.json").read_text())
    expected = {"logistic_regression", "random_forest", "lightgbm", "pytorch_mlp"}
    assert expected.issubset(metrics.keys())
    for name in expected:
        m = metrics[name]
        for key in ("pr_auc", "roc_auc", "precision", "recall", "fpr", "brier_score", "calibrated_brier_score"):
            assert 0.0 <= m[key] <= 1.0, f"{name}.{key} out of range: {m[key]}"


def test_sqlite_tables_populated() -> None:
    assert DB_PATH.exists()
    with sqlite3.connect(DB_PATH) as conn:
        txn_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        pred_count = conn.execute("SELECT COUNT(*) FROM model_predictions").fetchone()[0]
        shap_count = conn.execute("SELECT COUNT(*) FROM shap_explanations").fetchone()[0]
        metric_count = conn.execute("SELECT COUNT(*) FROM model_metrics").fetchone()[0]

    assert txn_count == 50_000
    assert pred_count >= 200_000  # 50k * >=4 models (Phase 1 + Phase 2)
    assert shap_count > 0
    assert metric_count >= 4


def test_calibration_bounds_and_shap_lookup() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        min_cal, max_cal = conn.execute(
            "SELECT MIN(calibrated_score), MAX(calibrated_score) FROM model_predictions"
        ).fetchone()
        assert 0.0 <= min_cal <= 1.0
        assert 0.0 <= max_cal <= 1.0

        sample_txn = conn.execute(
            """
            SELECT TransactionID FROM shap_explanations
            ORDER BY ABS(shap_value) DESC LIMIT 1
            """
        ).fetchone()[0]
        rows = conn.execute(
            """
            SELECT feature_name, shap_value FROM shap_explanations
            WHERE TransactionID = ? ORDER BY rank
            """,
            (sample_txn,),
        ).fetchall()
        assert len(rows) == 8
