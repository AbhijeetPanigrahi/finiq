"""Phase 1: Apply probability calibration (Platt vs. Isotonic) to the best tabular
model, update SQLite predictions/metrics, and cache top SHAP contributors per transaction.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = ROOT_DIR / "data" / "finiq.db"
MLRUNS_DIR = ROOT_DIR / "mlruns"

TOP_K_SHAP = 8
MAX_SHAP_TXNS = 2000


def _assign_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def _fit_best_calibrator(y_val: np.ndarray, val_probs: np.ndarray):
    eps = 1e-6
    p_clip = np.clip(val_probs, eps, 1 - eps)
    val_logits = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)

    platt = LogisticRegression(C=1.0, max_iter=500)
    platt.fit(val_logits, y_val)
    platt_val = platt.predict_proba(val_logits)[:, 1]
    platt_brier = brier_score_loss(y_val, platt_val)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(val_probs, y_val)
    iso_val = iso.predict(val_probs)
    iso_brier = brier_score_loss(y_val, iso_val)

    if iso_brier <= platt_brier:
        return "isotonic", iso, float(iso_brier), float(platt_brier)
    return "platt", platt, float(platt_brier), float(iso_brier)


def _apply_calibrator(method: str, calibrator, probs: np.ndarray) -> np.ndarray:
    if method == "isotonic":
        return np.clip(calibrator.predict(probs), 0.0, 1.0)
    eps = 1e-6
    p_clip = np.clip(probs, eps, 1 - eps)
    logits = np.log(p_clip / (1 - p_clip)).reshape(-1, 1)
    return np.clip(calibrator.predict_proba(logits)[:, 1], 0.0, 1.0)


def main() -> None:
    metrics_path = PROCESSED_DIR / "phase1_metrics.json"
    preds_path = PROCESSED_DIR / "predictions_raw.parquet"
    if not metrics_path.exists() or not preds_path.exists():
        raise FileNotFoundError("Run src/models/train_tabular.py first.")

    all_metrics = json.loads(metrics_path.read_text())
    preds = pd.read_parquet(preds_path)

    best_model_name = max(all_metrics.items(), key=lambda kv: kv[1]["pr_auc"])[0]
    print(f"Best tabular model by PR-AUC: {best_model_name}")

    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv")["isFraud"].to_numpy()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["isFraud"].to_numpy()

    # Calibrate each model on validation split
    cal_reports: dict[str, dict] = {}
    calibrated_rows = []
    for model_name, grp in preds.groupby("model_name"):
        val_p = grp.loc[grp["split"] == "val", "raw_score"].to_numpy()
        test_p = grp.loc[grp["split"] == "test", "raw_score"].to_numpy()

        method, calibrator, chosen_val_brier, alt_val_brier = _fit_best_calibrator(y_val, val_p)
        cal_all = _apply_calibrator(method, calibrator, grp["raw_score"].to_numpy())
        cal_test = _apply_calibrator(method, calibrator, test_p)

        raw_test_brier = float(brier_score_loss(y_test, test_p))
        cal_test_brier = float(brier_score_loss(y_test, cal_test))

        frac_pos_raw, mean_pred_raw = calibration_curve(y_test, test_p, n_bins=10, strategy="quantile")
        frac_pos_cal, mean_pred_cal = calibration_curve(y_test, cal_test, n_bins=10, strategy="quantile")

        cal_reports[model_name] = {
            "method": method,
            "raw_test_brier": raw_test_brier,
            "calibrated_test_brier": cal_test_brier,
            "chosen_val_brier": chosen_val_brier,
            "alt_val_brier": alt_val_brier,
            "raw_curve": [
                {"mean_pred": float(m), "frac_pos": float(f)}
                for m, f in zip(mean_pred_raw, frac_pos_raw)
            ],
            "calibrated_curve": [
                {"mean_pred": float(m), "frac_pos": float(f)}
                for m, f in zip(mean_pred_cal, frac_pos_cal)
            ],
        }
        all_metrics[model_name]["calibrated_brier_score"] = cal_test_brier

        gcopy = grp.copy()
        gcopy["calibrated_score"] = cal_all.astype(np.float32)
        gcopy["risk_tier"] = [_assign_tier(float(p)) for p in cal_all]
        calibrated_rows.append(gcopy)

        if model_name == best_model_name:
            joblib.dump({"method": method, "calibrator": calibrator}, MODELS_DIR / f"{model_name}_calibrator.joblib")

        print(
            f"[Calibration:{model_name}] method={method} "
            f"| test Brier raw={raw_test_brier:.4f} -> cal={cal_test_brier:.4f}"
        )

    preds_cal = pd.concat(calibrated_rows, ignore_index=True)
    preds_cal.to_parquet(PROCESSED_DIR / "predictions_calibrated.parquet", index=False)
    (PROCESSED_DIR / "calibration_report.json").write_text(json.dumps(cal_reports, indent=2))
    metrics_path.write_text(json.dumps(all_metrics, indent=2))

    # Compute SHAP explanations for primary tree model (LightGBM)
    shap_model_name = "lightgbm" if (MODELS_DIR / "lightgbm.joblib").exists() else best_model_name
    print(f"Computing SHAP explanations using {shap_model_name}...")
    model = joblib.load(MODELS_DIR / f"{shap_model_name}.joblib")

    X_val = pd.read_parquet(PROCESSED_DIR / "X_val.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    ids_val = pd.read_csv(PROCESSED_DIR / "ids_val.csv")["TransactionID"].to_numpy()
    ids_test = pd.read_csv(PROCESSED_DIR / "ids_test.csv")["TransactionID"].to_numpy()

    X_eval = pd.concat([X_val, X_test], ignore_index=True)
    ids_eval = np.concatenate([ids_val, ids_test])

    # Prioritize highest-risk transactions + a small random sample of low-risk transactions
    eval_scores = (
        preds_cal.loc[
            (preds_cal["model_name"] == shap_model_name)
            & (preds_cal["split"].isin(["val", "test"]))
        ]
        .set_index("TransactionID")["calibrated_score"]
        .reindex(ids_eval)
        .fillna(0.0)
        .to_numpy()
    )
    top_idx = np.argsort(-eval_scores)[: int(MAX_SHAP_TXNS * 0.8)]
    remaining = np.setdiff1d(np.arange(len(ids_eval)), top_idx)
    rng = np.random.default_rng(42)
    sample_low_idx = rng.choice(remaining, size=min(MAX_SHAP_TXNS - len(top_idx), len(remaining)), replace=False)
    selected_idx = np.concatenate([top_idx, sample_low_idx])

    X_shap = X_eval.iloc[selected_idx].reset_index(drop=True)
    ids_shap = ids_eval[selected_idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values)

    feature_names = X_shap.columns.tolist()
    global_importance = np.abs(shap_values).mean(axis=0)
    top_global = sorted(
        [
            {"feature": f, "mean_abs_shap": float(v)}
            for f, v in zip(feature_names, global_importance)
        ],
        key=lambda x: -x["mean_abs_shap"],
    )[:25]
    (PROCESSED_DIR / "shap_global_importance.json").write_text(json.dumps(top_global, indent=2))

    # Build SQLite SHAP records
    shap_records = []
    for row_i, txn_id in enumerate(ids_shap):
        vals = shap_values[row_i]
        top_feat_idx = np.argsort(-np.abs(vals))[:TOP_K_SHAP]
        for rank, f_idx in enumerate(top_feat_idx, start=1):
            shap_records.append((
                int(txn_id),
                shap_model_name,
                feature_names[f_idx],
                float(X_shap.iloc[row_i, f_idx]),
                float(vals[f_idx]),
                rank,
            ))

    # Persist predictions, metrics, and SHAP cache into SQLite
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM model_predictions")
        preds_cal[["TransactionID", "model_name", "raw_score", "calibrated_score", "risk_tier", "split"]].to_sql(
            "model_predictions", conn, if_exists="append", index=False
        )

        conn.execute("DELETE FROM shap_explanations")
        conn.executemany(
            """
            INSERT INTO shap_explanations
            (TransactionID, model_name, feature_name, feature_value, shap_value, rank)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            shap_records,
        )

        conn.execute("DELETE FROM model_metrics")
        metric_rows = [
            (
                name,
                m["pr_auc"],
                m["roc_auc"],
                m["precision"],
                m["recall"],
                m["f1"],
                m["fpr"],
                m["brier_score"],
                m.get("calibrated_brier_score"),
                m["threshold"],
                m["train_seconds"],
            )
            for name, m in all_metrics.items()
        ]
        conn.executemany(
            """
            INSERT INTO model_metrics
            (model_name, pr_auc, roc_auc, precision, recall, f1, fpr, brier_score, calibrated_brier_score, threshold, train_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            metric_rows,
        )

    # Log calibration & SHAP summary to local MLflow (SQLite backend for MLflow 3.x)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("finiq-phase1-tabular")
    with mlflow.start_run(run_name="phase1_calibration_and_shap"):
        mlflow.log_param("best_model", best_model_name)
        mlflow.log_param("shap_model", shap_model_name)
        mlflow.log_param("shap_cached_txns", int(len(ids_shap)))
        mlflow.log_metric("best_raw_test_brier", cal_reports[best_model_name]["raw_test_brier"])
        mlflow.log_metric("best_calibrated_test_brier", cal_reports[best_model_name]["calibrated_test_brier"])
        mlflow.log_artifact(str(PROCESSED_DIR / "calibration_report.json"))
        mlflow.log_artifact(str(PROCESSED_DIR / "shap_global_importance.json"))

    print(f"Cached top-{TOP_K_SHAP} SHAP explanations for {len(ids_shap):,} transactions in SQLite.")


if __name__ == "__main__":
    main()
