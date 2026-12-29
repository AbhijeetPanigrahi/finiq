"""Phase 4: Consolidated Evaluation, Calibration, Subgroup FPR Fairness Audit,
Threshold Trade-off Analysis, and Single-Transaction Inference Latency Benchmarks.

Aggregates all 6 ML models (Phases 1-2) and the 20-query LangGraph copilot eval
(Phase 3) into one canonical JSON report: `data/eval/finiq_eval_report.json`.
"""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.agent.tools import get_graph_cluster, get_risk_score, get_shap_explanation

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = ROOT_DIR / "data" / "finiq.db"
EVAL_DIR = ROOT_DIR / "data" / "eval"

PHASE3_EVAL_PATH = EVAL_DIR / "phase3_agent_eval.json"
PHASE2_ABLATION_PATH = PROCESSED_DIR / "phase2_ablation.json"
OUTPUT_REPORT_PATH = EVAL_DIR / "finiq_eval_report.json"

PRIMARY_MODEL = "lightgbm"
EXPECTED_MODELS = [
    "lightgbm",
    "lightgbm_graph",
    "random_forest",
    "pytorch_mlp",
    "logistic_regression",
    "graphsage",
]


def _compute_reliability_and_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute equal-width reliability curve bins and Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = max(len(y_true), 1)
    ece = 0.0
    bins: list[dict[str, Any]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({
                "bin_label": f"{lo:.1f}-{hi:.1f}",
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": 0,
                "mean_pred": None,
                "frac_pos": None,
                "gap": None,
            })
            continue
        mean_pred = float(y_prob[mask].mean())
        frac_pos = float(y_true[mask].mean())
        gap = abs(frac_pos - mean_pred)
        ece += (cnt / n_total) * gap
        bins.append({
            "bin_label": f"{lo:.1f}-{hi:.1f}",
            "bin_low": round(lo, 2),
            "bin_high": round(hi, 2),
            "count": cnt,
            "mean_pred": round(mean_pred, 4),
            "frac_pos": round(frac_pos, 4),
            "gap": round(gap, 4),
        })

    return round(float(ece), 5), bins


def _load_test_predictions_and_meta() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT t.TransactionID, t.TransactionAmt, t.isFraud, t.ProductCD,
                   t.card4, t.card6, t.DeviceType, t.has_identity,
                   p.model_name, p.raw_score, p.calibrated_score, p.risk_tier
            FROM transactions t
            JOIN model_predictions p ON t.TransactionID = p.TransactionID
            WHERE t.split = 'test'
            """,
            conn,
        )
    return df


def _build_model_comparison(df_all: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    with sqlite3.connect(DB_PATH) as conn:
        metrics_df = pd.read_sql_query("SELECT * FROM model_metrics", conn)

    cal_summary: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []

    for row in metrics_df.itertuples(index=False):
        name = str(row.model_name)
        sub = df_all[df_all["model_name"] == name]
        y_true = sub["isFraud"].to_numpy()
        raw_p = sub["raw_score"].to_numpy()
        cal_p = sub["calibrated_score"].to_numpy()

        raw_ece, raw_bins = _compute_reliability_and_ece(y_true, raw_p, n_bins=10)
        cal_ece, cal_bins = _compute_reliability_and_ece(y_true, cal_p, n_bins=10)
        raw_brier = float(brier_score_loss(y_true, raw_p))
        cal_brier = float(brier_score_loss(y_true, cal_p))

        cal_summary[name] = {
            "raw_brier": round(raw_brier, 5),
            "calibrated_brier": round(cal_brier, 5),
            "raw_ece": raw_ece,
            "calibrated_ece": cal_ece,
            "raw_bins": raw_bins,
            "calibrated_bins": cal_bins,
        }

        records.append({
            "model_name": name,
            "pr_auc": round(float(row.pr_auc), 4),
            "roc_auc": round(float(row.roc_auc), 4),
            "precision": round(float(row.precision), 4),
            "recall": round(float(row.recall), 4),
            "f1": round(float(row.f1), 4),
            "fpr": round(float(row.fpr), 4),
            "raw_brier_score": round(raw_brier, 5),
            "calibrated_brier_score": round(cal_brier, 5),
            "raw_ece": raw_ece,
            "calibrated_ece": cal_ece,
            "threshold": round(float(row.threshold), 4),
            "train_seconds": round(float(row.train_seconds), 2),
        })

    records.sort(key=lambda r: r["pr_auc"], reverse=True)
    return records, cal_summary


def _bucket_amount(amt: float) -> str:
    if amt < 50:
        return "<$50"
    if amt < 150:
        return "$50-$150"
    if amt < 500:
        return "$150-$500"
    return "$500+"


def _compute_subgroup_audit(df_primary: pd.DataFrame, threshold: float) -> dict[str, Any]:
    df = df_primary.copy()
    df["card6_clean"] = df["card6"].fillna("missing").astype(str)
    df["card4_clean"] = df["card4"].fillna("missing").astype(str)
    df["product_clean"] = df["ProductCD"].fillna("missing").astype(str)
    df["amt_bucket"] = df["TransactionAmt"].apply(_bucket_amount)
    df["identity_slice"] = np.where(df["has_identity"].fillna(0).astype(int) == 1, "identity_present", "no_identity")
    df["pred"] = (df["raw_score"] >= threshold).astype(int)

    slice_specs = {
        "card6": "card6_clean",
        "card4": "card4_clean",
        "ProductCD": "product_clean",
        "amt_bucket": "amt_bucket",
        "has_identity": "identity_slice",
    }

    slices_out: dict[str, list[dict[str, Any]]] = {}
    disparities: dict[str, dict[str, Any]] = {}

    for slice_name, col in slice_specs.items():
        rows: list[dict[str, Any]] = []
        for grp_val, g in df.groupby(col, sort=True):
            y_true = g["isFraud"].to_numpy()
            y_pred = g["pred"].to_numpy()
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rows.append({
                "group": str(grp_val),
                "count": int(len(g)),
                "fraud_count": int(y_true.sum()),
                "fraud_rate": round(float(y_true.mean()), 4),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "fpr": round(fpr, 4),
                "recall": round(rec, 4),
                "precision": round(prec, 4),
            })
        rows.sort(key=lambda r: r["count"], reverse=True)
        slices_out[slice_name] = rows

        # Compute max FPR gap among material subgroups (count >= 50)
        material = [r for r in rows if r["count"] >= 50]
        if len(material) >= 2:
            highest = max(material, key=lambda r: r["fpr"])
            lowest = min(material, key=lambda r: r["fpr"])
            disparities[slice_name] = {
                "highest_fpr_group": highest["group"],
                "highest_fpr": highest["fpr"],
                "lowest_fpr_group": lowest["group"],
                "lowest_fpr": lowest["fpr"],
                "max_fpr_gap": round(highest["fpr"] - lowest["fpr"], 4),
            }

    return {
        "model_name": PRIMARY_MODEL,
        "threshold": round(float(threshold), 4),
        "test_rows": int(len(df)),
        "slices": slices_out,
        "disparity_summary": disparities,
    }


def _compute_threshold_tradeoffs(df_primary: pd.DataFrame) -> list[dict[str, Any]]:
    y_true = df_primary["isFraud"].to_numpy()
    scores = df_primary["raw_score"].to_numpy()
    cutoffs = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70]
    out = []
    for thr in cutoffs:
        y_pred = (scores >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        out.append({
            "threshold": thr,
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "fpr": round(fpr, 4),
            "flagged_count": int(y_pred.sum()),
            "alert_volume_pct": round(float(y_pred.mean() * 100.0), 2),
        })
    return out


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "iterations": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _benchmark_latency() -> dict[str, Any]:
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    model = joblib.load(MODELS_DIR / "lightgbm.joblib")

    with sqlite3.connect(DB_PATH) as conn:
        tx_ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT TransactionID FROM shap_explanations ORDER BY ABS(shap_value) DESC LIMIT 40"
            ).fetchall()
        ]
    # Deduplicate preserving order
    tx_ids = list(dict.fromkeys(tx_ids))[:20]

    # Warm-up calls
    _ = model.predict_proba(X_test.iloc[[0]])
    _ = get_risk_score(tx_ids[0])
    _ = get_shap_explanation(tx_ids[0])
    _ = get_graph_cluster(tx_ids[0])

    n_iter = 60
    lgbm_ms: list[float] = []
    risk_ms: list[float] = []
    shap_ms: list[float] = []
    graph_ms: list[float] = []

    for i in range(n_iter):
        row_df = X_test.iloc[[i % len(X_test)]]
        t0 = time.perf_counter()
        model.predict_proba(row_df)
        lgbm_ms.append((time.perf_counter() - t0) * 1000.0)

        tx = tx_ids[i % len(tx_ids)]
        risk_ms.append(float(get_risk_score(tx)["latency_ms"]))
        shap_ms.append(float(get_shap_explanation(tx)["latency_ms"]))
        graph_ms.append(float(get_graph_cluster(tx)["latency_ms"]))

    return {
        "single_txn_lightgbm_scoring": _latency_stats(lgbm_ms),
        "risk_score_sqlite_lookup": _latency_stats(risk_ms),
        "shap_sqlite_lookup": _latency_stats(shap_ms),
        "graph_cluster_lookup": _latency_stats(graph_ms),
    }


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    df_all = _load_test_predictions_and_meta()
    model_comparison, calibration_by_model = _build_model_comparison(df_all)

    primary_row = next(r for r in model_comparison if r["model_name"] == PRIMARY_MODEL)
    df_primary = df_all[df_all["model_name"] == PRIMARY_MODEL].reset_index(drop=True)

    subgroup_audit = _compute_subgroup_audit(df_primary, primary_row["threshold"])
    threshold_tradeoffs = _compute_threshold_tradeoffs(df_primary)
    latency_benchmarks = _benchmark_latency()

    ablation = (
        json.loads(PHASE2_ABLATION_PATH.read_text(encoding="utf-8"))
        if PHASE2_ABLATION_PATH.exists()
        else {}
    )
    phase3_agent = (
        json.loads(PHASE3_EVAL_PATH.read_text(encoding="utf-8"))
        if PHASE3_EVAL_PATH.exists()
        else {}
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "IEEE-CIS Fraud Detection (50K time-ordered stratified sample)",
            "test_rows": int(len(df_primary)),
            "test_fraud_count": int(df_primary["isFraud"].sum()),
            "test_fraud_rate": round(float(df_primary["isFraud"].mean()), 4),
        },
        "primary_model": PRIMARY_MODEL,
        "model_comparison": model_comparison,
        "graph_ablation": {
            "delta_pr_auc_lgbm_graph_vs_tabular": ablation.get("delta_pr_auc_lgbm_graph_vs_tabular"),
            "delta_pr_auc_graphsage_vs_tabular": ablation.get("delta_pr_auc_graphsage_vs_tabular"),
        },
        "calibration": {
            "primary_model": PRIMARY_MODEL,
            "primary": calibration_by_model[PRIMARY_MODEL],
            "all_models_summary": {
                name: {
                    "raw_brier": v["raw_brier"],
                    "calibrated_brier": v["calibrated_brier"],
                    "raw_ece": v["raw_ece"],
                    "calibrated_ece": v["calibrated_ece"],
                }
                for name, v in calibration_by_model.items()
            },
        },
        "subgroup_fairness_audit": subgroup_audit,
        "threshold_tradeoffs": threshold_tradeoffs,
        "latency_benchmarks": latency_benchmarks,
        "agent_evaluation": {
            k: v for k, v in phase3_agent.items() if k != "cases"
        },
        "agent_eval_cases": phase3_agent.get("cases", []),
    }

    OUTPUT_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved consolidated Phase 4 evaluation report to {OUTPUT_REPORT_PATH}")
    print("\n--- Model Comparison (sorted by PR-AUC) ---")
    for m in model_comparison:
        print(
            f"{m['model_name']:20s} | PR-AUC={m['pr_auc']:.4f} | ROC-AUC={m['roc_auc']:.4f} "
            f"| FPR={m['fpr']:.4f} | Brier {m['raw_brier_score']:.4f}->{m['calibrated_brier_score']:.4f} "
            f"| ECE {m['raw_ece']:.4f}->{m['calibrated_ece']:.4f}"
        )
    print("\n--- Subgroup Max FPR Gaps (material slices >= 50 rows) ---")
    for s, d in subgroup_audit["disparity_summary"].items():
        print(
            f"{s:14s}: gap={d['max_fpr_gap']:.4f} "
            f"(high: {d['highest_fpr_group']}={d['highest_fpr']:.4f}, low: {d['lowest_fpr_group']}={d['lowest_fpr']:.4f})"
        )
    print("\n--- Single-Transaction Latency (ms) ---")
    for k, v in latency_benchmarks.items():
        print(f"{k:30s}: p50={v['p50_ms']:.3f} ms | p95={v['p95_ms']:.3f} ms | mean={v['mean_ms']:.3f} ms")


if __name__ == "__main__":
    main()
