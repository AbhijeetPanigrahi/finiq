"""Phase 2: Engineer strictly leakage-safe graph features (causal degree, shared-entity
counts, and train-only smoothed neighbor fraud rates), then train & log LightGBM + Graph
Features against Phase 1 LightGBM baseline.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = ROOT_DIR / "data" / "finiq.db"
MLRUNS_DIR = ROOT_DIR / "mlruns"

RANDOM_SEED = 42
SMOOTHING_M = 20.0  # Bayesian smoothing strength toward train fraud prior
N_OOF_FOLDS = 5

ENTITY_COLS = ["card_key", "addr1", "DeviceInfo", "P_emaildomain", "R_emaildomain"]


def compute_leakage_safe_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly leakage-safe graph features aligned row-by-row with `df`.

    Guarantees:
    1. Causal degree & shared-entity counts for row i only observe rows strictly before i
       (df must be sorted chronologically by TransactionDT).
    2. Smoothed neighbor fraud rates ONLY ever read labels where `split == 'train'`.
       For a train row, uses leave-one-out (excluding itself).
       For val/test rows, uses aggregated train-only counts/fraud sums.
       Flipping ANY val/test label has ZERO effect on ANY feature row!
    """
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    n = len(df)
    train_mask = (df["split"] == "train").to_numpy()
    y_all = df["isFraud"].to_numpy(dtype=np.float64)

    # Prior fraud rate strictly from train split
    y_train_only = y_all[train_mask]
    prior = float(y_train_only.mean()) if len(y_train_only) > 0 else 0.035

    out = pd.DataFrame({"TransactionID": df["TransactionID"].to_numpy()})

    # 1. Causal (past-only) entity degrees
    for col in ENTITY_COLS:
        vals = df[col].fillna("__MISSING__").astype(str).to_numpy()
        seen: dict[str, int] = {}
        causal_deg = np.zeros(n, dtype=np.float32)
        for i, v in enumerate(vals):
            if v == "__MISSING__":
                causal_deg[i] = 0.0
                continue
            prev = seen.get(v, 0)
            causal_deg[i] = float(prev)
            seen[v] = prev + 1
        out[f"g_causal_deg_{col}"] = causal_deg

    # 2. Causal cross-entity sharing counts (fraud ring signals)
    card_vals = df["card_key"].fillna("__MISSING__").astype(str).to_numpy()
    dev_vals = df["DeviceInfo"].fillna("__MISSING__").astype(str).to_numpy()
    pemail_vals = df["P_emaildomain"].fillna("__MISSING__").astype(str).to_numpy()

    card_to_devs: dict[str, set[str]] = {}
    dev_to_cards: dict[str, set[str]] = {}
    card_to_emails: dict[str, set[str]] = {}
    dev_to_emails: dict[str, set[str]] = {}

    c_uniq_dev = np.zeros(n, dtype=np.float32)
    d_uniq_card = np.zeros(n, dtype=np.float32)
    c_uniq_email = np.zeros(n, dtype=np.float32)
    d_uniq_email = np.zeros(n, dtype=np.float32)

    for i in range(n):
        c, d, e = card_vals[i], dev_vals[i], pemail_vals[i]
        if c != "__MISSING__":
            c_uniq_dev[i] = float(len(card_to_devs.get(c, ())))
            c_uniq_email[i] = float(len(card_to_emails.get(c, ())))
        if d != "__MISSING__":
            d_uniq_card[i] = float(len(dev_to_cards.get(d, ())))
            d_uniq_email[i] = float(len(dev_to_emails.get(d, ())))
        # Update sets AFTER recording causal values
        if c != "__MISSING__" and d != "__MISSING__":
            card_to_devs.setdefault(c, set()).add(d)
            dev_to_cards.setdefault(d, set()).add(c)
        if c != "__MISSING__" and e != "__MISSING__":
            card_to_emails.setdefault(c, set()).add(e)
        if d != "__MISSING__" and e != "__MISSING__":
            dev_to_emails.setdefault(d, set()).add(e)

    out["g_card_unique_devices"] = c_uniq_dev
    out["g_device_unique_cards"] = d_uniq_card
    out["g_card_unique_emails"] = c_uniq_email
    out["g_device_unique_emails"] = d_uniq_email

    # 3. Train-only smoothed neighbor fraud rates (5-fold OOF on train; full train on val/test)
    # Using K-fold OOF avoids the classic leave-one-out target-inversion overfitting trap
    # while still guaranteeing val/test labels are NEVER read.
    train_indices = np.where(train_mask)[0]
    skf = StratifiedKFold(n_splits=N_OOF_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    train_folds = list(skf.split(train_indices, y_all[train_indices].astype(int)))

    for col in ENTITY_COLS:
        vals = df[col].fillna("__MISSING__").astype(str).to_numpy()
        rate_arr = np.full(n, prior, dtype=np.float32)

        # Out-of-fold encoding strictly inside train split
        for tr_pos, oof_pos in train_folds:
            tr_idx = train_indices[tr_pos]
            oof_idx = train_indices[oof_pos]
            cnt_map: dict[str, int] = {}
            fraud_map: dict[str, float] = {}
            for i in tr_idx:
                v = vals[i]
                if v == "__MISSING__":
                    continue
                cnt_map[v] = cnt_map.get(v, 0) + 1
                fraud_map[v] = fraud_map.get(v, 0.0) + y_all[i]
            for i in oof_idx:
                v = vals[i]
                if v == "__MISSING__":
                    continue
                tot_c = cnt_map.get(v, 0)
                tot_f = fraud_map.get(v, 0.0)
                rate_arr[i] = float((tot_f + SMOOTHING_M * prior) / (tot_c + SMOOTHING_M))

        # Full train-only mapping for val & test splits
        full_cnt: dict[str, int] = {}
        full_fraud: dict[str, float] = {}
        for i in train_indices:
            v = vals[i]
            if v == "__MISSING__":
                continue
            full_cnt[v] = full_cnt.get(v, 0) + 1
            full_fraud[v] = full_fraud.get(v, 0.0) + y_all[i]

        for i in range(n):
            if train_mask[i]:
                continue
            v = vals[i]
            if v == "__MISSING__":
                continue
            tot_c = full_cnt.get(v, 0)
            tot_f = full_fraud.get(v, 0.0)
            rate_arr[i] = float((tot_f + SMOOTHING_M * prior) / (tot_c + SMOOTHING_M))

        out[f"g_train_fraud_rate_{col}"] = rate_arr

    # 4. Aggregate risk & density summary across graph features
    rate_cols = [f"g_train_fraud_rate_{c}" for c in ENTITY_COLS]
    out["g_max_entity_fraud_rate"] = out[rate_cols].max(axis=1).astype(np.float32)
    out["g_mean_entity_fraud_rate"] = out[rate_cols].mean(axis=1).astype(np.float32)
    out["g_total_causal_degree"] = out[[f"g_causal_deg_{c}" for c in ENTITY_COLS]].sum(axis=1).astype(np.float32)
    out["g_has_shared_device_ring"] = (out["g_device_unique_cards"] >= 2).astype(np.float32)

    return out


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thresh[int(np.argmax(f1s))]) if len(f1s) else 0.5


def _evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
    }


def _assign_tier(prob: float) -> str:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def main() -> None:
    sample_df = pd.read_parquet(PROCESSED_DIR / "sample_transactions.parquet")
    print("Computing strictly leakage-safe graph features...")
    gf = compute_leakage_safe_graph_features(sample_df)
    gf.to_parquet(PROCESSED_DIR / "graph_features.parquet", index=False)

    graph_feature_cols = [c for c in gf.columns if c != "TransactionID"]
    print(f"Created {len(graph_feature_cols)} leakage-safe graph features.")

    # Align graph features to exact train / val / test splits
    X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
    X_val = pd.read_parquet(PROCESSED_DIR / "X_val.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")["isFraud"].to_numpy()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv")["isFraud"].to_numpy()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["isFraud"].to_numpy()

    ids_train = pd.read_csv(PROCESSED_DIR / "ids_train.csv")["TransactionID"]
    ids_val = pd.read_csv(PROCESSED_DIR / "ids_val.csv")["TransactionID"]
    ids_test = pd.read_csv(PROCESSED_DIR / "ids_test.csv")["TransactionID"]

    gf_indexed = gf.set_index("TransactionID")
    X_train_g = pd.concat([X_train.reset_index(drop=True), gf_indexed.loc[ids_train].reset_index(drop=True)], axis=1)
    X_val_g = pd.concat([X_val.reset_index(drop=True), gf_indexed.loc[ids_val].reset_index(drop=True)], axis=1)
    X_test_g = pd.concat([X_test.reset_index(drop=True), gf_indexed.loc[ids_test].reset_index(drop=True)], axis=1)

    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=1.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train_g,
        y_train,
        eval_set=[(X_val_g, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    elapsed = time.perf_counter() - t0

    tr_p = model.predict_proba(X_train_g)[:, 1]
    va_p = model.predict_proba(X_val_g)[:, 1]
    te_p = model.predict_proba(X_test_g)[:, 1]

    thr = _best_f1_threshold(y_val, va_p)
    metrics = _evaluate(y_test, te_p, thr)

    iso = IsotonicRegression(out_of_bounds="clip").fit(va_p, y_val)
    cal_tr = np.clip(iso.predict(tr_p), 0.0, 1.0)
    cal_va = np.clip(iso.predict(va_p), 0.0, 1.0)
    cal_te = np.clip(iso.predict(te_p), 0.0, 1.0)
    metrics["calibrated_brier_score"] = float(brier_score_loss(y_test, cal_te))
    metrics["train_seconds"] = round(elapsed, 2)

    joblib.dump(model, MODELS_DIR / "lightgbm_graph.joblib")
    (PROCESSED_DIR / "phase2_lgbm_graph_metrics.json").write_text(json.dumps(metrics, indent=2))

    # Log to local MLflow
    tracking_uri = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("finiq-phase2-graph")
    with mlflow.start_run(run_name="lightgbm_graph"):
        mlflow.log_params({
            "num_tabular_features": X_train.shape[1],
            "num_graph_features": len(graph_feature_cols),
            "best_iteration": int(model.best_iteration_ or 1000),
            "smoothing_m": SMOOTHING_M,
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(MODELS_DIR / "lightgbm_graph.joblib"))

    # Persist predictions & metrics to SQLite
    rows = []
    for split_name, ids, raw_p, cal_p in [
        ("train", ids_train.to_numpy(), tr_p, cal_tr),
        ("val", ids_val.to_numpy(), va_p, cal_va),
        ("test", ids_test.to_numpy(), te_p, cal_te),
    ]:
        for tid, rp, cp in zip(ids, raw_p, cal_p):
            rows.append((int(tid), "lightgbm_graph", float(rp), float(cp), _assign_tier(float(cp)), split_name))

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM model_predictions WHERE model_name = 'lightgbm_graph'")
        conn.executemany(
            """
            INSERT INTO model_predictions
            (TransactionID, model_name, raw_score, calibrated_score, risk_tier, split)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("DELETE FROM model_metrics WHERE model_name = 'lightgbm_graph'")
        conn.execute(
            """
            INSERT INTO model_metrics
            (model_name, pr_auc, roc_auc, precision, recall, f1, fpr, brier_score, calibrated_brier_score, threshold, train_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "lightgbm_graph",
                metrics["pr_auc"],
                metrics["roc_auc"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
                metrics["fpr"],
                metrics["brier_score"],
                metrics["calibrated_brier_score"],
                metrics["threshold"],
                metrics["train_seconds"],
            ),
        )

    print(
        f"[lightgbm_graph] PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} "
        f"| P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
        f"| FPR={metrics['fpr']:.4f} | Brier={metrics['brier_score']:.4f} "
        f"-> cal={metrics['calibrated_brier_score']:.4f} ({elapsed:.1f}s)"
    )


if __name__ == "__main__":
    main()
