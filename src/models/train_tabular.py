"""Phase 1: Train & benchmark 4 tabular fraud detection models:
1. Logistic Regression (baseline)
2. Random Forest
3. LightGBM (primary tabular model)
4. Lightweight PyTorch MLP

All runs are logged to local MLflow (`mlruns/`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
MLRUNS_DIR = ROOT_DIR / "mlruns"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


class FraudMLP(nn.Module):
    """Lightweight tabular neural network for imbalanced fraud classification."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    if len(f1s) == 0:
        return 0.5
    return float(thresh[int(np.argmax(f1s))])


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


def _train_pytorch_mlp(
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    X_val_s: np.ndarray,
    y_val: np.ndarray,
    X_test_s: np.ndarray,
) -> tuple[FraudMLP, np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudMLP(X_train_s.shape[1]).to(device)

    pos_weight = torch.tensor(
        [(len(y_train) - y_train.sum()) / max(y_train.sum(), 1)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True)

    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    best_pr_auc = -1.0
    best_state = None
    patience = 4
    wait = 0

    for epoch in range(20):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
        val_pr = average_precision_score(y_val, val_probs)
        if val_pr > best_pr_auc:
            best_pr_auc = val_pr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        tr_probs = torch.sigmoid(model(torch.tensor(X_train_s, dtype=torch.float32, device=device))).cpu().numpy()
        va_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
        te_probs = torch.sigmoid(model(torch.tensor(X_test_s, dtype=torch.float32, device=device))).cpu().numpy()

    return model, tr_probs, va_probs, te_probs


def _log_run(name: str, params: dict, metrics: dict, train_seconds: float, model_path: Path) -> None:
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})
        if model_path.exists():
            mlflow.log_artifact(str(model_path))


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("finiq-phase1-tabular")

    X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
    X_val = pd.read_parquet(PROCESSED_DIR / "X_val.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")["isFraud"].to_numpy()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv")["isFraud"].to_numpy()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["isFraud"].to_numpy()

    ids_train = pd.read_csv(PROCESSED_DIR / "ids_train.csv")["TransactionID"].to_numpy()
    ids_val = pd.read_csv(PROCESSED_DIR / "ids_val.csv")["TransactionID"].to_numpy()
    ids_test = pd.read_csv(PROCESSED_DIR / "ids_test.csv")["TransactionID"].to_numpy()

    scaler = StandardScaler()
    X_train_s = np.clip(scaler.fit_transform(X_train), -10, 10)
    X_val_s = np.clip(scaler.transform(X_val), -10, 10)
    X_test_s = np.clip(scaler.transform(X_test), -10, 10)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    all_metrics: dict[str, dict[str, float]] = {}
    pred_frames = []

    def record(name: str, tr_p: np.ndarray, va_p: np.ndarray, te_p: np.ndarray, elapsed: float, params: dict, mpath: Path):
        thr = _best_f1_threshold(y_val, va_p)
        metrics = _evaluate(y_test, te_p, thr)
        metrics["train_seconds"] = round(elapsed, 2)
        all_metrics[name] = metrics
        _log_run(name, params, {k: v for k, v in metrics.items() if k != "train_seconds"}, elapsed, mpath)
        print(
            f"[{name}] PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} "
            f"| P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
            f"| FPR={metrics['fpr']:.4f} | Brier={metrics['brier_score']:.4f} ({elapsed:.1f}s)"
        )
        for split_name, ids, probs in [("train", ids_train, tr_p), ("val", ids_val, va_p), ("test", ids_test, te_p)]:
            pred_frames.append(pd.DataFrame({
                "TransactionID": ids,
                "model_name": name,
                "raw_score": probs.astype(np.float32),
                "split": split_name,
            }))

    # 1. Logistic Regression
    t0 = time.perf_counter()
    lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=RANDOM_SEED)
    lr.fit(X_train_s, y_train)
    lr_path = MODELS_DIR / "logistic_regression.joblib"
    joblib.dump(lr, lr_path)
    record(
        "logistic_regression",
        lr.predict_proba(X_train_s)[:, 1],
        lr.predict_proba(X_val_s)[:, 1],
        lr.predict_proba(X_test_s)[:, 1],
        time.perf_counter() - t0,
        {"class_weight": "balanced", "max_iter": 500},
        lr_path,
    )

    # 2. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf.fit(X_train, y_train)
    rf_path = MODELS_DIR / "random_forest.joblib"
    joblib.dump(rf, rf_path)
    record(
        "random_forest",
        rf.predict_proba(X_train)[:, 1],
        rf.predict_proba(X_val)[:, 1],
        rf.predict_proba(X_test)[:, 1],
        time.perf_counter() - t0,
        {"n_estimators": 200, "max_depth": 14, "class_weight": "balanced_subsample"},
        rf_path,
    )

    # 3. LightGBM (Primary Tabular Model)
    t0 = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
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
    lgbm.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    lgbm_path = MODELS_DIR / "lightgbm.joblib"
    joblib.dump(lgbm, lgbm_path)
    record(
        "lightgbm",
        lgbm.predict_proba(X_train)[:, 1],
        lgbm.predict_proba(X_val)[:, 1],
        lgbm.predict_proba(X_test)[:, 1],
        time.perf_counter() - t0,
        {
            "n_estimators": int(lgbm.best_iteration_ or 1000),
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 30,
            "eval_metric": "average_precision",
        },
        lgbm_path,
    )

    # 4. Lightweight PyTorch MLP
    t0 = time.perf_counter()
    mlp, tr_p, va_p, te_p = _train_pytorch_mlp(X_train_s, y_train, X_val_s, y_val, X_test_s)
    mlp_path = MODELS_DIR / "pytorch_mlp.pt"
    torch.save(
        {"state_dict": mlp.state_dict(), "in_features": X_train_s.shape[1]},
        mlp_path,
    )
    record(
        "pytorch_mlp",
        tr_p,
        va_p,
        te_p,
        time.perf_counter() - t0,
        {"arch": "128-64-1", "batch_size": 512, "lr": 1e-3, "optimizer": "AdamW"},
        mlp_path,
    )

    pd.concat(pred_frames, ignore_index=True).to_parquet(
        PROCESSED_DIR / "predictions_raw.parquet", index=False
    )
    (PROCESSED_DIR / "phase1_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print("Saved raw predictions and phase1_metrics.json")


if __name__ == "__main__":
    main()
