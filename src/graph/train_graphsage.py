"""Phase 2: Train a CPU-friendly GraphSAGE model over transactions connected through
shared clean entities (`card_key`, `DeviceInfo`, `R_emaildomain`), evaluate on the
exact same 7,500-row chronological test split, and write the Phase 2 ablation report.

Note: Implements the exact Hamilton et al. (2017) mean-aggregator SAGEConv layer
in pure PyTorch using `index_add_` because `torch 2.16` removed `torch.jit.script`
which `torch_geometric 2.8.1` imports eagerly on Windows CPU.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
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

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DB_PATH = ROOT_DIR / "data" / "finiq.db"
MLRUNS_DIR = ROOT_DIR / "mlruns"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

MAX_ENTITY_DEGREE_FOR_EDGES = 120
MAX_NEIGHBORS_CHAIN = 4


class MeanSAGEConv(nn.Module):
    """Exact GraphSAGE mean-aggregator layer:
    h_v = W_self * x_v + W_neigh * mean_{u in N(v)} x_u + b
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.lin_self(x)
        src, dst = edge_index[0], edge_index[1]
        num_nodes = x.size(0)
        neigh_sum = torch.zeros(num_nodes, x.size(1), dtype=x.dtype, device=x.device)
        neigh_sum.index_add_(0, dst, x[src])
        deg = torch.zeros(num_nodes, dtype=x.dtype, device=x.device)
        deg.index_add_(0, dst, torch.ones(src.size(0), dtype=x.dtype, device=x.device))
        neigh_mean = neigh_sum / deg.clamp(min=1.0).unsqueeze(-1)
        return self.lin_self(x) + self.lin_neigh(neigh_mean)


class FraudGraphSAGE(nn.Module):
    """2-layer inductive GraphSAGE network for transaction fraud scoring."""

    def __init__(self, in_channels: int, hidden_channels: int = 64) -> None:
        super().__init__()
        self.conv1 = MeanSAGEConv(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = MeanSAGEConv(hidden_channels, hidden_channels // 2)
        self.norm2 = nn.LayerNorm(hidden_channels // 2)
        self.head = nn.Linear(hidden_channels // 2, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=0.3, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        h = F.relu(h)
        h = F.dropout(h, p=0.2, training=self.training)
        return self.head(h).squeeze(-1)


def _build_sparse_txn_edge_index(df_all: pd.DataFrame) -> torch.Tensor:
    """Connect chronologically adjacent transactions sharing a clean entity node.
    Produces a sparse, undirected, CPU-friendly edge_index with zero label usage.
    """
    src: list[int] = []
    dst: list[int] = []

    entity_cols = ["card_key", "DeviceInfo", "R_emaildomain"]
    for col in entity_cols:
        groups: dict[str, list[int]] = defaultdict(list)
        vals = df_all[col].fillna("").astype(str).to_numpy()
        for idx, v in enumerate(vals):
            v = v.strip()
            if not v or v.lower() in {"nan", "none", "missing", "unk"}:
                continue
            groups[v].append(idx)

        for node_list in groups.values():
            if len(node_list) < 2 or len(node_list) > MAX_ENTITY_DEGREE_FOR_EDGES:
                continue
            for i in range(len(node_list)):
                u = node_list[i]
                for j in range(i + 1, min(i + 1 + MAX_NEIGHBORS_CHAIN, len(node_list))):
                    v = node_list[j]
                    src.append(u)
                    dst.append(v)
                    src.append(v)
                    dst.append(u)

    if not src:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src, dst], dtype=torch.long)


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
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = pd.read_parquet(PROCESSED_DIR / "X_train.parquet")
    X_val = pd.read_parquet(PROCESSED_DIR / "X_val.parquet")
    X_test = pd.read_parquet(PROCESSED_DIR / "X_test.parquet")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")["isFraud"].to_numpy()
    y_val = pd.read_csv(PROCESSED_DIR / "y_val.csv")["isFraud"].to_numpy()
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv")["isFraud"].to_numpy()

    ids_train = pd.read_csv(PROCESSED_DIR / "ids_train.csv")["TransactionID"].to_numpy()
    ids_val = pd.read_csv(PROCESSED_DIR / "ids_val.csv")["TransactionID"].to_numpy()
    ids_test = pd.read_csv(PROCESSED_DIR / "ids_test.csv")["TransactionID"].to_numpy()

    sample_df = pd.read_parquet(PROCESSED_DIR / "sample_transactions.parquet")
    ordered_ids = np.concatenate([ids_train, ids_val, ids_test])
    sample_aligned = sample_df.set_index("TransactionID").loc[ordered_ids].reset_index()

    gf = pd.read_parquet(PROCESSED_DIR / "graph_features.parquet").set_index("TransactionID").loc[ordered_ids]
    X_all_raw = pd.concat(
        [
            pd.concat([X_train, X_val, X_test], ignore_index=True),
            gf.reset_index(drop=True),
        ],
        axis=1,
    )

    n_train, n_val = len(X_train), len(X_val)
    scaler = StandardScaler()
    scaler.fit(X_all_raw.iloc[:n_train])
    X_all_s = np.clip(scaler.transform(X_all_raw), -10, 10).astype(np.float32)

    y_all = np.concatenate([y_train, y_val, y_test]).astype(np.float32)
    train_mask = torch.zeros(len(y_all), dtype=torch.bool)
    val_mask = torch.zeros(len(y_all), dtype=torch.bool)
    train_mask[:n_train] = True
    val_mask[n_train : n_train + n_val] = True

    print("Building sparse transaction-to-transaction graph for GraphSAGE...")
    edge_index = _build_sparse_txn_edge_index(sample_aligned).to(device)
    x_t = torch.tensor(X_all_s, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_all, dtype=torch.float32, device=device)
    print(f"GraphSAGE graph: {len(y_all):,} nodes, {edge_index.shape[1]:,} directed edges")

    model = FraudGraphSAGE(in_channels=X_all_s.shape[1], hidden_channels=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-4)
    criterion = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    best_val_pr = -1.0
    best_state = None
    patience = 15
    wait = 0
    epochs = 80
    epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_t, edge_index)
        loss = criterion(logits[train_mask], y_t[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(x_t, edge_index)[val_mask]).cpu().numpy()
        val_pr = average_precision_score(y_val, val_probs)
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        all_probs = torch.sigmoid(model(x_t, edge_index)).cpu().numpy()

    tr_p = all_probs[:n_train]
    va_p = all_probs[n_train : n_train + n_val]
    te_p = all_probs[n_train + n_val :]

    thr = _best_f1_threshold(y_val, va_p)
    metrics = _evaluate(y_test, te_p, thr)

    iso = IsotonicRegression(out_of_bounds="clip").fit(va_p, y_val)
    cal_tr = np.clip(iso.predict(tr_p), 0.0, 1.0)
    cal_va = np.clip(iso.predict(va_p), 0.0, 1.0)
    cal_te = np.clip(iso.predict(te_p), 0.0, 1.0)
    metrics["calibrated_brier_score"] = float(brier_score_loss(y_test, cal_te))
    metrics["train_seconds"] = round(elapsed, 2)
    metrics["epochs_trained"] = epoch

    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": X_all_s.shape[1],
            "hidden_channels": 64,
        },
        MODELS_DIR / "graphsage.pt",
    )

    tracking_uri = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("finiq-phase2-graph")
    with mlflow.start_run(run_name="graphsage_mean"):
        mlflow.log_params({
            "in_channels": X_all_s.shape[1],
            "hidden_channels": 64,
            "num_edges": int(edge_index.shape[1]),
            "epochs_trained": epoch,
            "optimizer": "AdamW",
            "lr": 2e-3,
            "backend": "pure_pytorch_mean_sage",
        })
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "epochs_trained"})
        mlflow.log_artifact(str(MODELS_DIR / "graphsage.pt"))

    rows = []
    for split_name, ids, raw_p, cal_p in [
        ("train", ids_train, tr_p, cal_tr),
        ("val", ids_val, va_p, cal_va),
        ("test", ids_test, te_p, cal_te),
    ]:
        for tid, rp, cp in zip(ids, raw_p, cal_p):
            rows.append((int(tid), "graphsage", float(rp), float(cp), _assign_tier(float(cp)), split_name))

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM model_predictions WHERE model_name = 'graphsage'")
        conn.executemany(
            """
            INSERT INTO model_predictions
            (TransactionID, model_name, raw_score, calibrated_score, risk_tier, split)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("DELETE FROM model_metrics WHERE model_name = 'graphsage'")
        conn.execute(
            """
            INSERT INTO model_metrics
            (model_name, pr_auc, roc_auc, precision, recall, f1, fpr, brier_score, calibrated_brier_score, threshold, train_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "graphsage",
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

    p1 = json.loads((PROCESSED_DIR / "phase1_metrics.json").read_text())
    p2_lgbm = json.loads((PROCESSED_DIR / "phase2_lgbm_graph_metrics.json").read_text())
    ablation = {
        "tabular_only_lightgbm": p1["lightgbm"],
        "tabular_plus_graph_lightgbm": p2_lgbm,
        "graphsage_pyg": metrics,
        "delta_pr_auc_lgbm_graph_vs_tabular": float(p2_lgbm["pr_auc"] - p1["lightgbm"]["pr_auc"]),
        "delta_pr_auc_graphsage_vs_tabular": float(metrics["pr_auc"] - p1["lightgbm"]["pr_auc"]),
    }
    (PROCESSED_DIR / "phase2_ablation.json").write_text(json.dumps(ablation, indent=2))

    print(
        f"[graphsage] PR-AUC={metrics['pr_auc']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} "
        f"| P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
        f"| FPR={metrics['fpr']:.4f} | Brier={metrics['brier_score']:.4f} "
        f"-> cal={metrics['calibrated_brier_score']:.4f} ({elapsed:.1f}s, {epoch} epochs)"
    )
    print(f"Saved Phase 2 ablation report to {PROCESSED_DIR / 'phase2_ablation.json'}")


if __name__ == "__main__":
    main()
