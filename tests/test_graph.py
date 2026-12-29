"""Phase 2 verification tests: graph structure, subgraph lookup, STRICT zero-leakage
validation for graph features, and Phase 2 ablation report checks.
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src.graph.build_graph import export_transaction_subgraph
from src.graph.graph_features import compute_leakage_safe_graph_features

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DB_PATH = ROOT_DIR / "data" / "finiq.db"


def test_graph_built_and_summary_valid() -> None:
    summary = json.loads((PROCESSED_DIR / "graph_summary.json").read_text())
    assert summary["total_nodes"] > 50_000
    assert summary["total_edges"] > 50_000
    assert summary["node_types"]["transaction"] == 50_000
    assert summary["num_filtered_components"] > 0


def test_subgraph_exporter_returns_connected_entities() -> None:
    with (PROCESSED_DIR / "entity_graph.pkl").open("rb") as f:
        G = pickle.load(f)

    sample_df = pd.read_parquet(PROCESSED_DIR / "sample_transactions.parquet")
    tid = int(sample_df.iloc[100]["TransactionID"])
    sub = export_transaction_subgraph(G, tid, max_nodes=25)
    assert sub["center"] == f"txn:{tid}"
    assert len(sub["nodes"]) >= 2
    assert len(sub["edges"]) >= 1
    assert any(n["is_center"] for n in sub["nodes"])


def test_zero_label_leakage_from_val_test() -> None:
    """Flipping ALL val and test labels must produce IDENTICAL graph features."""
    sample_df = pd.read_parquet(PROCESSED_DIR / "sample_transactions.parquet").head(2000).copy()
    # Ensure we have train, val, and test tags in this synthetic check
    sample_df["split"] = "train"
    sample_df.loc[sample_df.index[1200:1600], "split"] = "val"
    sample_df.loc[sample_df.index[1600:], "split"] = "test"

    gf_orig = compute_leakage_safe_graph_features(sample_df)

    df_flipped = sample_df.copy()
    mask_vt = df_flipped["split"].isin(["val", "test"])
    df_flipped.loc[mask_vt, "isFraud"] = 1 - df_flipped.loc[mask_vt, "isFraud"]
    gf_flipped = compute_leakage_safe_graph_features(df_flipped)

    feature_cols = [c for c in gf_orig.columns if c != "TransactionID"]
    np.testing.assert_allclose(
        gf_orig[feature_cols].to_numpy(),
        gf_flipped[feature_cols].to_numpy(),
        atol=1e-12,
        err_msg="Leakage detected: changing val/test labels altered graph features!",
    )


def test_phase2_models_and_sqlite_tables() -> None:
    ablation = json.loads((PROCESSED_DIR / "phase2_ablation.json").read_text())
    for key in ("tabular_only_lightgbm", "tabular_plus_graph_lightgbm", "graphsage_pyg"):
        assert key in ablation
        assert 0.0 <= ablation[key]["pr_auc"] <= 1.0
        assert 0.0 <= ablation[key]["roc_auc"] <= 1.0

    with sqlite3.connect(DB_PATH) as conn:
        gc_count = conn.execute("SELECT COUNT(*) FROM graph_clusters").fetchone()[0]
        lgbm_g_preds = conn.execute(
            "SELECT COUNT(*) FROM model_predictions WHERE model_name = 'lightgbm_graph'"
        ).fetchone()[0]
        sage_preds = conn.execute(
            "SELECT COUNT(*) FROM model_predictions WHERE model_name = 'graphsage'"
        ).fetchone()[0]
        metric_models = {
            r[0] for r in conn.execute("SELECT model_name FROM model_metrics").fetchall()
        }

    assert gc_count == 50_000
    assert lgbm_g_preds == 50_000
    assert sage_preds == 50_000
    assert {"lightgbm", "lightgbm_graph", "graphsage"}.issubset(metric_models)
