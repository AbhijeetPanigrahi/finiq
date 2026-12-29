"""Phase 1: Load IEEE-CIS CSVs, create a 50,000-row time-ordered stratified sample,
engineer leakage-safe features, and write chronological train/val/test splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

SAMPLE_SIZE = 50_000
NUM_TIME_BINS = 10
RANDOM_SEED = 42

# High-signal transaction columns kept to remain fast & memory-efficient locally
TXN_COLS = [
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2",
    "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "V12", "V13", "V14", "V19", "V20", "V35", "V36", "V44", "V45", "V53", "V54",
    "V61", "V62", "V69", "V70", "V75", "V76", "V82", "V83", "V86", "V87", "V90", "V91",
    "V127", "V130", "V131", "V139", "V140", "V149", "V156", "V165", "V187", "V200",
    "V201", "V257", "V258", "V282", "V283", "V294", "V306", "V307", "V308", "V310",
    "V312", "V313", "V314", "V315", "V317",
]

ID_COLS = [
    "TransactionID",
    "DeviceType",
    "DeviceInfo",
    "id_01", "id_02", "id_05", "id_06", "id_11", "id_12", "id_13", "id_15",
    "id_17", "id_19", "id_20", "id_23", "id_28", "id_29", "id_30", "id_31",
    "id_33", "id_34", "id_35", "id_36", "id_37", "id_38",
]

CATEGORICAL_COLS = [
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    "p_email_group", "r_email_group",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
    "id_12", "id_15", "id_23", "id_28", "id_29", "id_30", "id_31",
    "id_34", "id_35", "id_36", "id_37", "id_38",
]

ENTITY_COLS = [
    "TransactionID", "TransactionDT", "TransactionAmt", "isFraud", "split",
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "card_key", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    "DeviceType", "DeviceInfo", "has_identity",
]


def _extract_email_group(series: pd.Series) -> pd.Series:
    return (
        series.fillna("missing")
        .astype(str)
        .str.lower()
        .str.split(".")
        .str[0]
    )


def _stratified_time_sample(df: pd.DataFrame, sample_size: int, n_bins: int, seed: int) -> pd.DataFrame:
    """Sample `sample_size` rows preserving fraud rate across chronological time bins."""
    df = df.sort_values("TransactionDT").reset_index(drop=True)
    df["_time_bin"] = pd.qcut(df.index, q=n_bins, labels=False)
    rng = np.random.default_rng(seed)

    per_bin = sample_size // n_bins
    sampled_parts = []
    for b in range(n_bins):
        part = df[df["_time_bin"] == b]
        fraud = part[part["isFraud"] == 1]
        legit = part[part["isFraud"] == 0]
        fraud_rate = len(fraud) / max(len(part), 1)
        n_fraud = max(1, int(round(per_bin * fraud_rate)))
        n_fraud = min(n_fraud, len(fraud))
        n_legit = min(per_bin - n_fraud, len(legit))

        idx_f = rng.choice(fraud.index.to_numpy(), size=n_fraud, replace=False)
        idx_l = rng.choice(legit.index.to_numpy(), size=n_legit, replace=False)
        sampled_parts.append(part.loc[np.concatenate([idx_f, idx_l])])

    sampled = pd.concat(sampled_parts, axis=0).drop(columns=["_time_bin"])
    sampled = sampled.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    return sampled


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    txn_path = RAW_DIR / "train_transaction.csv"
    id_path = RAW_DIR / "train_identity.csv"
    if not txn_path.exists() or not id_path.exists():
        raise FileNotFoundError(
            f"Expected raw CSVs in {RAW_DIR}. Found: {list(RAW_DIR.glob('*'))}"
        )

    print("Reading IEEE-CIS raw CSVs (selected columns)...")
    txn_header = pd.read_csv(txn_path, nrows=0).columns.tolist()
    id_header = pd.read_csv(id_path, nrows=0).columns.tolist()
    use_txn = [c for c in TXN_COLS if c in txn_header]
    use_id = [c for c in ID_COLS if c in id_header]

    txns = pd.read_csv(txn_path, usecols=use_txn)
    ids = pd.read_csv(id_path, usecols=use_id)
    print(f"Loaded txns: {txns.shape}, identities: {ids.shape}")

    merged = txns.merge(ids, on="TransactionID", how="left")
    merged["has_identity"] = merged["DeviceType"].notna() | merged["id_01"].notna()
    merged["has_identity"] = merged["has_identity"].astype(int)

    # Create 50,000-row time-ordered stratified sample
    df = _stratified_time_sample(merged, SAMPLE_SIZE, NUM_TIME_BINS, RANDOM_SEED)
    print(f"Sampled dataset: {df.shape}, overall fraud rate: {df['isFraud'].mean():.4%}")

    # Basic row-level engineered features (no target or cross-row leakage)
    df["log_amt"] = np.log1p(df["TransactionAmt"].clip(lower=0))
    df["amt_decimal"] = df["TransactionAmt"] - np.floor(df["TransactionAmt"])
    df["txn_hour"] = (df["TransactionDT"] // 3600) % 24
    df["txn_day"] = df["TransactionDT"] // 86400
    df["email_match"] = (
        df["P_emaildomain"].notna()
        & (df["P_emaildomain"] == df["R_emaildomain"])
    ).astype(int)
    df["p_email_group"] = _extract_email_group(df["P_emaildomain"])
    df["r_email_group"] = _extract_email_group(df["R_emaildomain"])
    df["missing_count"] = df.isna().sum(axis=1)

    # Proxy card/account key useful for both SQLite/Phase 2 graph and train-only stats
    df["card_key"] = (
        df["card1"].fillna(-1).astype(int).astype(str) + "_"
        + df["card2"].fillna(-1).astype(int).astype(str) + "_"
        + df["card4"].fillna("unk").astype(str) + "_"
        + df["card6"].fillna("unk").astype(str)
    )

    # Strictly chronological split: 70% train / 15% val / 15% test
    n_total = len(df)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.85)
    df["split"] = "test"
    df.loc[: n_train - 1, "split"] = "train"
    df.loc[n_train : n_val - 1, "split"] = "val"

    # Leakage-safe train-only aggregations mapped to all splits
    train_mask = df["split"] == "train"
    card_stats = (
        df.loc[train_mask]
        .groupby("card_key")["TransactionAmt"]
        .agg(["mean", "std", "count"])
        .rename(columns={
            "mean": "_card_amt_mean",
            "std": "_card_amt_std",
            "count": "card_txn_count_train",
        })
    )
    df = df.merge(card_stats, on="card_key", how="left")
    global_amt_mean = float(df.loc[train_mask, "TransactionAmt"].mean())
    global_amt_std = float(df.loc[train_mask, "TransactionAmt"].std() or 1.0)
    df["_card_amt_mean"] = df["_card_amt_mean"].fillna(global_amt_mean)
    df["_card_amt_std"] = df["_card_amt_std"].fillna(global_amt_std).replace(0, global_amt_std)
    df["amt_to_card_mean"] = df["TransactionAmt"] / (df["_card_amt_mean"] + 1e-5)
    df["amt_card_zscore"] = (df["TransactionAmt"] - df["_card_amt_mean"]) / df["_card_amt_std"]
    df["card_txn_count_train"] = df["card_txn_count_train"].fillna(0.0)
    df = df.drop(columns=["_card_amt_mean", "_card_amt_std"])

    # Persist enriched sample for SQLite & Phase 2 graph building
    entity_keep = [c for c in ENTITY_COLS if c in df.columns]
    df[entity_keep].to_parquet(PROCESSED_DIR / "sample_transactions.parquet", index=False)

    # Build model feature matrix (drop IDs, raw timestamp, target, split, proxy string key)
    drop_cols = {"TransactionID", "TransactionDT", "isFraud", "split", "card_key"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    cat_cols = [c for c in CATEGORICAL_COLS if c in X.columns]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # Fit categorical vocab & numeric medians strictly on TRAIN split
    train_idx = df["split"] == "train"
    val_idx = df["split"] == "val"
    test_idx = df["split"] == "test"

    for col in cat_cols:
        train_vals = X.loc[train_idx, col].fillna("missing").astype(str)
        freq = train_vals.value_counts().to_dict()
        categories = {k: i + 1 for i, k in enumerate(freq.keys())}
        X[col] = X[col].fillna("missing").astype(str).map(categories).fillna(0).astype(np.int32)

    medians: dict[str, float] = {}
    for col in num_cols:
        med = float(pd.to_numeric(X.loc[train_idx, col], errors="coerce").median())
        if np.isnan(med):
            med = 0.0
        medians[col] = med
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(med).astype(np.float32)

    y = df["isFraud"].astype(np.int32)

    X.loc[train_idx].to_parquet(PROCESSED_DIR / "X_train.parquet", index=False)
    X.loc[val_idx].to_parquet(PROCESSED_DIR / "X_val.parquet", index=False)
    X.loc[test_idx].to_parquet(PROCESSED_DIR / "X_test.parquet", index=False)

    y.loc[train_idx].to_frame("isFraud").to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y.loc[val_idx].to_frame("isFraud").to_csv(PROCESSED_DIR / "y_val.csv", index=False)
    y.loc[test_idx].to_frame("isFraud").to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    # Save aligned TransactionIDs per split
    for split_name, mask in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        df.loc[mask, ["TransactionID", "TransactionDT"]].to_csv(
            PROCESSED_DIR / f"ids_{split_name}.csv", index=False
        )

    metadata = {
        "sample_size": int(len(df)),
        "num_features": int(len(feature_cols)),
        "feature_names": feature_cols,
        "categorical_features": cat_cols,
        "numeric_features": num_cols,
        "splits": {
            "train": {
                "rows": int(train_idx.sum()),
                "fraud_rate": float(y.loc[train_idx].mean()),
                "min_dt": int(df.loc[train_idx, "TransactionDT"].min()),
                "max_dt": int(df.loc[train_idx, "TransactionDT"].max()),
            },
            "val": {
                "rows": int(val_idx.sum()),
                "fraud_rate": float(y.loc[val_idx].mean()),
                "min_dt": int(df.loc[val_idx, "TransactionDT"].min()),
                "max_dt": int(df.loc[val_idx, "TransactionDT"].max()),
            },
            "test": {
                "rows": int(test_idx.sum()),
                "fraud_rate": float(y.loc[test_idx].mean()),
                "min_dt": int(df.loc[test_idx, "TransactionDT"].min()),
                "max_dt": int(df.loc[test_idx, "TransactionDT"].max()),
            },
        },
        "overall_fraud_rate": float(y.mean()),
    }
    (PROCESSED_DIR / "feature_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Saved processed datasets and feature_metadata.json to", PROCESSED_DIR)
    print(json.dumps(metadata["splits"], indent=2))


if __name__ == "__main__":
    main()
