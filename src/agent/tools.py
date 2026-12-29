"""Phase 3: Strict read-only SQL guardrail and 5 deterministic investigation tools
for the Finiq LangGraph copilot.
"""
from __future__ import annotations

import pickle
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from src.graph.build_graph import export_transaction_subgraph
from src.rag.retriever import search_sop

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data" / "finiq.db"
GRAPH_PATH = ROOT_DIR / "data" / "processed" / "entity_graph.pkl"

DEFAULT_SQL_LIMIT = 20
MAX_SQL_LIMIT = 50

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|"
    r"ATTACH|DETACH|VACUUM|REINDEX|PRAGMA|EXPLAIN|BEGIN|COMMIT|ROLLBACK"
    r")\b",
    re.IGNORECASE,
)

_GRAPH_CACHE: dict[str, Any] = {}


def _get_graph():
    if "G" not in _GRAPH_CACHE:
        with GRAPH_PATH.open("rb") as f:
            _GRAPH_CACHE["G"] = pickle.load(f)
    return _GRAPH_CACHE["G"]


def _readonly_connect() -> sqlite3.Connection:
    # SQLite URI read-only mode provides OS-level enforcement on top of regex guardrails
    uri = f"file:{DB_PATH.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def validate_readonly_sql(sql: str) -> str:
    """Strictly validate that `sql` is a single read-only SELECT statement."""
    if not sql or not isinstance(sql, str):
        raise ValueError("SQL query must be a non-empty string.")
    cleaned = sql.strip()
    # Strip trailing semicolon only; reject multi-statement queries
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Blocked: multiple SQL statements are not allowed.")
    # Reject SQL comments to prevent keyword obfuscation
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("Blocked: SQL comments are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Blocked: only read-only SELECT queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Blocked: mutating, DDL, or PRAGMA SQL keywords are forbidden.")

    # Enforce row limit cap
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", cleaned, re.IGNORECASE)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > MAX_SQL_LIMIT:
            cleaned = re.sub(
                r"\bLIMIT\s+\d+\b",
                f"LIMIT {MAX_SQL_LIMIT}",
                cleaned,
                count=1,
                flags=re.IGNORECASE,
            )
    else:
        cleaned = f"{cleaned} LIMIT {DEFAULT_SQL_LIMIT}"
    return cleaned


def _wrap_trace(tool_name: str, tool_input: dict[str, Any], fn) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        output = fn()
        ok = True
        error = None
    except Exception as exc:
        output = {"error": str(exc)}
        ok = False
        error = str(exc)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tool": tool_name,
        "input": tool_input,
        "ok": ok,
        "error": error,
        "latency_ms": latency_ms,
        "output": output,
    }


def get_risk_score(tx_id: int, model_name: str = "lightgbm") -> dict[str, Any]:
    """Tool 1: Fetch calibrated fraud risk score, tier, metadata, and model benchmark."""
    def _run():
        with _readonly_connect() as conn:
            txn = conn.execute(
                """
                SELECT TransactionID, TransactionDT, TransactionAmt, isFraud, split,
                       ProductCD, card1, card2, card4, card6, card_key,
                       addr1, P_emaildomain, R_emaildomain, DeviceType, DeviceInfo,
                       has_identity, review_status
                FROM transactions WHERE TransactionID = ?
                """,
                (int(tx_id),),
            ).fetchone()
            if txn is None:
                return {"found": False, "tx_id": int(tx_id)}

            preds = conn.execute(
                """
                SELECT model_name, raw_score, calibrated_score, risk_tier
                FROM model_predictions
                WHERE TransactionID = ?
                ORDER BY CASE WHEN model_name = ? THEN 0 ELSE 1 END, model_name
                """,
                (int(tx_id), model_name),
            ).fetchall()

            primary_metric = conn.execute(
                """
                SELECT model_name, pr_auc, roc_auc, fpr, calibrated_brier_score, threshold
                FROM model_metrics WHERE model_name = ?
                """,
                (model_name,),
            ).fetchone()

        pred_map = {r["model_name"]: dict(r) for r in preds}
        primary = pred_map.get(model_name) or (dict(preds[0]) if preds else None)
        return {
            "found": True,
            "tx_id": int(tx_id),
            "primary_model": model_name,
            "raw_score": round(float(primary["raw_score"]), 4) if primary else None,
            "calibrated_score": round(float(primary["calibrated_score"]), 4) if primary else None,
            "risk_tier": primary["risk_tier"] if primary else "Unknown",
            "model_metadata": dict(primary_metric) if primary_metric else {},
            "all_model_scores": {
                k: round(float(v["calibrated_score"]), 4) for k, v in pred_map.items()
            },
            "transaction": {
                "amount": float(txn["TransactionAmt"]),
                "product_cd": txn["ProductCD"],
                "card4": txn["card4"],
                "card6": txn["card6"],
                "card_key": txn["card_key"],
                "addr1": txn["addr1"],
                "p_emaildomain": txn["P_emaildomain"],
                "r_emaildomain": txn["R_emaildomain"],
                "device_type": txn["DeviceType"],
                "device_info": txn["DeviceInfo"],
                "has_identity": int(txn["has_identity"] or 0),
                "split": txn["split"],
                "review_status": txn["review_status"],
            },
        }

    return _wrap_trace("get_risk_score", {"tx_id": int(tx_id), "model_name": model_name}, _run)


def get_shap_explanation(tx_id: int, model_name: str = "lightgbm") -> dict[str, Any]:
    """Tool 2: Fetch cached top SHAP risk drivers from Phase 1."""
    def _run():
        with _readonly_connect() as conn:
            rows = conn.execute(
                """
                SELECT feature_name, feature_value, shap_value, rank
                FROM shap_explanations
                WHERE TransactionID = ? AND model_name = ?
                ORDER BY rank ASC
                """,
                (int(tx_id), model_name),
            ).fetchall()
        if not rows:
            return {"found": False, "tx_id": int(tx_id), "drivers": []}
        drivers = [
            {
                "rank": int(r["rank"]),
                "feature": r["feature_name"],
                "value": round(float(r["feature_value"]), 4) if r["feature_value"] is not None else None,
                "shap_value": round(float(r["shap_value"]), 4),
                "direction": "increases_risk" if float(r["shap_value"]) >= 0 else "decreases_risk",
            }
            for r in rows
        ]
        return {"found": True, "tx_id": int(tx_id), "model_name": model_name, "drivers": drivers}

    return _wrap_trace("get_shap_explanation", {"tx_id": int(tx_id), "model_name": model_name}, _run)


def query_transactions_sql(sql: str) -> dict[str, Any]:
    """Tool 3: Execute a strictly guarded read-only SELECT query against SQLite."""
    def _run():
        safe_sql = validate_readonly_sql(sql)
        with _readonly_connect() as conn:
            rows = conn.execute(safe_sql).fetchall()
        records = [dict(r) for r in rows]
        return {
            "executed_sql": safe_sql,
            "row_count": len(records),
            "rows": records,
        }

    return _wrap_trace("query_transactions_sql", {"sql": sql}, _run)


def get_graph_cluster(tx_id: int, max_nodes: int = 25) -> dict[str, Any]:
    """Tool 4: Retrieve filtered component size, shared entities, and subgraph summary."""
    def _run():
        with _readonly_connect() as conn:
            cluster = conn.execute(
                """
                SELECT component_id, component_size, entity_count, max_entity_degree
                FROM graph_clusters WHERE TransactionID = ?
                """,
                (int(tx_id),),
            ).fetchone()
            if cluster is None:
                return {"found": False, "tx_id": int(tx_id)}

            # Fetch top connected entity summary from transactions table
            txn = conn.execute(
                "SELECT card_key, DeviceInfo, P_emaildomain, R_emaildomain, addr1 FROM transactions WHERE TransactionID = ?",
                (int(tx_id),),
            ).fetchone()

            shared_card_count = 0
            shared_device_count = 0
            if txn and txn["card_key"]:
                shared_card_count = conn.execute(
                    "SELECT COUNT(*) FROM transactions WHERE card_key = ? AND TransactionID != ?",
                    (txn["card_key"], int(tx_id)),
                ).fetchone()[0]
            if txn and txn["DeviceInfo"]:
                shared_device_count = conn.execute(
                    "SELECT COUNT(*) FROM transactions WHERE DeviceInfo = ? AND TransactionID != ?",
                    (txn["DeviceInfo"], int(tx_id)),
                ).fetchone()[0]

        G = _get_graph()
        subgraph = export_transaction_subgraph(G, int(tx_id), max_nodes=max_nodes)
        entity_nodes = [
            {"id": n["id"], "type": n["type"], "label": n["label"], "degree": n["degree"]}
            for n in subgraph["nodes"]
            if n["type"] != "transaction"
        ]
        related_txns = [
            {"txn_id": int(n["label"]), "amount": n["amount"], "split": n["split"]}
            for n in subgraph["nodes"]
            if n["type"] == "transaction" and not n["is_center"]
        ]
        return {
            "found": True,
            "tx_id": int(tx_id),
            "component_id": int(cluster["component_id"]),
            "component_size": int(cluster["component_size"]),
            "entity_count": int(cluster["entity_count"]),
            "max_entity_degree": int(cluster["max_entity_degree"]),
            "shared_card_txns": int(shared_card_count),
            "shared_device_txns": int(shared_device_count),
            "connected_entities": entity_nodes,
            "sample_related_txns": related_txns[:10],
            "subgraph_node_count": len(subgraph["nodes"]),
            "subgraph_edge_count": len(subgraph["edges"]),
        }

    return _wrap_trace("get_graph_cluster", {"tx_id": int(tx_id), "max_nodes": max_nodes}, _run)


def search_fraud_sop(query: str, top_k: int = 3) -> dict[str, Any]:
    """Tool 5: Retrieve relevant fraud investigation SOPs via local FAISS RAG."""
    def _run():
        hits = search_sop(query, top_k=top_k)
        return {"query": query, "hit_count": len(hits), "hits": hits}

    return _wrap_trace("search_fraud_sop", {"query": query, "top_k": top_k}, _run)
