"""Phase 5: FastAPI REST backend for Finiq Investigator Dashboard.

Serves:
- GET  /api/health
- GET  /api/transactions
- GET  /api/transactions/{tx_id}
- POST /api/transactions/{tx_id}/decision
- POST /api/copilot/investigate
- GET  /api/eval/report
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.agent.copilot import investigate
from src.api.schemas import (
    DecisionRequest,
    DecisionResponse,
    HealthResponse,
    InvestigateRequest,
    InvestigateResponse,
    TransactionDetailResponse,
    TransactionListItem,
    TransactionListResponse,
)
from src.graph.build_graph import export_transaction_subgraph

ROOT_DIR = Path(__file__).resolve().parents[2]
DB_PATH = ROOT_DIR / "data" / "finiq.db"
GRAPH_PATH = ROOT_DIR / "data" / "processed" / "entity_graph.pkl"
EVAL_REPORT_PATH = ROOT_DIR / "data" / "eval" / "finiq_eval_report.json"

PRIMARY_MODEL = "lightgbm"
VALID_TIERS = {"High", "Medium", "Low"}
VALID_SPLITS = {"train", "val", "test"}

app = FastAPI(
    title="Finiq API",
    description="Graph-Aware Fraud Detection & AI Investigation Copilot API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_GRAPH_CACHE: dict[str, Any] = {}


def _get_graph():
    if "G" not in _GRAPH_CACHE:
        with GRAPH_PATH.open("rb") as f:
            _GRAPH_CACHE["G"] = pickle.load(f)
    return _GRAPH_CACHE["G"]


def _connect(readonly: bool = True) -> sqlite3.Connection:
    if not DB_PATH.exists():
        raise HTTPException(status_code=503, detail="Database data/finiq.db is not available.")
    if readonly:
        uri = f"file:{DB_PATH.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    else:
        conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    db_exists = DB_PATH.exists()
    total_txns = 0
    if db_exists:
        with _connect(readonly=True) as conn:
            total_txns = int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
    return HealthResponse(
        status="ok",
        database_exists=db_exists,
        eval_report_exists=EVAL_REPORT_PATH.exists(),
        total_transactions=total_txns,
        primary_model=PRIMARY_MODEL,
    )


@app.get("/api/transactions", response_model=TransactionListResponse)
def list_transactions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    risk_tier: str | None = Query(None, description="Filter by High, Medium, or Low"),
    split: str | None = Query("test", description="Filter by train, val, test, or all"),
    search: str | None = Query(None, description="Substring match on TransactionID"),
) -> TransactionListResponse:
    if risk_tier and risk_tier not in VALID_TIERS:
        raise HTTPException(status_code=400, detail=f"Invalid risk_tier '{risk_tier}'. Use High, Medium, or Low.")
    if split and split != "all" and split not in VALID_SPLITS:
        raise HTTPException(status_code=400, detail=f"Invalid split '{split}'. Use train, val, test, or all.")

    where_clauses = ["p.model_name = ?"]
    params: list[Any] = [PRIMARY_MODEL]

    if split and split != "all":
        where_clauses.append("t.split = ?")
        params.append(split)

    # Counts by tier before applying risk_tier/search filter
    base_where = " AND ".join(where_clauses)
    counts_by_tier = {"High": 0, "Medium": 0, "Low": 0}

    with _connect(readonly=True) as conn:
        for r in conn.execute(
            f"""
            SELECT p.risk_tier, COUNT(*) AS cnt
            FROM transactions t
            JOIN model_predictions p ON t.TransactionID = p.TransactionID
            WHERE {base_where}
            GROUP BY p.risk_tier
            """,
            params,
        ).fetchall():
            if r["risk_tier"] in counts_by_tier:
                counts_by_tier[r["risk_tier"]] = int(r["cnt"])

        if risk_tier:
            where_clauses.append("p.risk_tier = ?")
            params.append(risk_tier)
        if search and search.strip():
            cleaned = search.strip().replace("TXN-", "").replace("txn-", "")
            where_clauses.append("CAST(t.TransactionID AS TEXT) LIKE ?")
            params.append(f"%{cleaned}%")

        full_where = " AND ".join(where_clauses)
        total = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM transactions t
                JOIN model_predictions p ON t.TransactionID = p.TransactionID
                WHERE {full_where}
                """,
                params,
            ).fetchone()[0]
        )

        offset = (page - 1) * page_size
        rows = conn.execute(
            f"""
            SELECT t.TransactionID, t.TransactionAmt, t.ProductCD, t.card4, t.card6,
                   t.DeviceType, t.DeviceInfo, t.P_emaildomain, t.split, t.isFraud,
                   t.review_status, p.raw_score, p.calibrated_score, p.risk_tier,
                   gc.component_size,
                   EXISTS(
                       SELECT 1 FROM shap_explanations s
                       WHERE s.TransactionID = t.TransactionID AND s.model_name = ?
                   ) AS has_shap
            FROM transactions t
            JOIN model_predictions p ON t.TransactionID = p.TransactionID
            LEFT JOIN graph_clusters gc ON t.TransactionID = gc.TransactionID
            WHERE {full_where}
            ORDER BY p.calibrated_score DESC, t.TransactionID ASC
            LIMIT ? OFFSET ?
            """,
            [PRIMARY_MODEL, *params, page_size, offset],
        ).fetchall()

    items = [
        TransactionListItem(
            tx_id=int(r["TransactionID"]),
            amount=round(float(r["TransactionAmt"]), 2),
            product_cd=r["ProductCD"],
            card4=r["card4"],
            card6=r["card6"],
            device_type=r["DeviceType"],
            device_info=r["DeviceInfo"],
            p_emaildomain=r["P_emaildomain"],
            split=r["split"],
            is_fraud_label=int(r["isFraud"]),
            review_status=r["review_status"] or "Unreviewed",
            raw_score=round(float(r["raw_score"]), 4),
            calibrated_score=round(float(r["calibrated_score"]), 4),
            risk_tier=r["risk_tier"] or "Low",
            has_shap=bool(r["has_shap"]),
            component_size=int(r["component_size"]) if r["component_size"] is not None else None,
        )
        for r in rows
    ]
    return TransactionListResponse(
        total=total,
        page=page,
        page_size=page_size,
        counts_by_tier=counts_by_tier,
        items=items,
    )


@app.get("/api/transactions/{tx_id}", response_model=TransactionDetailResponse)
def get_transaction_detail(tx_id: int) -> TransactionDetailResponse:
    with _connect(readonly=True) as conn:
        txn = conn.execute(
            """
            SELECT TransactionID, TransactionDT, TransactionAmt, isFraud, split,
                   ProductCD, card1, card2, card4, card6, card_key, addr1,
                   P_emaildomain, R_emaildomain, DeviceType, DeviceInfo,
                   has_identity, review_status
            FROM transactions WHERE TransactionID = ?
            """,
            (tx_id,),
        ).fetchone()
        if txn is None:
            raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")

        preds = conn.execute(
            """
            SELECT model_name, raw_score, calibrated_score, risk_tier
            FROM model_predictions WHERE TransactionID = ?
            """,
            (tx_id,),
        ).fetchall()

        shap_rows = conn.execute(
            """
            SELECT rank, feature_name, feature_value, shap_value
            FROM shap_explanations
            WHERE TransactionID = ? AND model_name = ?
            ORDER BY rank ASC
            """,
            (tx_id, PRIMARY_MODEL),
        ).fetchall()

        cluster_row = conn.execute(
            """
            SELECT component_id, component_size, entity_count, max_entity_degree
            FROM graph_clusters WHERE TransactionID = ?
            """,
            (tx_id,),
        ).fetchone()

    pred_map = {r["model_name"]: dict(r) for r in preds}
    primary = pred_map.get(PRIMARY_MODEL)
    G = _get_graph()
    subgraph = export_transaction_subgraph(G, tx_id, max_nodes=28, max_neighbors_per_entity=5)

    return TransactionDetailResponse(
        tx_id=int(tx_id),
        primary_model=PRIMARY_MODEL,
        raw_score=round(float(primary["raw_score"]), 4) if primary else None,
        calibrated_score=round(float(primary["calibrated_score"]), 4) if primary else None,
        risk_tier=primary["risk_tier"] if primary else "Unknown",
        all_model_scores={
            k: round(float(v["calibrated_score"]), 4) for k, v in sorted(pred_map.items())
        },
        transaction={
            "amount": round(float(txn["TransactionAmt"]), 2),
            "dt": int(txn["TransactionDT"]),
            "product_cd": txn["ProductCD"],
            "card1": txn["card1"],
            "card2": txn["card2"],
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
            "is_fraud_label": int(txn["isFraud"]),
            "review_status": txn["review_status"] or "Unreviewed",
        },
        shap_drivers=[
            {
                "rank": int(r["rank"]),
                "feature": r["feature_name"],
                "value": round(float(r["feature_value"]), 4) if r["feature_value"] is not None else None,
                "shap_value": round(float(r["shap_value"]), 4),
                "direction": "increases_risk" if float(r["shap_value"]) >= 0 else "decreases_risk",
            }
            for r in shap_rows
        ],
        cluster=dict(cluster_row) if cluster_row else {},
        subgraph=subgraph,
    )


@app.post("/api/transactions/{tx_id}/decision", response_model=DecisionResponse)
def update_decision(tx_id: int, payload: DecisionRequest) -> DecisionResponse:
    with _connect(readonly=False) as conn:
        cur = conn.execute(
            "UPDATE transactions SET review_status = ? WHERE TransactionID = ?",
            (payload.status, tx_id),
        )
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")
        conn.commit()
    return DecisionResponse(tx_id=tx_id, review_status=payload.status)


@app.post("/api/copilot/investigate", response_model=InvestigateResponse)
def copilot_investigate(payload: InvestigateRequest) -> InvestigateResponse:
    result = investigate(payload.query, tx_id=payload.tx_id)
    return InvestigateResponse(**result)


@app.get("/api/eval/report")
def get_eval_report() -> dict[str, Any]:
    if not EVAL_REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not found. Run Phase 4 first.")
    return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
