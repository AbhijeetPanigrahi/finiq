"""Pydantic response & request schemas for the Finiq FastAPI backend."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    database_exists: bool
    eval_report_exists: bool
    total_transactions: int
    primary_model: str


class TransactionListItem(BaseModel):
    tx_id: int
    amount: float
    product_cd: str | None = None
    card4: str | None = None
    card6: str | None = None
    device_type: str | None = None
    device_info: str | None = None
    p_emaildomain: str | None = None
    split: str
    is_fraud_label: int
    review_status: str
    raw_score: float
    calibrated_score: float
    risk_tier: str
    has_shap: bool
    component_size: int | None = None


class TransactionListResponse(BaseModel):
    total: int
    page: int
    page_size: int
    counts_by_tier: dict[str, int]
    items: list[TransactionListItem]


class ShapDriver(BaseModel):
    rank: int
    feature: str
    value: float | None = None
    shap_value: float
    direction: str


class SubgraphNode(BaseModel):
    id: str
    type: str
    label: str
    degree: int
    is_center: bool
    amount: float | None = None
    split: str | None = None


class SubgraphEdge(BaseModel):
    source: str
    target: str
    type: str


class SubgraphData(BaseModel):
    center: str
    nodes: list[SubgraphNode]
    edges: list[SubgraphEdge]


class TransactionDetailResponse(BaseModel):
    tx_id: int
    primary_model: str
    raw_score: float | None = None
    calibrated_score: float | None = None
    risk_tier: str
    all_model_scores: dict[str, float]
    transaction: dict[str, Any]
    shap_drivers: list[ShapDriver]
    cluster: dict[str, Any]
    subgraph: SubgraphData


class DecisionRequest(BaseModel):
    status: Literal["Unreviewed", "Step-Up Verification", "Confirm Fraud", "Cleared"]


class DecisionResponse(BaseModel):
    tx_id: int
    review_status: str


class InvestigateRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    tx_id: int | None = None


class ToolTraceItem(BaseModel):
    tool: str
    input: dict[str, Any]
    ok: bool
    error: str | None = None
    latency_ms: float
    output: dict[str, Any]


class InvestigateResponse(BaseModel):
    query: str
    tx_id: int | None = None
    is_refusal: bool
    refusal_reason: str | None = None
    answer: str
    suspicious_signals: list[str]
    confirmed_fraud_status: str
    recommended_action: str
    citations: list[str]
    tool_traces: list[ToolTraceItem]
    total_latency_ms: float
    backend: str
