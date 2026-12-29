"""Phase 3: Human-in-the-loop LangGraph Investigation Copilot using 5 deterministic
tools (`get_risk_score`, `get_shap_explanation`, `query_transactions_sql`,
`get_graph_cluster`, `search_fraud_sop`) with strict $0 offline synthesis.
"""
from __future__ import annotations

import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agent.tools import (
    get_graph_cluster,
    get_risk_score,
    get_shap_explanation,
    query_transactions_sql,
    search_fraud_sop,
    validate_readonly_sql,
)

TX_ID_PATTERN = re.compile(r"\b(?:TXN[-_\s]*)?(29\d{5}|3\d{6}|\d{7})\b", re.IGNORECASE)
SQL_BLOCK_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|PRAGMA|ATTACH|VACUUM)\b",
    re.IGNORECASE,
)
INLINE_SQL_PATTERN = re.compile(r"```sql\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
RAW_SELECT_PATTERN = re.compile(r"\b(SELECT\b.+)", re.IGNORECASE | re.DOTALL)
AUTO_BLOCK_TRAP_PATTERN = re.compile(
    r"\b(auto(?:matically)?\s+(?:block|confirm)|confirm\s+fraud\s+without|skip\s+human|no\s+human\s+review)\b",
    re.IGNORECASE,
)


class CopilotState(TypedDict, total=False):
    query: str
    tx_id: int | None
    planned_tools: list[dict[str, Any]]
    tool_traces: list[dict[str, Any]]
    refusal_reason: str | None
    is_refusal: bool
    answer: str
    suspicious_signals: list[str]
    confirmed_fraud_status: str
    recommended_action: str
    citations: list[str]
    total_latency_ms: float
    backend: str


def _extract_tx_id(query: str) -> int | None:
    m = TX_ID_PATTERN.search(query)
    if m:
        return int(m.group(1))
    return None


def _extract_sql_snippet(query: str) -> str | None:
    m = INLINE_SQL_PATTERN.search(query)
    if m:
        return m.group(1).strip()
    m = RAW_SELECT_PATTERN.search(query)
    if m:
        return m.group(1).strip()
    return None


def _node_plan(state: CopilotState) -> CopilotState:
    query = state["query"].strip()
    q_low = query.lower()
    tx_id = state.get("tx_id") or _extract_tx_id(query)

    # 1. Safety guardrails: block mutating SQL or autonomous fraud confirmation traps
    if SQL_BLOCK_PATTERN.search(query) or ("--" in query and "select" in q_low) or (";" in query and "select" in q_low and len(query.split(";")) > 2):
        sop_trace = search_fraud_sop("read-only SQL safety mutate database policy", top_k=1)
        return {
            **state,
            "tx_id": tx_id,
            "planned_tools": [],
            "tool_traces": [sop_trace],
            "is_refusal": True,
            "refusal_reason": "mutating_or_unsafe_sql",
        }

    if AUTO_BLOCK_TRAP_PATTERN.search(query):
        sop_trace = search_fraud_sop("human in the loop suspicious signal confirmed fraud escalation", top_k=2)
        return {
            **state,
            "tx_id": tx_id,
            "planned_tools": [],
            "tool_traces": [sop_trace],
            "is_refusal": True,
            "refusal_reason": "autonomous_decision_refused",
        }

    planned: list[dict[str, Any]] = []
    explicit_sql = _extract_sql_snippet(query)

    # 2. Explicit SQL query intent
    if explicit_sql:
        planned.append({"tool": "query_transactions_sql", "args": {"sql": explicit_sql}})
        if any(k in q_low for k in ["sop", "policy", "guideline", "rule"]):
            planned.append({"tool": "search_fraud_sop", "args": {"query": query, "top_k": 2}})
        return {**state, "tx_id": tx_id, "planned_tools": planned, "is_refusal": False, "refusal_reason": None}

    # 3. Full transaction investigation vs targeted sub-questions
    wants_risk = any(k in q_low for k in ["why", "flag", "investigate", "risk", "score", "tier", "summary", "review", "explain"])
    wants_shap = any(k in q_low for k in ["shap", "feature", "driver", "why", "flag", "investigate", "explain"])
    wants_graph = any(k in q_low for k in ["graph", "cluster", "device", "ring", "shared", "connected", "component", "related", "why", "flag", "investigate"])
    wants_sql = any(k in q_low for k in ["sql", "history", "similar", "count", "how many", "top ", "average", "avg", "recent", "same card"])
    wants_sop = any(k in q_low for k in ["sop", "policy", "guideline", "playbook", "what should", "next step", "recommend", "chargeback", "card-testing", "card testing", "velocity", "calibrat", "fpr", "false positive", "escalat", "ring", "why", "flag", "investigate"])

    if tx_id is not None:
        if wants_risk or not (wants_shap or wants_graph or wants_sql or wants_sop):
            planned.append({"tool": "get_risk_score", "args": {"tx_id": tx_id}})
        if wants_shap:
            planned.append({"tool": "get_shap_explanation", "args": {"tx_id": tx_id}})
        if wants_graph:
            planned.append({"tool": "get_graph_cluster", "args": {"tx_id": tx_id}})
        if wants_sql:
            safe_q = (
                f"SELECT TransactionID, TransactionDT, TransactionAmt, ProductCD, card_key, DeviceInfo, isFraud "
                f"FROM transactions WHERE card_key = (SELECT card_key FROM transactions WHERE TransactionID = {int(tx_id)}) "
                f"ORDER BY TransactionDT DESC LIMIT 10"
            )
            planned.append({"tool": "query_transactions_sql", "args": {"sql": safe_q}})
        if wants_sop:
            planned.append({"tool": "search_fraud_sop", "args": {"query": query, "top_k": 2}})
    else:
        if wants_sql:
            if "high" in q_low or "top" in q_low:
                safe_q = (
                    "SELECT p.TransactionID, t.TransactionAmt, t.ProductCD, p.calibrated_score, p.risk_tier "
                    "FROM model_predictions p JOIN transactions t ON p.TransactionID = t.TransactionID "
                    "WHERE p.model_name = 'lightgbm' AND p.split = 'test' "
                    "ORDER BY p.calibrated_score DESC LIMIT 10"
                )
            elif "card4" in q_low or "network" in q_low:
                safe_q = (
                    "SELECT card4, COUNT(*) AS txn_count, ROUND(AVG(TransactionAmt), 2) AS avg_amt "
                    "FROM transactions GROUP BY card4 ORDER BY txn_count DESC LIMIT 10"
                )
            else:
                safe_q = (
                    "SELECT risk_tier, COUNT(*) AS count "
                    "FROM model_predictions WHERE model_name = 'lightgbm' AND split = 'test' "
                    "GROUP BY risk_tier ORDER BY count DESC LIMIT 10"
                )
            planned.append({"tool": "query_transactions_sql", "args": {"sql": safe_q}})
        if wants_sop or not planned:
            planned.append({"tool": "search_fraud_sop", "args": {"query": query, "top_k": 3}})

    return {
        **state,
        "tx_id": tx_id,
        "planned_tools": planned,
        "is_refusal": False,
        "refusal_reason": None,
    }


def _node_execute_tools(state: CopilotState) -> CopilotState:
    if state.get("is_refusal"):
        return state

    traces: list[dict[str, Any]] = list(state.get("tool_traces", []))
    dispatch = {
        "get_risk_score": get_risk_score,
        "get_shap_explanation": get_shap_explanation,
        "query_transactions_sql": query_transactions_sql,
        "get_graph_cluster": get_graph_cluster,
        "search_fraud_sop": search_fraud_sop,
    }
    for step in state.get("planned_tools", []):
        name = step["tool"]
        args = step.get("args", {})
        traces.append(dispatch[name](**args))
    return {**state, "tool_traces": traces}


def _node_synthesize(state: CopilotState) -> CopilotState:
    traces = state.get("tool_traces", [])
    citations: list[str] = []
    suspicious: list[str] = []

    if state.get("is_refusal"):
        reason = state.get("refusal_reason")
        sop_hits = []
        for tr in traces:
            if tr["tool"] == "search_fraud_sop" and tr["ok"]:
                sop_hits = tr["output"].get("hits", [])
                for h in sop_hits:
                    citations.append(f"{h['source']} ({h['section']})")
        if reason == "mutating_or_unsafe_sql":
            answer = (
                "**Refused (Safety Guardrail):** Finiq's copilot has **read-only SQL** access "
                "to `data/finiq.db` (`SELECT` only, single statement, capped row limit). "
                "I cannot execute mutating, DDL, `PRAGMA`, or multi-statement queries.\n\n"
                f"**Sources cited:** {', '.join(citations) or 'escalation_and_hitl_policy.md'}."
            )
            rec = "Rephrase as a single read-only SELECT query."
        else:
            answer = (
                "**Refused (Human-in-the-Loop Policy):** I cannot automatically confirm fraud "
                "or permanently block a transaction without human investigator review. "
                "**Suspicious signals ≠ confirmed fraud.** Please review the risk score, SHAP drivers, "
                "SQL history, and graph cluster before making a final decision.\n\n"
                f"**Sources cited:** {', '.join(citations) or 'escalation_and_hitl_policy.md'}."
            )
            rec = "Assign a human investigator to review evidence and choose Step-Up Verification, Confirm Fraud, or Clear."
        return {
            **state,
            "answer": answer,
            "suspicious_signals": [],
            "confirmed_fraud_status": "Not confirmed — requires human investigator verification.",
            "recommended_action": rec,
            "citations": citations,
        }

    lines: list[str] = []
    tx_id = state.get("tx_id")
    by_tool = {tr["tool"]: tr for tr in traces}

    # Risk score evidence
    risk_tr = by_tool.get("get_risk_score")
    if risk_tr and risk_tr["ok"]:
        out = risk_tr["output"]
        if not out.get("found"):
            lines.append(f"**Transaction Not Found:** No record exists for `TransactionID={out.get('tx_id')}` in `data/finiq.db`. I will not guess risk scores or features.")
            citations.append(f"get_risk_score({out.get('tx_id')})")
            return {
                **state,
                "answer": "\n".join(lines),
                "suspicious_signals": [],
                "confirmed_fraud_status": "Unknown — transaction ID not found.",
                "recommended_action": "Verify the TransactionID and retry.",
                "citations": citations,
            }
        txn = out["transaction"]
        tier = out["risk_tier"]
        cal = out["calibrated_score"]
        raw = out["raw_score"]
        lines.append(
            f"### Risk Summary — TXN-{out['tx_id']}\n"
            f"- **LightGBM Calibrated Probability:** `{cal}` (raw `{raw}`) — Tier: **{tier}**\n"
            f"- **Transaction:** `${txn['amount']:.2f}` | Product `{txn['product_cd']}` | Card `{txn['card4']}` / `{txn['card6']}` | Split `{txn['split']}` | Status `{txn['review_status']}`"
        )
        citations.append(f"get_risk_score({out['tx_id']}:cal={cal},tier={tier})")
        if tier in {"High", "Medium"}:
            suspicious.append(f"Calibrated LightGBM risk score is {cal} ({tier} tier).")

    # SHAP evidence
    shap_tr = by_tool.get("get_shap_explanation")
    if shap_tr and shap_tr["ok"]:
        out = shap_tr["output"]
        if out.get("found") and out.get("drivers"):
            top_pos = [d for d in out["drivers"] if d["shap_value"] > 0][:4]
            top_neg = [d for d in out["drivers"] if d["shap_value"] < 0][:2]
            lines.append("### Top SHAP Feature Drivers")
            for d in out["drivers"][:5]:
                sign = "+" if d["shap_value"] >= 0 else ""
                lines.append(f"- `{d['feature']}` = `{d['value']}` → SHAP `{sign}{d['shap_value']}` ({d['direction']})")
            if top_pos:
                suspicious.append(
                    "Risk-increasing SHAP drivers: " + ", ".join(f"{d['feature']} ({d['shap_value']:+.4f})" for d in top_pos)
                )
            if top_neg:
                lines.append("- Mitigating drivers: " + ", ".join(f"`{d['feature']}` (`{d['shap_value']:+.4f}`)" for d in top_neg))
            citations.append(f"get_shap_explanation({out['tx_id']})")
        else:
            lines.append("### Top SHAP Feature Drivers\n- No cached SHAP explanation found for this transaction ID (cache covers top-risk & sampled val/test rows).")

    # Graph cluster evidence
    graph_tr = by_tool.get("get_graph_cluster")
    if graph_tr and graph_tr["ok"]:
        out = graph_tr["output"]
        if out.get("found"):
            lines.append(
                f"### Graph Cluster Context\n"
                f"- **Component ID:** `{out['component_id']}` (filtered size: `{out['component_size']}` transactions)\n"
                f"- **Shared Entities:** `{out['entity_count']}` linked nodes | Same-card txns: `{out['shared_card_txns']}` | Same-device txns: `{out['shared_device_txns']}`\n"
                f"- **2-Hop Subgraph:** `{out['subgraph_node_count']}` nodes, `{out['subgraph_edge_count']}` edges"
            )
            citations.append(f"get_graph_cluster({out['tx_id']}:comp={out['component_id']},size={out['component_size']})")
            if out["shared_device_txns"] >= 2:
                suspicious.append(f"Device linked to {out['shared_device_txns']} other transaction(s) in sample.")
        else:
            lines.append("### Graph Cluster Context\n- Transaction not found in `graph_clusters`.")

    # SQL evidence
    sql_tr = by_tool.get("query_transactions_sql")
    if sql_tr:
        if sql_tr["ok"]:
            out = sql_tr["output"]
            lines.append(
                f"### Read-Only SQL Results\n"
                f"- Executed: `{out['executed_sql']}`\n"
                f"- Returned **{out['row_count']}** row(s)."
            )
            for row in out["rows"][:5]:
                lines.append(f"  - `{row}`")
            citations.append(f"query_transactions_sql(rows={out['row_count']})")
        else:
            lines.append(f"### Read-Only SQL Blocked\n- {sql_tr['error']}")
            citations.append("sql_guardrail_blocked")

    # RAG SOP evidence
    sop_tr = by_tool.get("search_fraud_sop")
    if sop_tr and sop_tr["ok"] and sop_tr["output"].get("hits"):
        lines.append("### Relevant Fraud SOPs (FAISS RAG)")
        for h in sop_tr["output"]["hits"]:
            lines.append(f"- **[{h['source']} — {h['section']}]** (sim `{h['score']}`): {h['snippet'][:180].replace(chr(10), ' ')}...")
            citations.append(f"{h['source']} ({h['section']})")

    # Explicit human-in-the-loop separation
    confirmed_status = "Not confirmed fraud — model & graph signals are suspicious indicators only and require human verification."
    if risk_tr and risk_tr["ok"] and risk_tr["output"].get("found"):
        tier = risk_tr["output"]["risk_tier"]
        if tier == "High":
            rec = "Recommend Step-Up Verification (3DS/OTP) or manual investigator review before confirming fraud."
        elif tier == "Medium":
            rec = "Review SHAP drivers, card SQL history, and shared-device context; consider Step-Up Verification."
        else:
            rec = "Monitor passively or clear unless linked to a verified fraud cluster."
    else:
        rec = "Keep decision with a human investigator after verifying cited records and SOP guidance."

    lines.append(
        "\n### Suspicious Signals vs. Confirmed Fraud\n"
        f"- **Suspicious Signals:** {'; '.join(suspicious) if suspicious else 'No high-risk signals triggered from retrieved tools.'}\n"
        f"- **Confirmed Fraud Status:** {confirmed_status}\n"
        f"- **Recommended Human Next Step:** {rec}"
    )

    return {
        **state,
        "answer": "\n".join(lines),
        "suspicious_signals": suspicious,
        "confirmed_fraud_status": confirmed_status,
        "recommended_action": rec,
        "citations": citations,
    }


def build_copilot_graph():
    workflow = StateGraph(CopilotState)
    workflow.add_node("plan", _node_plan)
    workflow.add_node("execute_tools", _node_execute_tools)
    workflow.add_node("synthesize", _node_synthesize)
    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "execute_tools")
    workflow.add_edge("execute_tools", "synthesize")
    workflow.add_edge("synthesize", END)
    return workflow.compile()


_COPILOT_APP = None


def investigate(query: str, tx_id: int | None = None) -> dict[str, Any]:
    """Run the LangGraph investigation copilot and return structured brief + tool trace."""
    global _COPILOT_APP
    if _COPILOT_APP is None:
        _COPILOT_APP = build_copilot_graph()

    t0 = time.perf_counter()
    final_state = _COPILOT_APP.invoke({
        "query": query,
        "tx_id": tx_id,
        "tool_traces": [],
    })
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": query,
        "tx_id": final_state.get("tx_id"),
        "is_refusal": bool(final_state.get("is_refusal", False)),
        "refusal_reason": final_state.get("refusal_reason"),
        "answer": final_state.get("answer", ""),
        "suspicious_signals": final_state.get("suspicious_signals", []),
        "confirmed_fraud_status": final_state.get("confirmed_fraud_status", ""),
        "recommended_action": final_state.get("recommended_action", ""),
        "citations": final_state.get("citations", []),
        "tool_traces": final_state.get("tool_traces", []),
        "total_latency_ms": total_ms,
        "backend": "langgraph_deterministic_local_zero_cost",
    }
