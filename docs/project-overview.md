# Finiq — Project Overview

**Finiq** *(Finance + Intelligence)* is an end-to-end, zero-cost, portfolio-ready **Graph-Aware Fraud Detection & AI Investigation Copilot** designed for modern payment risk teams and aligned with the **PayPal Machine Learning, AI Intern (R0139940)** role.

It complements retrieval-focused projects (like RecallBridge AI) by demonstrating the full modern AI/ML lifecycle inside one cohesive system: **tabular ML, deep learning, graph neural networks (GNNs), explainable AI (SHAP), SQL analytics, RAG, tool-calling agentic workflows (LangGraph), rigorous evaluation, and a full-stack investigator dashboard**.

---

## 1. The Real-World Problem

Online payment platforms process millions of transactions daily. Fraud teams face two connected bottlenecks:

1. **Detection is rarely single-row:** Classic fraud models inspect one transaction at a time (amount, time, card type). However, organized fraud rings share devices, email domains, billing addresses, and card networks across *multiple* seemingly normal transactions.
2. **Triage is slow and opaque:** Flagging a transaction as "risk score 0.87" is not enough for a human investigator or analyst. They need to answer *why* it was flagged, what related entities are connected to it, what past transactions look like, and which internal policy applies—all quickly and with zero hallucinated claims.

**Finiq solves both problems in one loop:**
- It **detects** suspicious transactions using tabular ML, graph-derived features, and a GraphSAGE GNN.
- It **explains & investigates** every alert through an evidence-grounded LangGraph AI copilot that cites SHAP values, live SQL queries, graph neighborhoods, and fraud investigation guidelines.
- It **keeps humans in the loop** by clearly separating *suspicious signals* from *confirmed fraud* so investigators make the final call.

---

## 2. Dataset & Budget Principles

- **Dataset:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/c/ieee-fraud-detection) — joined `transaction` + `identity` tables.
- **Prototype Sampling:** Stratified sample of **50,000–100,000 rows** (preserving the real ~3.5% fraud rate) so everything trains smoothly locally or on a free Google Colab T4 GPU.
- **Strict $0 Budget:** Every library, model, database, vector store, and API tier is free (no credit-card-gated hosting, no paid LLM APIs, no paid Neo4j Aura).

---

## 3. Core Features (Realistic & Implementable)

### A. Fraud Detection Engine (Tabular ML & Deep Learning)
- Trains and compares four models on the exact same stratified split:
  1. **Logistic Regression** (interpretable baseline)
  2. **Random Forest** (bagging tree benchmark)
  3. **LightGBM** (gradient-boosted trees — strong tabular baseline; XGBoost optional comparison)
  4. **Lightweight PyTorch MLP** (tabular deep learning baseline)
- Outputs **calibrated fraud probabilities** (via Platt scaling / isotonic regression) instead of raw uncalibrated scores.
- Generates **local and global SHAP explanations** showing which features pushed a specific transaction's risk score up or down.

### B. Graph-Based Fraud Detection
- Builds an in-memory **heterogeneous transaction-entity graph** using **NetworkX**:
  - **Node types:** `transaction`, `card/account`, `device`, `email_domain` (and optional `address/billing` key).
  - **Edge types:** `transaction ↔ card`, `transaction ↔ device`, `transaction ↔ email_domain`, plus derived shared-identifier links.
- Extracts **leakage-safe graph features** (degree, shared-device count, connected component size, neighbor historical fraud rate computed strictly from the training window/fold).
- Trains a **GraphSAGE** model using **PyTorch Geometric (PyG)** and runs an explicit ablation study comparing:
  - Tabular-only vs. Tabular + NetworkX Graph Features vs. GraphSAGE (or Tabular + GraphSAGE embeddings).

### C. AI Investigation Copilot (LangGraph Agent)
- Investigators ask natural-language questions such as:
  - *"Why was transaction TXN-1042 flagged?"*
  - *"Are there other transactions sharing this device or email domain?"*
  - *"What does our policy say about rapid card-testing on a shared device?"*
- A **LangGraph state-machine agent** calls five real, deterministic Python tools:
  1. `get_risk_score(txn_id)` — fetches calibrated risk score & risk tier from model outputs / SQLite.
  2. `get_shap_explanation(txn_id)` — returns top positive and negative SHAP drivers.
  3. `query_related_transactions(sql_or_params)` — runs safe, read-only SQLite SQL queries for related transaction history.
  4. `inspect_graph_cluster(txn_id)` — inspects connected entities, component size, and neighbor links in NetworkX.
  5. `search_fraud_guidelines(query)` — retrieves relevant investigation SOPs/playbooks via RAG (FAISS/ChromaDB + Hugging Face embeddings).
- Produces a structured investigation brief with **Evidence Cited**, **Suspicious Signals vs. Confirmed Fraud**, **Policy Guidance**, and **Recommended Next Step for Human Investigator**.

### D. Evaluation & Benchmarking Framework
- **ML Quality:** Precision, Recall, F1, ROC-AUC, **PR-AUC** (primary metric for imbalanced fraud data), False-Positive Rate (FPR) at operational thresholds.
- **Responsible AI:** **Probability Calibration** (Brier score & reliability curve) + **Subgroup/Segment FPR check** (e.g., across card network `card4`, device type, or transaction amount buckets).
- **Graph Lift:** Side-by-side ablation table quantifying metric gains from graph features and GraphSAGE.
- **Agent Evaluation:** Curated golden test set of investigation prompts scoring **tool-selection accuracy**, **tool execution success**, and **evidence groundedness** (checking that cited numbers/IDs match actual tool outputs).
- **System Efficiency:** Per-request latency breakdown (ML inference, SQL, graph lookup, RAG, LLM call) and estimated inference cost (token counts on free-tier API vs. local Ollama).

### E. Minimalist Investigator Dashboard (Next.js)
1. **Flagged Transactions Queue:** Sortable, filterable table with risk scores, tier badges, amount, card/device summary, and status (`Needs Review`, `Escalated`, `Cleared`).
2. **Transaction Detail View:**
   - Risk score breakdown & calibrated probability.
   - Interactive **SHAP feature contribution chart** (Recharts).
   - **Connected-entity graph visualization** (lightweight SVG/canvas network showing the transaction, shared cards, devices, and email domains).
3. **AI Investigation Copilot Panel:** Interactive chat interface displaying the agent's cited tool calls, retrieved policy snippets, and structured human-in-the-loop summary.
4. **Evaluation & Model Comparison View:** PR-AUC/FPR comparison charts, calibration curve, graph ablation table, segment FPR breakdown, and agent evaluation metrics.

---

## 4. Unique Selling Proposition (USP)

Why Finiq stands out from a typical Kaggle fraud notebook or a generic RAG chatbot:

| Typical Portfolio Project | Finiq |
| :--- | :--- |
| Trains XGBoost in one notebook and prints AUC | Full **multi-model benchmark** (LogReg, RF, LightGBM, PyTorch MLP, GraphSAGE) tracked in MLflow |
| Ignores class imbalance & calibration | Uses **PR-AUC, threshold-based FPR, probability calibration, and segment FPR checks** |
| Treats transactions independently | Adds **graph intelligence** (NetworkX features + GraphSAGE) with measured ablation lift |
| Standalone chatbot that may hallucinate | **Tool-grounded LangGraph agent** querying real SQL, SHAP, graph, and RAG policy sources |
| No evaluation of the AI agent | Curated test set measuring **groundedness, tool accuracy, latency, and token cost** |
| CLI-only or Streamlit mock | Clean **FastAPI + Next.js** investigator dashboard designed for real human-in-the-loop triage |

---

## 5. Overall Architecture

### A. Technical Architecture (Data & Request Flow)

```mermaid
flowchart TD
    A["IEEE-CIS Dataset (50k-100k stratified sample)"] --> B["Preprocessing & Feature Engineering"]
    B --> C["SQLite Database (transactions, entities, predictions, SHAP)"]
    B --> D["NetworkX Entity Graph (txn, card, device, email_domain)"]
    B --> E["Tabular ML Models (LogReg, RF, LightGBM, PyTorch MLP)"]
    D --> F["Graph Features + PyTorch Geometric GraphSAGE"]
    E --> G["Calibration & SHAP Explainer"]
    F --> G
    G --> C
    E --> H["MLflow (Local Experiment Tracking)"]
    F --> H
    I["Fraud Investigation SOPs (Markdown)"] --> J["HF Embeddings + FAISS/ChromaDB"]
    C --> K["FastAPI Backend"]
    D --> K
    J --> K
    K --> L["LangGraph Investigation Agent (Groq/Gemini Free Tier + Ollama Fallback)"]
    L --> K
    K --> M["Next.js + TypeScript + TailwindCSS + Recharts Dashboard"]
```

### B. User Perspective (Investigator Workflow)

1. **Triage the Queue:** The investigator opens Finiq's **Flagged Transactions** dashboard, filters by high risk (`>= 0.70`) or card type, and sees prioritized alerts ranked by calibrated fraud probability.
2. **Inspect the Alert:** Clicking `TXN-1042` opens the **Transaction Detail View**:
   - The **SHAP chart** immediately shows the top drivers (e.g., unusual transaction amount, new device, missing email match).
   - The **Entity Graph** reveals that the same device ID is linked to 4 other flagged cards within the last few days.
3. **Ask the Copilot:** The investigator types *"Why was TXN-1042 flagged and what should I check next?"*
   - The **LangGraph Copilot** runs its real tools (risk score, SHAP, SQL history, graph cluster, RAG policy guide) and shows a transparent tool trace.
   - It replies with a concise brief separating **verified suspicious signals** from **unconfirmed fraud**, citing exact transaction IDs, SQL counts, and policy sections.
4. **Decide (Human-in-the-Loop):** The investigator reviews the evidence and marks the case (`Confirm Fraud`, `Request Step-Up Verification`, or `Clear as False Positive`).
5. **Audit the System:** Tech leads open the **Evaluation & Comparison** tab to inspect model PR-AUC, calibration curves, graph lift ablation, segment FPR checks, and agent groundedness/latency metrics.
