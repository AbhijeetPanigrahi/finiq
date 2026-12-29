# Finiq — Phase-by-Phase Execution Plan

This roadmap breaks Finiq into **6 focused, verifiable phases**. We implement **one phase at a time**, verify acceptance checks, and update `NOTES.md` and `IMPLEMENTATION_LOG.md` after every phase.

---

## Phase 1: Data Pipeline, Tabular ML Baseline & SHAP

**Goals:**
- Set up the Python project structure and virtual environment.
- Load and join IEEE-CIS `train_transaction.csv` + `train_identity.csv` and create a **time-ordered / stratified 50k–100k sample** (preserving ~3.5% fraud rate, preventing data leakage).
- Clean missing values, encode categoricals, and engineer practical payment features (e.g., log amount, amount ratios, missingness flags, time-of-day features).
- Persist cleaned transaction/entity data into **SQLite** (`data/finiq.db`).
- Train and log to **MLflow (local)**:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. LightGBM (primary tabular model)
  4. Lightweight PyTorch MLP (tabular deep learning)
- Apply **probability calibration** (Platt / isotonic) and compute **SHAP explanations** for the best tabular model, caching top drivers per flagged transaction in SQLite.

**Files to Create:**
- `requirements.txt`, `.gitignore`, `.env.example`
- `src/data/prepare_data.py` (sampling, feature engineering, train/val/test split)
- `src/data/build_sqlite.py` (SQLite schema + loader)
- `src/models/train_tabular.py` (LogReg, RF, LightGBM, PyTorch MLP + MLflow logging)
- `src/models/explain_shap.py` (SHAP computation + probability calibration)
- `tests/test_data_and_models.py`

**Verification / Acceptance Checks:**
- Stratified sample preserves fraud rate (~3.5%) with zero train/test overlap.
- All 4 models run end-to-end and log PR-AUC, ROC-AUC, Precision, Recall, FPR, and Brier score to MLflow.
- Calibration curve / Brier score shows calibrated probabilities.
- Top SHAP contributors are saved and retrievable for any sample `txn_id`.

**PayPal JD Alignment:** Classical ML, deep learning (PyTorch), feature engineering, handling class imbalance, explainability (SHAP), experiment tracking (MLflow).

---

## Phase 2: Graph Features (NetworkX) & GraphSAGE (PyG)

**Goals:**
- Build an in-memory **NetworkX heterogeneous graph** connecting `transaction`, `card`, `device`, and `email_domain` nodes.
- Extract **leakage-safe graph features** (degree, shared-device count, connected component size, unique cards per device, training-only neighbor fraud rate).
- Retrain **LightGBM + Graph Features** and log the exact lift over tabular-only LightGBM.
- Build and train a **PyTorch Geometric GraphSAGE** model (locally or via a companion Colab notebook if GPU is preferred) to generate node predictions / embeddings.
- Save subgraph extraction helper functions so FastAPI and the AI agent can inspect any transaction's 1–2 hop neighborhood instantly.

**Files to Create:**
- `src/graph/build_graph.py` (NetworkX graph builder + neighborhood exporter)
- `src/graph/graph_features.py` (leakage-safe structural features)
- `src/graph/train_graphsage.py` (PyG GraphSAGE training + MLflow logging)
- `notebooks/graphsage_colab.ipynb` (optional free T4 GPU companion)
- `tests/test_graph.py`

**Verification / Acceptance Checks:**
- Graph builds cleanly with documented node/edge counts and connected-component statistics.
- Zero label leakage from validation/test nodes into training graph features.
- Ablation clearly compares: Tabular-only vs. Tabular + NetworkX Features vs. GraphSAGE.
- Neighborhood JSON exporter returns clean nodes/edges for any `txn_id`.

**PayPal JD Alignment:** Graph-based fraud detection, PyTorch Geometric / GNNs, organized fraud ring signals, controlled ablation experimentation.

---

## Phase 3: SQL Guardrails, RAG Knowledge Base & LangGraph Copilot

**Goals:**
- Author a realistic, concise **fraud investigation knowledge base** (`knowledge_base/*.md`) covering card testing, device sharing, account takeover, high-velocity anomalies, false-positive handling, and escalation SOPs.
- Build a local **RAG pipeline** using Hugging Face embeddings (`all-MiniLM-L6-v2`) and **FAISS** (or ChromaDB).
- Implement **5 deterministic tools** for the agent:
  1. `get_risk_score(txn_id)`
  2. `get_shap_explanation(txn_id)`
  3. `query_related_transactions(sql)` (strict read-only `SELECT` guardrail + row limit)
  4. `inspect_graph_cluster(txn_id)`
  5. `search_fraud_guidelines(query)`
- Build the **LangGraph Investigation Copilot** using a free-tier tool-calling LLM (Groq or Gemini API) with local Ollama / graceful fallback support.
- Enforce structured output separating **suspicious signals** from **confirmed fraud**, with citations and a human-in-the-loop recommendation.

**Files to Create:**
- `knowledge_base/card_testing_sop.md`
- `knowledge_base/device_sharing_sop.md`
- `knowledge_base/escalation_and_hitl_policy.md`
- `knowledge_base/false_positive_review_guide.md`
- `src/rag/index_kb.py` & `src/rag/retriever.py`
- `src/agent/tools.py` (5 real tools + read-only SQL guardrail)
- `src/agent/copilot.py` (LangGraph workflow + structured brief formatter)
- `tests/test_agent_tools.py`

**Verification / Acceptance Checks:**
- Read-only SQL tool blocks `INSERT`/`UPDATE`/`DELETE`/`DROP` queries.
- RAG retriever returns top relevant playbook snippets for sample queries.
- Asking *"Why was TXN-XXXX flagged?"* triggers real tool calls and returns an evidence-grounded response with tool trace, latency, and token estimate.

**PayPal JD Alignment:** Agentic AI (LangGraph), tool/function calling, RAG, vector search, SQL over structured records, safe guardrails, human-in-the-loop design.

---

## Phase 4: Evaluation, Fairness & Benchmarking Framework

**Goals:**
- Consolidate **ML evaluation**: Precision, Recall, F1, ROC-AUC, PR-AUC, FPR at fixed thresholds, Brier score, calibration curve bins.
- Run **Subgroup/Segment FPR checks** (e.g., across `card4`, device type, amount buckets) to surface disparities.
- Generate the **Graph Lift Ablation report** (Tabular-only vs. Tabular + Graph Features vs. GraphSAGE).
- Build a curated **Agent Evaluation Set** (15–20 realistic investigator queries) measuring:
  - Tool selection accuracy
  - Tool execution success rate
  - Evidence groundedness (checking cited scores, IDs, and facts against actual tool outputs)
- Measure **system latency** (per component + end-to-end) and **estimated token usage / cost**.
- Export clean JSON summaries to `data/eval/` so the FastAPI backend and Next.js dashboard display real, reproducible metrics.

**Files to Create:**
- `src/eval/evaluate_models.py` (metrics, calibration bins, segment FPR, ablation table)
- `src/eval/agent_eval_dataset.json` (curated Q&A + expected tools)
- `src/eval/evaluate_agent.py` (groundedness, tool accuracy, latency, token usage)
- `data/eval/model_report.json` & `data/eval/agent_report.json` (generated)

**Verification / Acceptance Checks:**
- All reports generate reproducibly with one command.
- Groundedness check catches intentional mismatches in unit tests.
- Dashboard-ready JSON files validate cleanly against Pydantic schemas.

**PayPal JD Alignment:** Rigorous evaluation, Responsible AI basics (calibration + segment FPR), LLM/agent evaluation (groundedness + tool accuracy), latency/cost analysis.

---

## Phase 5: FastAPI Backend & Next.js Investigator Dashboard

**Goals:**
- Build a clean **FastAPI backend** exposing typed REST endpoints:
  - `GET /health`
  - `GET /transactions` (paginated, filterable queue with risk tier & search)
  - `GET /transactions/{txn_id}` (score, metadata, SHAP values, 1–2 hop entity graph)
  - `POST /transactions/{txn_id}/decision` (human-in-the-loop review status saved to SQLite)
  - `POST /copilot/investigate` (runs LangGraph agent, returns brief + tool trace + latency/tokens)
  - `GET /eval/models` & `GET /eval/agent` (serves evaluation reports)
- Build a minimalist, modern **Next.js + TypeScript + TailwindCSS + Recharts** frontend with 4 views:
  1. Flagged Transactions Table
  2. Transaction Detail View (risk score, SHAP chart, connected-entity graph)
  3. Investigation Copilot Chat Panel (with expandable tool trace)
  4. Evaluation & Model Comparison View

**Files to Create:**
- `src/api/main.py`, `src/api/schemas.py`, `src/api/routes.py`
- `frontend/` (Next.js App Router, components, API client, charts)

**Verification / Acceptance Checks:**
- FastAPI `/docs` OpenAPI schema loads with zero errors and all endpoints pass smoke tests.
- Next.js builds cleanly (`npm run build`) with zero TypeScript errors.
- Full end-to-end flow works: filter queue → open flagged transaction → inspect SHAP & graph → ask Copilot → record human decision → view evaluation tab.

**PayPal JD Alignment:** Full-stack ML delivery, production-minded API design, clean human-facing AI product UX.

---

## Phase 6: Final QA, Documentation, Deployment & Resume Prep

**Goals:**
- Run full test suite (`pytest`) and frontend production build check.
- Polish `README.md` with architecture diagram, setup instructions, screenshots/GIF placeholders, and honest limitations.
- Prepare free-tier deployment guide (Next.js on Vercel Hobby tier; FastAPI local or free-tier option).
- Write crisp resume bullets and interview talking points derived from actual measured Finiq metrics.

**Files to Create / Update:**
- `README.md`
- `docs/interview-prep.md` (optional concise cheat sheet)
- Final updates to `NOTES.md` and `IMPLEMENTATION_LOG.md`

**Verification / Acceptance Checks:**
- Reproducible setup from scratch on a clean environment.
- Every metric quoted in `README.md` and resume bullets matches `data/eval/*.json`.
- Zero secrets or large raw datasets committed to Git.

**PayPal JD Alignment:** Engineering rigor, clear technical communication, reproducible end-to-end portfolio delivery.
