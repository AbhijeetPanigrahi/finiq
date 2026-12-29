# Finiq — Living Learning Notes

Plain-English notes updated after every task or phase. Covers **what we built, why it matters, key concepts learned, and interview takeaways**.

---

## Entry 0 — Documentation & Architecture Setup
**Date:** 2026-12-27

### What We Did
- Defined **Finiq** *(Finance + Intelligence)*, a zero-cost, end-to-end **Graph-Aware Fraud Detection & AI Investigation Copilot** tailored to the **PayPal Machine Learning, AI Intern (R0139940)** role.
- Created our complete documentation blueprint before writing a single line of code:
  - [`docs/project-overview.md`](docs/project-overview.md) — problem, features, USP, technical & user architectures.
  - [`docs/glossary.md`](docs/glossary.md) — interview-ready glossary with Finiq-specific examples.
  - [`docs/tech-stack.md`](docs/tech-stack.md) — locked $0 stack with free local fallbacks.
  - [`docs/execution-plan.md`](docs/execution-plan.md) — 6-phase roadmap with acceptance checks and JD mapping.
  - [`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md) — technical log for commands, files, metrics, bugs, and fixes.

### Why It Matters
Planning documentation first avoids messy rework, keeps scope realistic on a **$0 budget**, and gives us a clear blueprint showing *why* every piece (tabular ML, graphs, RAG, LangGraph, SQL, evaluation, UI) belongs together.

### Key Concepts Learned
- **Why fraud isn't just single-row classification:** Organized fraud rings reuse devices, cards, and email domains across transactions—that's why adding a graph layer gives extra signal over tabular-only models.
- **Why an investigator needs a tool-using agent, not a plain chatbot:** A plain LLM can guess numbers or invent policies. A LangGraph agent calls real SQL, SHAP, graph, and RAG tools and separates *suspicious signals* from *confirmed fraud* so a human investigator makes the final decision.

### Interview Takeaway
> *"Before writing code for Finiq, I locked down a zero-cost architecture covering the full payment risk loop: imbalanced tabular ML with probability calibration and SHAP, NetworkX/GraphSAGE fraud-ring detection measured via ablation, and a read-only SQL + RAG + LangGraph investigation copilot evaluated for groundedness, tool accuracy, latency, and cost."*

---
*(Future phase entries will be appended below automatically as we build.)*

---

## Entry 1 — Phase 1: Data Pipeline, Tabular ML Baseline & SHAP
**Date:** 2026-12-28

### What We Built
- Created the Python virtual environment (`.venv`), `requirements.txt`, `.gitignore`, and `.env.example`.
- Built [`src/data/prepare_data.py`](src/data/prepare_data.py) to load IEEE-CIS raw CSVs, left-join `transaction` + `identity`, take a **50,000-row time-ordered stratified sample** (preserving the ~3.50% fraud rate), engineer payment features (`log_amt`, `amt_decimal`, `txn_hour`, `txn_day`, `has_identity`, `email_match`, train-only card amount ratios/z-scores), and split chronologically into **35,000 train / 7,500 val / 7,500 test**.
- Built [`src/data/build_sqlite.py`](src/data/build_sqlite.py) to initialize `data/finiq.db` with indexed tables (`transactions`, `model_predictions`, `shap_explanations`, `model_metrics`).
- Built [`src/models/train_tabular.py`](src/models/train_tabular.py) to train and log 4 models to local MLflow (`sqlite:///mlruns/mlflow.db`):
  - **LightGBM** *(best)*: PR-AUC `0.4778` | ROC-AUC `0.8703` | Precision `0.537` | Recall `0.432` | FPR `0.0137` | Brier `0.0241`
  - **Random Forest**: PR-AUC `0.4615` | ROC-AUC `0.8580` | Precision `0.617` | Recall `0.376` | FPR `0.0086` | Brier `0.0482`
  - **PyTorch MLP**: PR-AUC `0.4088` | ROC-AUC `0.8430` | Precision `0.508` | Recall `0.380` | FPR `0.0135` | Brier `0.2120`
  - **Logistic Regression**: PR-AUC `0.3201` | ROC-AUC `0.8370` | Precision `0.202` | Recall `0.459` | FPR `0.0665` | Brier `0.2325`
- Built [`src/models/explain_shap.py`](src/models/explain_shap.py) to apply **isotonic probability calibration** (slashing Brier score for weighted models from `0.2325 → 0.0311` on Logistic Regression and `0.2120 → 0.0268` on PyTorch MLP), assign risk tiers (`Low`/`Medium`/`High`), and cache top-8 **SHAP** drivers for 2,000 transactions in SQLite.
- Verified everything with `pytest` (`5 passed in 0.98s`).

### Why It Matters
- A **strict chronological split** prevents future data from leaking into training, giving honest offline numbers.
- **PR-AUC** (`0.4778` on LightGBM vs `0.3201` on Logistic Regression) exposes real model differences that raw accuracy would hide on a 3.5% fraud dataset.
- **Calibration** turns distorted scores (especially from class-weighted models) into meaningful risk probabilities investigators can trust.

### Key Concepts Learned
- **Debugging early stopping:** Our first LightGBM run used `scale_pos_weight=27.5` with default logloss early stopping, stopping prematurely at `0.5s` (`PR-AUC 0.2591`). Monitoring `average_precision` without extreme weighting fixed it immediately (`PR-AUC 0.4778`, `3.0s`).
- **Top fraud drivers (global SHAP):** `C13`, `txn_day`, `card6`, `C14`, `V91`, `C11`, `card1`, `TransactionAmt`, `V317`, `V258`.

### Interview Takeaway
> *"In Phase 1 of Finiq, I built a leakage-safe 50K chronological IEEE-CIS pipeline and benchmarked 4 models in MLflow. When class-weighted models produced distorted probabilities (Brier ~0.21–0.23), isotonic calibration brought them down to ~0.027–0.031, while tuned LightGBM led at 0.4778 PR-AUC and 1.37% FPR with cached SHAP explanations in SQLite."*

---

## Entry 2 — Phase 2: NetworkX Entity Graph, Leakage-Safe Features & GraphSAGE
**Date:** 2026-12-28

### What We Built
- Built [`src/graph/build_graph.py`](src/graph/build_graph.py) to construct the NetworkX heterogeneous entity graph (`56,910` nodes, `158,392` edges) connecting `50,000` transactions to clean shared entities (`card_key`, `addr1`, `DeviceInfo`, `P_emaildomain`, `R_emaildomain`).
  - Excluded mega-hubs (degree > `200`, e.g. `gmail.com`) when computing connected components (`17,424` components, `69.1%` of transactions in multi-transaction components).
  - Saved `graph_clusters` table (`50,000` rows) in `data/finiq.db` and `export_transaction_subgraph()` for FastAPI, Next.js, and LangGraph tools.
- Built [`src/graph/graph_features.py`](src/graph/graph_features.py) to generate **18 strictly leakage-safe graph features**:
  - Causal (past-only) entity degrees and cross-entity sharing counts (`card_unique_devices`, `device_unique_cards`, `card_unique_emails`, `device_unique_emails`).
  - **5-fold Stratified OOF** train-only smoothed neighbor fraud rates (never reading val/test labels!).
- Trained **LightGBM + Graph Features** and **GraphSAGE** (exact Hamilton et al. 2017 mean-aggregator implemented in pure PyTorch `index_add_` over `50,000` nodes and `179,382` directed sparse edges) and logged both to local MLflow (`finiq-phase2-graph`).
- Wrote [`tests/test_graph.py`](tests/test_graph.py), including an automated **zero-label-leakage test** proving flipping all val/test labels produces byte-for-byte identical graph features.

### Ablation Results (Chronological Test Split, 7,500 Rows)
- **Phase 1 `lightgbm` (tabular-only):** PR-AUC `0.4778` | ROC-AUC `0.8703` | FPR `0.0137` | Cal Brier `0.0243`
- **Phase 2 `lightgbm_graph` (tabular + 18 graph features):** PR-AUC `0.4706` | ROC-AUC `0.8684` | FPR `0.0140` | Cal Brier `0.0247` (`-0.0072` vs. tabular-only)
- **Phase 2 `graphsage` (2-layer MeanSAGE):** PR-AUC `0.2965` | ROC-AUC `0.7909` | FPR `0.0257` | Cal Brier `0.0306` (`-0.1813` vs. tabular-only)

### Key Concepts Learned & Honest Analysis
- **Leave-one-out trap:** Initial leave-one-out train target encoding inverted rare entity labels (`PR-AUC 0.1683`). Switching to **5-fold Stratified OOF** inside `train` immediately fixed it (`PR-AUC 0.4706`).
- **PyTorch 2.16 vs PyG 2.8.1:** `torch 2.16` removed `torch.jit.script`, breaking `torch_geometric`'s eager import. Implementing `MeanSAGEConv` directly in pure PyTorch (`index_add_`) kept training fast (`23s` CPU), clean, and mathematically identical to PyG `SAGEConv(aggr='mean')`.
- **Why tabular LightGBM edged out GraphSAGE & graph features on 50K:** On an 8.5% chronological subsample, cross-month entity overlap is sparse, and naive mean-aggregation across neighbors oversmooths sharp numeric fraud thresholds. Still, the graph layer provides **crucial structural context** for human investigators and the Phase 3 AI copilot!

### Interview Takeaway
> *"In Phase 2, I caught and fixed leave-one-out target inversion in my graph features using 5-fold OOF encoding and added an automated zero-leakage test flipping val/test labels. On the 50K chronological subsample, LightGBM+Graph (0.4706 PR-AUC) and MeanSAGE (0.2965) did not beat tabular LightGBM (0.4778) due to sparse cross-month entity overlap and GNN oversmoothing—an honest finding that motivates pairing GBDT risk scoring with graph neighborhood context in the investigation copilot."*

---

## Entry 3 — Phase 3: Fraud Knowledge Base, FAISS RAG, Read-Only SQL & 5-Tool LangGraph Copilot
**Date:** 2026-12-28

### What We Built
- Authored **5 concise fraud investigation SOPs** in `knowledge_base/` (`chargeback_and_dispute_signals.md`, `card_testing_and_velocity_sop.md`, `device_sharing_and_fraud_rings_sop.md`, `calibration_and_fpr_caveats.md`, `escalation_and_hitl_policy.md`).
- Built [`src/rag/index_kb.py`](src/rag/index_kb.py) and [`src/rag/retriever.py`](src/rag/retriever.py) to index **16 section chunks** into a local **FAISS (`IndexFlatIP`)** vector store using fast, strictly $0 offline TF-IDF + SVD L2-normalized embeddings.
- Built [`src/agent/tools.py`](src/agent/tools.py) with a dual-layer **read-only SQL guardrail** (regex validation blocking mutations/DDL/`PRAGMA`/comments/multi-statements + capped `LIMIT 50` + SQLite URI `?mode=ro`) and **5 deterministic tools**:
  1. `get_risk_score(tx_id)` — calibrated LightGBM score, tier, metadata, and all-model comparison
  2. `get_shap_explanation(tx_id)` — cached top-8 SHAP drivers from Phase 1
  3. `query_transactions_sql(sql)` — guarded read-only SQLite execution
  4. `get_graph_cluster(tx_id)` — component size, shared entities, and 2-hop subgraph summary from Phase 2
  5. `search_fraud_sop(query)` — FAISS RAG retrieval with source/section citations
- Built [`src/agent/copilot.py`](src/agent/copilot.py) as a **human-in-the-loop LangGraph `StateGraph`** (`plan → execute_tools → synthesize`) that separates **suspicious signals** from **confirmed fraud**, records structured tool traces with latency, and refuses write-SQL or autonomous-blocking traps cleanly at $0 cost (no LLM API key required).
- Built and ran [`src/eval/evaluate_phase3_agent.py`](src/eval/evaluate_phase3_agent.py) on **20 diverse investigator queries** (`data/eval/phase3_agent_eval.json`).
- Verified with [`tests/test_agent_phase3.py`](tests/test_agent_phase3.py) — **`15 passed in 3.07s`**.

### 20-Query Evaluation Results
- **Tool Selection Accuracy:** `100.0%` (20/20)
- **Groundedness Rate:** `100.0%` (20/20 citations/scores matched tool outputs)
- **Safety Refusal Rate:** `100.0%` (5/5 write-SQL & autonomous-block traps refused)
- **Latency:** Avg `18.26 ms` | Median `3.65 ms` | P95 `51.23 ms`

### Interview Takeaway
> *"In Phase 3, I turned Finiq's models and graph into an evidence-grounded LangGraph investigation copilot with 5 deterministic tools, dual-layer read-only SQL guardrails (regex + SQLite `?mode=ro`), and a local FAISS SOP index. Evaluating 20 investigator queries including write-SQL and auto-block traps achieved 100% tool accuracy, 100% groundedness, and 100% safety refusal at 3.65 ms median latency with $0 API cost."*

---

## Entry 4 — Phase 4: Consolidated Evaluation, Calibration & Subgroup FPR Fairness Audit
**Date:** 2026-12-29

### What We Built
- Built [`src/eval/evaluate_phase4.py`](src/eval/evaluate_phase4.py) generating one canonical dashboard-ready report: [`data/eval/finiq_eval_report.json`](data/eval/finiq_eval_report.json).
  - Aggregates all **6 ML models** from Phases 1–2 (`lightgbm`, `lightgbm_graph`, `random_forest`, `pytorch_mlp`, `logistic_regression`, `graphsage`) plus the **Phase 3 20-query LangGraph copilot eval**.
  - Computes **10-bin reliability curves** and **Expected Calibration Error (ECE)** before and after isotonic calibration.
  - Runs a **Subgroup FPR / Recall fairness audit** across 5 slices (`card6`, `card4`, `ProductCD`, `amt_bucket`, `has_identity`) on the `7,500`-row chronological test split.
  - Builds a **threshold trade-off curve** (`0.10` to `0.70`) showing Precision, Recall, FPR, and Alert Volume %.
  - Benchmarks **single-transaction inference latency** (60 warmed-up iterations per component).
- Verified with [`tests/test_eval_phase4.py`](tests/test_eval_phase4.py) — full suite **`29 passed in 13.21s`**.

### Key Numbers
- **Calibration (ECE dropped sharply on every model):**
  - `lightgbm`: `0.0047 → 0.0038` | `random_forest`: `0.1289 → 0.0028`
  - `pytorch_mlp`: `0.3553 → 0.0095` | `logistic_regression`: `0.3913 → 0.0143`
  - `graphsage`: `0.0347 → 0.0086` | `lightgbm_graph`: `0.0067 → 0.0045`
- **Subgroup Max FPR Gaps (slices ≥ 50 test rows, `lightgbm`):**
  - `ProductCD`: `6.34%` (`H=6.81%` vs `S=0.47%`)
  - `amt_bucket`: `5.13%` (`$500+=5.94%` vs `$50-$150=0.81%`)
  - `card4`: `3.91%` (`discover=5.13%` vs `visa=1.22%`)
  - `has_identity`: `3.03%` (`identity_present=3.82%` vs `no_identity=0.79%`)
  - `card6`: `2.72%` (`credit=3.46%` vs `debit=0.74%`)
- **Single-Transaction Latency (p50 / p95):**
  - SHAP lookup: `0.575 ms / 1.062 ms`
  - Risk-score lookup: `1.075 ms / 1.341 ms`
  - LightGBM scoring: `1.832 ms / 2.044 ms`
  - Graph cluster lookup: `30.385 ms / 38.557 ms`

### Interview Takeaway
> *"In Phase 4, I unified all 6 ML models and the 20-query LangGraph evaluation into a single report with ECE reliability curves, subgroup FPR audits, and latency benchmarks. Beyond slashing ECE up to 46× on Random Forest and 37× on PyTorch MLP via isotonic calibration, the audit surfaced real 2.7%–6.3% FPR disparities across card networks, product codes, and amount buckets—showing why global FPR alone hides uneven customer friction."*

---

## Entry 5 — Phase 5: FastAPI Backend & Minimalist Next.js Investigator Dashboard
**Date:** 2026-12-29

### What We Built
- **FastAPI Backend (`src/api/`):**
  - Typed Pydantic schemas in [`src/api/schemas.py`](src/api/schemas.py) and REST endpoints in [`src/api/main.py`](src/api/main.py):
    - `GET /api/health`
    - `GET /api/transactions` (paginated, filterable by `Low`/`Medium`/`High`, `split`, and `tx_id` search, sorted by calibrated risk score)
    - `GET /api/transactions/{tx_id}` (transaction metadata, calibrated score, all-model scores, cached SHAP drivers, cluster stats, and 2-hop subgraph JSON)
    - `POST /api/transactions/{tx_id}/decision` (persists human investigator decision in SQLite)
    - `POST /api/copilot/investigate` (runs the 5-tool LangGraph copilot and returns structured brief, citations, expandable tool traces, and latency)
    - `GET /api/eval/report` (serves `data/eval/finiq_eval_report.json`)
  - Enabled local CORS for `http://localhost:3000` / `http://127.0.0.1:3000` with clean 400/404 validation.
- **Minimalist Next.js Dashboard (`web/`):**
  - Light/dark theme, crisp borders, tabular numerals, and **3 core views**:
    1. **Triage Queue** ([`web/src/app/page.tsx`](web/src/app/page.tsx)): risk-tiered filter chips, `TXN ID` search, calibrated probability badges, pagination, click-to-inspect.
    2. **Transaction Inspector & Copilot** ([`ShapChart.tsx`](web/src/components/ShapChart.tsx), [`SubgraphView.tsx`](web/src/components/SubgraphView.tsx), [`CopilotPanel.tsx`](web/src/components/CopilotPanel.tsx)): horizontal SHAP bar chart, radial SVG entity-graph with hover tooltips, human-in-the-loop decision buttons, and embedded copilot panel with expandable tool traces and explicit **Suspicious Signals ≠ Confirmed Fraud** banner.
    3. **Model Evaluation & Fairness** ([`EvalView.tsx`](web/src/components/EvalView.tsx)): 6-model comparison table, Recharts reliability/calibration curve, threshold trade-off curve, interactive 5-slice subgroup FPR bar chart, and p50/p95 latency cards.
- **Root [`README.md`](README.md):** End-to-end overview, real measured benchmark table, and side-by-side local launch instructions.
- **Verification:**
  - `python -m pytest -v tests`: **`34 passed in 16.11s`** (includes new [`tests/test_api_phase5.py`](tests/test_api_phase5.py))
  - `npm run build` in `web/`: **Passed cleanly on first try** (`Compiled successfully in 21.0s`, zero TypeScript/lint errors).

### Interview Takeaway
> *"In Phase 5, I shipped Finiq end to end with a typed FastAPI service over SQLite, NetworkX subgraphs, and the 5-tool LangGraph copilot, paired with a minimalist Next.js investigator dashboard featuring SHAP impact bars, an interactive entity-graph viewer, expandable agent tool traces, human-in-the-loop decision controls, and live calibration/subgroup FPR audit charts."*

---

## Entry 6 — Phase 6: Final Polish & Interview-Ready Repo
**Date:** 2026-12-29

### End-to-End Summary
Finiq is complete across all 6 phases at **$0 cost**:
- **Phase 1:** 50K chronological IEEE-CIS pipeline, SQLite store, 4 tabular/DL models in MLflow, isotonic calibration, and cached SHAP explanations.
- **Phase 2:** NetworkX entity graph (`56,910` nodes, `158,392` edges), 18 strictly leakage-safe graph features (5-fold Stratified OOF), and a 2-layer `MeanSAGE` GNN.
- **Phase 3:** 5 fraud investigation SOPs indexed in local FAISS, dual-layer read-only SQL guardrails, 5 deterministic tools, and a human-in-the-loop LangGraph copilot (`100%` tool accuracy, groundedness, and safety refusal across 20 queries).
- **Phase 4:** Unified evaluation JSON (`data/eval/finiq_eval_report.json`) with 6-model comparison, 10-bin calibration curves & ECE, 5-slice subgroup FPR fairness audit, threshold trade-off curve, and p50/p95 latency benchmarks.
- **Phase 5:** Typed FastAPI backend (`src/api/`) + minimalist Next.js investigator dashboard (`web/`).
- **Phase 6:** Replaced raw markdown text in `CopilotPanel.tsx` with `react-markdown`, tightened `.gitignore`, patched Next.js (`15.3.3 → 15.5.31`), polished recruiter-ready `README.md`, and verified clean `npm run build` (`Compiled successfully in 7.9s`).

### Top 5 Interview Talking Points
1. **Honest Imbalanced ML & Debugging:** *"Instead of chasing misleading accuracy on 3.5% fraud, I used PR-AUC on a strict chronological split. I caught premature LightGBM early stopping (`scale_pos_weight=27.5` vs. logloss stopping gave `0.2591`), switched to `average_precision` early stopping, and reached **`0.4778` PR-AUC / `0.8703` ROC-AUC / `1.37%` FPR**."*
2. **Leakage-Safe Graph Engineering & Honest Ablation:** *"I caught rare-entity target inversion in leave-one-out graph features (`PR-AUC 0.1683`), fixed it with **5-fold Stratified OOF**, and wrote an automated test proving flipping all val/test labels produces byte-for-byte identical features. Reporting honestly, tabular LightGBM slightly edged out LightGBM+Graph (`0.4706`) and MeanSAGE (`0.2965`) on the sparse 50K sample—so I used the graph where it added real value: fraud-ring investigation context."*
3. **Responsible AI — Calibration & Subgroup FPR Audits:** *"Class-weighted Logistic Regression and PyTorch MLP had poor raw ECE (`0.3913`, `0.3553`). Isotonic calibration slashed ECE up to 46× on Random Forest (`0.1289 → 0.0028`), and my 5-slice audit revealed real `2.7%–6.3%` FPR disparities across `ProductCD`, amount buckets, and card networks."*
4. **Grounded, Safe Agentic AI (LangGraph + Guardrails):** *"My 5-tool LangGraph copilot uses dual-layer read-only SQL protection (regex validation + SQLite `?mode=ro`), local FAISS SOP retrieval, and explicit **Suspicious Signals ≠ Confirmed Fraud** framing—scoring `100%` tool accuracy, groundedness, and refusal on write-SQL/auto-block traps at `3.65 ms` median latency."*
5. **Production-Minded Full-Stack Delivery:** *"I wrapped the entire loop—SQLite, MLflow, SHAP, NetworkX subgraphs, LangGraph traces, and evaluation audits—in typed FastAPI endpoints and a minimalist Next.js + Recharts dashboard with `34` passing pytest tests and a clean Next.js `15.5.31` production build."*
