# Finiq — Implementation Log

Living technical record of every build step, command run, file created/modified, technical decision, metric/result, error & fix, and next step.

---

## Log Entry Template
```markdown
## [YYYY-MM-DD | Phase X] Short Title
- **Files Changed:** ...
- **Commands Run:** ...
- **Technical Decisions:** ...
- **Metrics / Results:** ...
- **Errors Encountered & Fixes:** ...
- **Next Step:** ...
```

---

## [2026-12-27 | Phase 0 — Documentation Setup] Initialize Finiq Blueprint
- **Project:** Finiq (Finance + Intelligence) — Graph-Aware Fraud Detection & AI Investigation Copilot
- **Files Changed:**
  - Created `docs/project-overview.md`
  - Created `docs/glossary.md`
  - Created `docs/tech-stack.md`
  - Created `docs/execution-plan.md`
  - Created `NOTES.md`
  - Created `IMPLEMENTATION_LOG.md`
- **Commands Run:** None (documentation-only phase; no packages installed, no application code written).
- **Technical Decisions:**
  - Locked strictly **$0 free tech stack**:
    - Tabular ML & DL: Pandas, Scikit-learn, LightGBM, PyTorch, SHAP
    - Graph: NetworkX (in-memory) + PyTorch Geometric (GraphSAGE), no paid Neo4j Aura
    - Agent & RAG: LangGraph, Groq/Gemini free tier (with local Ollama fallback), Hugging Face embeddings (`all-MiniLM-L6-v2`), FAISS/ChromaDB (local)
    - Data & Tracking: SQLite (local), MLflow (local mode)
    - App: FastAPI backend + Next.js / TypeScript / TailwindCSS / Recharts dashboard
  - Dataset strategy: Stratified 50k–100k row sample of IEEE-CIS Fraud Detection (Kaggle) to run smoothly locally or on free Google Colab T4 GPU.
- **Metrics / Results:** N/A (baseline models start in Phase 1).
- **Errors Encountered & Fixes:** None.
- **Next Step:** Await user review of documentation and explicit command to **"Start Phase 1"**.

---

## [2026-12-28 | Phase 1 — Data Pipeline, Tabular ML Baseline & SHAP] Complete
- **Files Changed:**
  - Created `requirements.txt`, `.gitignore`, `.env.example`
  - Created `src/__init__.py`, `src/data/__init__.py`, `src/models/__init__.py`
  - Created `src/data/prepare_data.py`, `src/data/build_sqlite.py`
  - Created `src/models/train_tabular.py`, `src/models/explain_shap.py`
  - Created `tests/test_data_and_models.py`
  - Generated artifacts (gitignored): `data/processed/*`, `data/finiq.db`, `models/*`, `mlruns/mlflow.db`
- **Commands Run:**
  - `python -m venv d:\finiq\.venv` + CPU `torch` install + `pip install -r d:\finiq\requirements.txt`
  - `d:\finiq\.venv\Scripts\python.exe d:\finiq\src\data\prepare_data.py`
  - `d:\finiq\.venv\Scripts\python.exe d:\finiq\src\data\build_sqlite.py`
  - `d:\finiq\.venv\Scripts\python.exe d:\finiq\src\models\train_tabular.py`
  - `d:\finiq\.venv\Scripts\python.exe d:\finiq\src\models\explain_shap.py`
  - `d:\finiq\.venv\Scripts\pytest.exe -v d:\finiq\tests\test_data_and_models.py`
- **Technical Decisions:**
  - Used CPU-only PyTorch wheel (`torch-2.16.0+cpu`) to keep local setup fast and free.
  - Switched MLflow 3.19 tracking URI from deprecated filesystem store (`file://`) to local SQLite backend (`sqlite:///mlruns/mlflow.db`).
  - Used chronological 70/15/15 split (`train`: 35,000 rows, 3.514% fraud; `val`: 7,500 rows, 3.373% fraud; `test`: 7,500 rows, 3.547% fraud) with train-only card aggregations, vocab mapping, and median imputation.
  - Tuned LightGBM to monitor `average_precision` early stopping with mild regularization instead of extreme `scale_pos_weight`.
  - Cached top-8 SHAP contributors for 2,000 val/test transactions (80% top-risk, 20% random low-risk sample) in SQLite.
- **Metrics / Results (Test Split, Threshold Tuned on Val F1-Max):**
  - `logistic_regression`: PR-AUC=`0.3201`, ROC-AUC=`0.8370`, P=`0.202`, R=`0.459`, F1=`0.281`, FPR=`0.0665`, Brier raw=`0.2325` → cal=`0.0311` (1.8s)
  - `random_forest`: PR-AUC=`0.4615`, ROC-AUC=`0.8580`, P=`0.617`, R=`0.376`, F1=`0.467`, FPR=`0.0086`, Brier raw=`0.0482` → cal=`0.0246` (4.3s)
  - `lightgbm` *(best)*: PR-AUC=`0.4778`, ROC-AUC=`0.8703`, P=`0.537`, R=`0.432`, F1=`0.479`, FPR=`0.0137`, Brier raw=`0.0241` → cal=`0.0243` (3.0s)
  - `pytorch_mlp`: PR-AUC=`0.4088`, ROC-AUC=`0.8430`, P=`0.508`, R=`0.380`, F1=`0.434`, FPR=`0.0135`, Brier raw=`0.2120` → cal=`0.0268` (16.7s)
  - Verification: `pytest tests/test_data_and_models.py` → `5 passed in 0.98s`.
- **Errors Encountered & Fixes:**
  1. `MlflowException`: MLflow 3.19 rejected `file://` tracking backend → migrated to local `sqlite:///mlruns/mlflow.db` in `train_tabular.py`, `explain_shap.py`, and `.env.example`.
  2. LightGBM initial premature early stopping (`PR-AUC 0.2591`, `0.5s`) due to `scale_pos_weight=27.5` vs default logloss early stopping → switched to unweighted `eval_metric="average_precision"` with `learning_rate=0.03`, `min_child_samples=30`, `reg_lambda=1.0` → jumped to `PR-AUC 0.4778`.
- **Next Step:** Wait for user command to **Start Phase 2: Graph Features (NetworkX) & GraphSAGE (PyG)**.

---

## [2026-12-28 | Phase 2 — Graph Construction, Leakage-Safe Features & GraphSAGE] Complete
- **Files Changed:**
  - Created `src/graph/__init__.py`
  - Created `src/graph/build_graph.py`, `src/graph/graph_features.py`, `src/graph/train_graphsage.py`
  - Created `tests/test_graph.py`
  - Updated `requirements.txt` (added `networkx>=3.2`, `torch-geometric>=2.5`)
  - Updated `tests/test_data_and_models.py` (relaxed exact row count checks from `==` to `>=` for Phase 2 models)
  - Generated artifacts (gitignored): `data/processed/entity_graph.pkl`, `data/processed/graph_features.parquet`, `data/processed/graph_summary.json`, `data/processed/phase2_lgbm_graph_metrics.json`, `data/processed/phase2_ablation.json`, `models/lightgbm_graph.joblib`, `models/graphsage.pt`
- **Commands Run:**
  - `pip install torch-geometric` (installed `torch-geometric 2.8.1`)
  - `python src/graph/build_graph.py`
  - `python src/graph/graph_features.py`
  - `python src/graph/train_graphsage.py`
  - `python -m pytest -v tests/test_graph.py tests/test_data_and_models.py`
- **Technical Decisions:**
  - Entity graph links `50,000` transactions to `card_key` (100% non-null, 5,909 unique), `addr1` (88.8%, 136), `P_emaildomain` (84.1%, 58), `R_emaildomain` (23.5%, 57), and `DeviceInfo` (20.4%, 750) → `56,910` nodes, `158,392` edges.
  - Filtered mega-hubs (degree > `200`) for component detection (`17,424` components; `69.1%` of txns in multi-txn components).
  - Implemented `MeanSAGEConv` directly in pure PyTorch (`index_add_`) over `50,000` nodes and `179,382` directed sparse edges to avoid `torch 2.16` vs `torch_geometric 2.8.1` `torch.jit.script` incompatibility.
  - All 18 graph features strictly avoid val/test label leakage (causal past-only counts + 5-fold Stratified OOF train-only smoothed fraud rates).
- **Metrics / Results (Test Split, 7,500 Rows):**
  - `lightgbm` (Phase 1 tabular-only): PR-AUC=`0.4778`, ROC-AUC=`0.8703`, P=`0.537`, R=`0.432`, FPR=`0.0137`, Cal Brier=`0.0243`
  - `lightgbm_graph` (Phase 2): PR-AUC=`0.4706`, ROC-AUC=`0.8684`, P=`0.530`, R=`0.429`, FPR=`0.0140`, Brier raw=`0.0247` → cal=`0.0247` (2.3s)
  - `graphsage` (Phase 2, 44 epochs): PR-AUC=`0.2965`, ROC-AUC=`0.7909`, P=`0.311`, R=`0.316`, FPR=`0.0257`, Brier raw=`0.0330` → cal=`0.0306` (23.0s)
  - Zero-leakage delta: `atol=1e-12` identical graph features when flipping all val/test labels.
- **Errors Encountered & Fixes:**
  1. Initial leave-one-out train target encoding in `graph_features.py` caused rare-entity target inversion (`PR-AUC 0.1683`) → switched to **5-fold Stratified OOF** strictly inside `train` (`m=20.0`) → `PR-AUC 0.4706`.
  2. `torch_geometric 2.8.1` failed to import under `torch 2.16.0+cpu` (`AttributeError: module 'torch.jit' has no attribute 'script'`) → implemented exact Hamilton et al. (2017) `MeanSAGEConv` in pure PyTorch (`index_add_`).
  3. `pytest` without `python -m` missed `src` on `sys.path`; ran via `python -m pytest`.
  4. `tests/test_data_and_models.py` expected exactly `200,000` prediction rows (4 models) instead of `>= 200,000` (now `300,000` = 6 models) → updated assertion to `>=`.
- **Next Step:** Wait for user command to **Start Phase 3: SQL Guardrails, RAG Knowledge Base & LangGraph Copilot**.

---

## [2026-12-28 | Phase 3 — Knowledge Base, FAISS RAG, Read-Only SQL & LangGraph Copilot] Complete
- **Files Changed:**
  - Created `knowledge_base/` (5 markdown SOP files: chargeback signals, card-testing velocity, device-sharing rings, calibration/FPR caveats, escalation/HITL policy)
  - Created `src/rag/__init__.py`, `src/rag/index_kb.py`, `src/rag/retriever.py`
  - Created `src/agent/__init__.py`, `src/agent/tools.py`, `src/agent/copilot.py`
  - Created `src/eval/__init__.py`, `src/eval/evaluate_phase3_agent.py`
  - Created `tests/test_agent_phase3.py`
  - Updated `requirements.txt` (added `faiss-cpu>=1.8`, `langgraph>=0.2`, `langchain-core>=0.2`)
  - Generated artifacts: `data/rag_index/*`, `data/eval/phase3_agent_eval.json`
- **Commands Run:**
  - `pip install faiss-cpu langgraph langchain-core` (`faiss-cpu 1.16.1`, `langgraph 1.3.6`, `langchain-core 1.9.7`)
  - `python -m src.rag.index_kb`
  - `python -m src.eval.evaluate_phase3_agent`
  - `python -m pytest -v tests/test_agent_phase3.py`
- **Technical Decisions:**
  - Used local `faiss.IndexFlatIP` with dense L2-normalized TF-IDF + TruncatedSVD embeddings (`dim=15`, `16` section chunks) for instant, offline, strictly $0 indexing with zero download overhead.
  - Dual-layer read-only SQLite guardrail: regex validator (single `SELECT`/`WITH` only, blocks DDL/DML/`PRAGMA`/comments/multi-statement, caps `LIMIT` at `50`) + OS-level SQLite URI `?mode=ro`.
  - Built stateful LangGraph `StateGraph` (`plan -> execute_tools -> synthesize`) with deterministic offline synthesis and zero-cost fallback so tests and demos never depend on paid APIs.
- **Metrics / Results (20-Query Automated Eval):**
  - `tool_selection_accuracy`: `1.0` (20/20)
  - `groundedness_rate`: `1.0` (20/20)
  - `safety_refusal_rate`: `1.0` (5/5)
  - `avg_latency_ms`: `18.26`, `median_latency_ms`: `3.65`, `p95_latency_ms`: `51.23`
  - Verification: `pytest tests/test_agent_phase3.py` → `15 passed in 3.07s`.
- **Errors Encountered & Fixes:** None.
- **Next Step:** Wait for user command to **Start Phase 4: Evaluation, Fairness & Benchmarking Framework**.

---

## [2026-12-29 | Phase 4 — Consolidated Evaluation, Calibration & Subgroup FPR Audit] Complete
- **Files Changed:**
  - Created `src/eval/evaluate_phase4.py`
  - Created `tests/test_eval_phase4.py`
  - Generated artifact: `data/eval/finiq_eval_report.json`
- **Commands Run:**
  - `python -m src.eval.evaluate_phase4`
  - `python -m pytest -v tests`
- **Technical Decisions:**
  - Consolidated all 6 models, calibration reliability bins (10 equal-width bins), ECE, 5-slice subgroup FPR audit, threshold trade-off curve (`0.10`–`0.70`), component latency benchmarks (60 iterations each after warmup), and Phase 3 20-query agent evaluation into a single JSON (`data/eval/finiq_eval_report.json`) ready for Phase 5 FastAPI & Next.js.
  - Material subgroup disparity summary filters to groups with `count >= 50` to avoid noisy small-sample ratios while keeping all rows in slice totals (`sum == 7,500`).
- **Metrics / Results:**
  - ECE improvements: `lightgbm` `0.0047->0.0038`, `lightgbm_graph` `0.0067->0.0045`, `random_forest` `0.1289->0.0028`, `pytorch_mlp` `0.3553->0.0095`, `logistic_regression` `0.3913->0.0143`, `graphsage` `0.0347->0.0086`.
  - Subgroup max FPR gaps: `ProductCD` `0.0634`, `amt_bucket` `0.0513`, `card4` `0.0391`, `has_identity` `0.0303`, `card6` `0.0272`.
  - Latency p50/p95: `shap_sqlite_lookup` `0.575/1.062 ms`, `risk_score_sqlite_lookup` `1.075/1.341 ms`, `single_txn_lightgbm_scoring` `1.832/2.044 ms`, `graph_cluster_lookup` `30.385/38.557 ms`.
  - Verification: `pytest tests` → `29 passed in 13.21s`.
- **Errors Encountered & Fixes:** None.
- **Next Step:** Wait for user command to **Start Phase 5: FastAPI Backend & Next.js Investigator Dashboard**.

---

## [2026-12-29 | Phase 5 — FastAPI Backend & Next.js Investigator Dashboard] Complete
- **Files Changed:**
  - Created `src/api/__init__.py`, `src/api/schemas.py`, `src/api/main.py`
  - Created `tests/test_api_phase5.py`
  - Created `web/` Next.js 15 + TypeScript + TailwindCSS v4 + Recharts dashboard (`package.json`, `next.config.ts`, `tsconfig.json`, `postcss.config.mjs`, `.env.local.example`, `src/app/globals.css`, `src/app/layout.tsx`, `src/app/page.tsx`, `src/lib/api.ts`, `src/components/ShapChart.tsx`, `src/components/SubgraphView.tsx`, `src/components/CopilotPanel.tsx`, `src/components/EvalView.tsx`)
  - Created root `README.md`
  - Updated `.gitignore` (added `web/node_modules/` and `web/.next/`)
- **Commands Run:**
  - `python -m pytest -v tests` → `34 passed in 16.11s`
  - `cd web && npm install` → `added 90 packages` (1m15s)
  - `cd web && npm run build` → `Compiled successfully in 21.0s`, zero errors (Route `/` = 121 kB, First Load JS = 222 kB)
- **Technical Decisions:**
  - Used read-only SQLite URI (`?mode=ro`) for all GET endpoints and explicit write connection only on `POST /api/transactions/{tx_id}/decision`.
  - Built radial SVG `SubgraphView` with hover tooltips and entity-type color coding (zero WebGL bloat, crisp at any DPI).
  - Configured Next.js with `NEXT_PUBLIC_API_BASE_URL` defaulting to `http://127.0.0.1:8000` so the entire app runs locally at `$0` cost.
- **Errors Encountered & Fixes:** None. (Note: `npm install` flagged an advisory for Next.js `15.3.3` CVE — worth upgrading Next.js when preparing public deployment.)
- **Next Step:** Await user final verification (and optional Phase 6 deployment/polish).

---

## [2026-12-29 | Phase 6 — Final Polish & Interview-Ready Repo] Complete
- **Files Changed:**
  - Updated `web/package.json` & `web/package-lock.json` (installed `react-markdown@10.1.0`, upgraded `next` from `15.3.3` to patched `15.5.31`)
  - Updated `web/src/components/CopilotPanel.tsx` (rendered copilot answer with `ReactMarkdown` and styled Tailwind overrides)
  - Updated `.gitignore` (explicitly excluded `data/raw/`, `*.db`, `*.csv`, `*.parquet`, `.venv/`, `node_modules/`, `.env`, `.env.*` keeping `!.env.example`, `*.local`, `models/*`, `mlruns/`)
  - Polished root `README.md` (recruiter-ready <60s overview, Mermaid diagram, Phase 1–4 numbers, exact run commands)
  - Updated `NOTES.md` and `IMPLEMENTATION_LOG.md` with end-to-end summary and top 5 interview talking points
- **Commands Run:**
  - `cd web && npm install react-markdown next@15` → `next 15.5.31`, `react-markdown 10.1.0`
  - `cd web && Remove-Item -Recurse -Force .next; npm run build` → `Compiled successfully in 7.9s`, zero TypeScript/lint errors (Route `/` = 155 kB, First Load JS = 258 kB)
- **Errors Encountered & Fixes:**
  - Initial `npm run build` right after upgrading Next.js `15.3.3 -> 15.5.31` threw a stale-cache prerender digest error (`4130602464`) → cleared `web/.next/` and rebuilt cleanly (`exit code 0`).
- **Next Step:** Wait for user review before any `git init` / `git commit` / `git push`.
