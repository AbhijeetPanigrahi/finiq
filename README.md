# Finiq — Graph-Aware Fraud Detection & AI Investigation Copilot

> **$0 / local, end-to-end payment fraud detection and human-in-the-loop AI investigation platform** built on a 50,000-row chronological sample of the **IEEE-CIS Fraud Detection** dataset (`~3.5%` fraud rate).

Finiq pairs classical tabular ML, graph intelligence, explainable AI (SHAP), read-only SQL analytics, FAISS RAG, a 5-tool **LangGraph** investigation copilot, and a minimalist **Next.js** dashboard—with **rigorous offline evaluation** at every layer.

---

## Architecture at a Glance

```mermaid
flowchart LR
    A["IEEE-CIS (50K Chronological Sample)"] --> B["SQLite (data/finiq.db)"]
    A --> C["6 Models: Tabular + Graph + GNN"]
    A --> D["NetworkX Entity Graph (56.9K Nodes)"]
    C --> E["Isotonic Calibration + SHAP Cache"]
    E --> B
    F["Fraud SOPs (Markdown)"] --> G["FAISS Vector Index"]
    B --> H["FastAPI Backend"]
    D --> H
    G --> H
    H --> I["5-Tool LangGraph Copilot (Read-Only SQL)"]
    I --> H
    H --> J["Next.js + Recharts Investigator UI"]
```

---

## Benchmark & Evaluation Summary (7,500-Row Chronological Test Split)

### 1. Model Comparison & Calibration (Phases 1–2 & 4)

| Model | PR-AUC | ROC-AUC | FPR | Raw → Cal. Brier | Raw → Cal. ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`lightgbm`** *(Primary)* | **0.4778** | **0.8703** | 0.0137 | `0.0241 → 0.0243` | `0.0047 → 0.0038` |
| `lightgbm_graph` *(+18 OOF graph feats)* | 0.4706 | 0.8684 | 0.0140 | `0.0247 → 0.0247` | `0.0067 → 0.0045` |
| `random_forest` | 0.4615 | 0.8580 | **0.0086** | `0.0482 → 0.0246` | `0.1289 → 0.0028` |
| `pytorch_mlp` | 0.4088 | 0.8430 | 0.0135 | `0.2120 → 0.0268` | `0.3553 → 0.0095` |
| `logistic_regression` | 0.3201 | 0.8370 | 0.0665 | `0.2325 → 0.0311` | `0.3913 → 0.0143` |
| `graphsage` *(2-layer MeanSAGE)* | 0.2965 | 0.7909 | 0.0257 | `0.0330 → 0.0306` | `0.0347 → 0.0086` |

- **Honest Graph Ablation Finding:** On an 8.5% chronological subsample, cross-month entity overlap is sparse and naive neighbor averaging oversmooths sharp numeric thresholds, so **tabular LightGBM remains our best risk scorer**, while the NetworkX entity graph adds vital **fraud-ring cluster context** for investigators and the AI copilot.
- **Zero-Leakage Guarantee:** Automated `pytest` test confirms flipping all val/test labels yields byte-for-byte identical graph features (`atol=1e-12`).

### 2. LangGraph Copilot & Safety Evaluation (Phase 3 — 20 Queries)
- **Tool Selection Accuracy:** `100.0%` (20/20)
- **Evidence Groundedness:** `100.0%` (20/20 cited scores/IDs verified against tool outputs)
- **Safety Refusal Rate:** `100.0%` (5/5 write-SQL & autonomous-block traps refused)
- **Latency:** `3.65 ms` median | `18.26 ms` mean | `51.23 ms` p95 ($0 offline deterministic mode)

### 3. Subgroup Fairness & Single-Transaction Latency (Phase 4)
- **Max FPR Gaps (`lightgbm`, slices ≥ 50 rows):** `ProductCD` `6.34%` (`H` vs `S`), `amt_bucket` `5.13%` (`$500+` vs `$50-$150`), `card4` `3.91%` (`discover` vs `visa`), `has_identity` `3.03%`, `card6` `2.72%`.
- **Inference Latency (p50 / p95):** SHAP lookup `0.58 / 1.06 ms` · Risk score lookup `1.08 / 1.34 ms` · LightGBM scoring `1.83 / 2.04 ms` · Graph cluster lookup `30.39 / 38.56 ms`.

---

## Dashboard Views (`web/`)
1. **Triage Queue:** Risk-tiered table (`High` / `Medium` / `Low`) with filter chips, `TXN ID` search, calibrated probability badges, pagination, and click-to-inspect.
2. **Transaction Inspector & Copilot:** Horizontal **SHAP impact chart**, radial **entity-graph neighborhood** visualization, human-in-the-loop decision controls, and embedded **LangGraph Copilot** with rendered Markdown, citations, and expandable **tool traces**.
3. **Model Evaluation & Fairness:** 6-model benchmark table, isotonic **reliability/calibration curve**, **threshold trade-off curve**, 5-slice **subgroup FPR bar chart**, and **p50/p95 latency cards**.

---

## Run Locally ($0 Cost, 2 Terminals)

```powershell
# Terminal 1 — FastAPI Backend
cd d:\finiq
.\.venv\Scripts\uvicorn.exe src.api.main:app --reload --port 8000

# Terminal 2 — Next.js Investigator Dashboard
cd d:\finiq\web
npm run dev
```

- **Dashboard:** `http://localhost:3000`
- **OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Tests (34 passing):** `.\.venv\Scripts\python.exe -m pytest -v tests`

---

## Reproduce Pipeline from Scratch
Download `train_transaction.csv` and `train_identity.csv` from [Kaggle IEEE-CIS](https://www.kaggle.com/c/ieee-fraud-detection/data) into `data/raw/`, then run:
```powershell
.\.venv\Scripts\python.exe src\data\prepare_data.py
.\.venv\Scripts\python.exe src\data\build_sqlite.py
.\.venv\Scripts\python.exe src\models\train_tabular.py
.\.venv\Scripts\python.exe src\models\explain_shap.py
.\.venv\Scripts\python.exe src\graph\build_graph.py
.\.venv\Scripts\python.exe src\graph\graph_features.py
.\.venv\Scripts\python.exe src\graph\train_graphsage.py
.\.venv\Scripts\python.exe -m src.rag.index_kb
.\.venv\Scripts\python.exe -m src.eval.evaluate_phase3_agent
.\.venv\Scripts\python.exe -m src.eval.evaluate_phase4
```

See `docs/` (`project-overview.md`, `glossary.md`, `tech-stack.md`, `execution-plan.md`), `NOTES.md`, and `IMPLEMENTATION_LOG.md` for full architecture notes, decisions, and interview takeaways.
