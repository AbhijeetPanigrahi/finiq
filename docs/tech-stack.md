# Finiq — Locked Tech Stack ($0 Free Tier)

Every tool, library, and service in Finiq is **strictly free** with no credit-card-gated hosting or mandatory paid APIs.

---

## 1. Data, Tabular ML & Deep Learning

| Tool / Library | Purpose | Why Chosen | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **Python 3.10+** | Core backend & ML language | Industry standard for ML, graph, and LLM tooling | 100% open source | N/A |
| **Pandas / NumPy** | Data loading, cleaning, feature engineering | Fast, familiar tabular manipulation on 50k–100k rows | 100% open source | Polars (optional) |
| **Scikit-learn** | Preprocessing, Logistic Regression, Random Forest, calibration, metrics | Clean, reproducible baselines and evaluation metrics | 100% open source | N/A |
| **LightGBM** | Primary gradient-boosted tree model | Fast, accurate on tabular fraud data with low memory | 100% open source | XGBoost (optional comparison) |
| **PyTorch** | Lightweight tabular MLP & GNN backbone | Required for PayPal JD alignment and PyG integration | 100% open source | CPU locally / T4 on Colab |
| **SHAP** | Local & global feature attribution | Industry-standard explainability for tree & linear models | 100% open source | Permutation importance |

---

## 2. Graph Intelligence

| Tool / Library | Purpose | Why Chosen | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **NetworkX** | In-memory heterogeneous entity graph & structural features | Zero setup, zero DB cost; ideal for 50k–100k transaction samples | 100% open source | N/A |
| **PyTorch Geometric (PyG)** | GraphSAGE model training & evaluation | Standard library for GNNs in PyTorch ecosystems | 100% open source | Run training on Google Colab / Kaggle T4 GPU if local install/RAM is tight |

*Note: Paid Neo4j Aura is intentionally excluded to keep the stack 100% free and reproducible locally.*

---

## 3. AI / Agentic Layer & RAG

| Tool / Library | Purpose | Why Chosen | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **LangGraph** | Stateful tool-calling investigation agent | Explicit graph control flow, easy tool tracing, industry-standard agent orchestration | 100% open source | Direct Python tool loop if needed |
| **Groq Free Tier** *(primary)* or **Gemini API Free Tier** | Tool-calling LLM for investigation synthesis | Fast, strong function-calling support at $0 cost | Free-tier RPM/TPM/daily quotas apply | **Ollama** (local open-weight model e.g. Llama 3.1 / Qwen 2.5) + deterministic template fallback for tests |
| **Hugging Face Sentence Transformers** | Local text embeddings (e.g. `all-MiniLM-L6-v2`) | Tiny, fast, runs locally on CPU with zero API calls | 100% free & local | N/A |
| **FAISS** *(primary)* or **ChromaDB** | Local vector store for fraud investigation playbooks | Instant local similarity search with zero cloud setup | 100% open source | Switch between FAISS and ChromaDB seamlessly |

---

## 4. Storage, Experiment Tracking & Backend

| Tool / Library | Purpose | Why Chosen | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **SQLite** | Structured DB for transactions, entities, model scores, SHAP cache, case status | Built into Python, single file, fast read-only SQL querying for agent | 100% free & local | Supabase free tier (optional for cloud deploy) |
| **MLflow (Local Mode)** | Experiment tracking (params, metrics, artifacts) | Industry-standard MLOps tracking with zero server setup (`mlruns/`) | 100% open source | CSV/JSON summary export if UI isn't needed |
| **FastAPI + Uvicorn** | REST API serving ML, Graph, SQL, RAG, and LangGraph agent | Async-ready, auto OpenAPI docs, Pydantic validation | 100% open source | N/A |

---

## 5. Frontend Dashboard

| Tool / Library | Purpose | Why Chosen | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **Next.js (App Router)** | Web dashboard framework | Modern full-stack React framework, free Vercel deployment | Free (Vercel Hobby tier) | Local `npm run dev` |
| **TypeScript** | Type-safe frontend development | Mirrors API contracts and prevents UI bugs | 100% open source | N/A |
| **TailwindCSS** | Minimalist, responsive styling | Clean design system with fast iteration | 100% open source | N/A |
| **Recharts** | SHAP bar charts, PR/calibration curves, model comparisons | Lightweight, React-native charting library | 100% open source | N/A |

---

## 6. Compute & Dataset

| Resource | Purpose | Free Status / Limits | Fallback |
| :--- | :--- | :--- | :--- |
| **Local Machine** | Coding, preprocessing, SQLite, NetworkX, LightGBM, FastAPI, Next.js | $0 | Google Colab |
| **Google Colab / Kaggle Notebooks** | Optional free T4 GPU for PyTorch MLP & GraphSAGE training | Free tier GPU quotas (session-based) | Smaller stratified sample on local CPU |
| **IEEE-CIS Fraud Detection (Kaggle)** | Public benchmark payment fraud dataset | Free Kaggle account required to download | Synthetic-schema smoke test fixture (for CI/unit tests only) |

---

## 7. Planned Repository Structure

```text
finiq/
├── docs/                        # Architecture, glossary, tech stack, roadmap
├── data/                        # Raw & processed datasets (gitignored)
├── knowledge_base/              # Fraud investigation SOPs & policies (Markdown)
├── src/
│   ├── data/                    # Sampling, preprocessing, SQLite loader
│   ├── models/                  # LogReg, RF, LightGBM, PyTorch MLP, calibration, SHAP
│   ├── graph/                   # NetworkX builder, graph features, PyG GraphSAGE
│   ├── rag/                     # Chunking, HF embeddings, FAISS index & retriever
│   ├── agent/                   # LangGraph state machine, 5 tools, prompt templates
│   ├── eval/                    # ML metrics, segment FPR, ablation, agent eval harness
│   └── api/                     # FastAPI app, schemas, routes
├── frontend/                    # Next.js + TypeScript + TailwindCSS + Recharts
├── notebooks/                   # Optional Colab/Kaggle notebooks for GPU training
├── tests/                       # Pytest unit & integration tests
├── NOTES.md                     # Living plain-English learning notes
└── IMPLEMENTATION_LOG.md        # Living technical change & metric log
```
