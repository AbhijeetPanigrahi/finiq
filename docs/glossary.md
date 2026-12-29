# Finiq — AI/ML, Graph, LLM & Fintech Glossary

A quick-reference guide to every core term used in Finiq, explained in plain English with a **Finiq-specific example** for fast interview revision.

---

## 1. Fraud Detection & Tabular ML

- **Class Imbalance:** When one outcome (legitimate transactions) massively outnumbers the other (fraud). Naive accuracy becomes misleading (predicting "legit" every time gives ~96.5% accuracy while catching zero fraud).
  - *Finiq example:* In the IEEE-CIS sample, only ~3.5% of transactions are fraudulent, so we evaluate with PR-AUC and Recall at fixed FPR instead of raw accuracy.

- **Precision:** Of all transactions the model flagged as fraud, the fraction that were actually fraud. Low precision means annoying legitimate customers with false alarms.
  - *Finiq example:* If Finiq flags 100 transactions and 65 are truly fraudulent, precision is 0.65.

- **Recall (Sensitivity / True Positive Rate):** Of all actual fraud transactions, the fraction the model successfully caught. Low recall means letting fraud slip through.
  - *Finiq example:* If there are 100 real fraud cases and Finiq catches 72, recall is 0.72.

- **False Positive Rate (FPR):** The fraction of *legitimate* transactions incorrectly flagged as fraud. In payments, high FPR creates customer friction and operational review overload.
  - *Finiq example:* If Finiq falsely flags 200 out of 10,000 legitimate transactions, FPR is 2.0%.

- **PR-AUC (Precision-Recall Area Under the Curve):** A single summary metric measuring how well a model separates fraud from legitimate transactions across thresholds, specifically suited for imbalanced datasets because it focuses on the minority (fraud) class.
  - *Finiq example:* We compare Logistic Regression, Random Forest, LightGBM, PyTorch MLP, and GraphSAGE primarily by PR-AUC rather than accuracy.

- **ROC-AUC:** Measures the probability that a random fraud transaction gets a higher score than a random legitimate one. Can look overly optimistic on heavily imbalanced datasets compared to PR-AUC.
  - *Finiq example:* Reported alongside PR-AUC in our MLflow comparison table so reviewers see both standard metrics.

- **Probability Calibration:** Adjusting a model's output scores so that a predicted probability of `0.80` truly corresponds to ~80% real-world fraud frequency. Essential for risk-tiered decisions and dollar-loss calculations.
  - *Finiq example:* After training LightGBM, we apply Platt scaling (sigmoid) or isotonic regression and check the Brier score and reliability curve.

- **Brier Score:** Measures the mean squared error between predicted probabilities and actual binary labels (`0` or `1`). Lower is better; captures both accuracy and calibration.
  - *Finiq example:* Comparing LightGBM's Brier score before and after calibration to confirm risk scores are trustworthy.

- **Feature Engineering:** Creating informative numerical inputs from raw columns (ratios, time deltas, aggregations, missingness flags) so models learn stronger patterns.
  - *Finiq example:* Building `txn_amt_to_card_mean_ratio` or `hours_since_prev_txn` from raw `TransactionAmt` and `TransactionDT`.

- **Data Leakage:** Accidentally letting future or target information leak into training features or preprocessing, causing unrealistically high offline scores that fail in production.
  - *Finiq example:* Computing time-ordered train/test splits and ensuring card/device fraud-rate graph features are derived *only* from the training partition.

- **Threshold Tuning:** Choosing the probability cutoff above which a transaction is flagged, balancing fraud caught (Recall) against false alarms (FPR).
  - *Finiq example:* Setting a review tier (`0.40–0.70`) for soft review and an escalation tier (`>= 0.70`) for urgent investigation.

---

## 2. Explainable & Responsible AI

- **SHAP (SHapley Additive exPlanations):** A game-theory-based method that breaks down a single prediction into exact positive or negative contributions from each input feature.
  - *Finiq example:* For `TXN-1042`, SHAP might show `shared_device_count = +0.28`, `TransactionAmt = +0.14`, and `email_domain_match = -0.05`.

- **Subgroup / Segment FPR Check:** Auditing false-positive rates across different data segments to ensure the model does not disproportionately flag one group of customers.
  - *Finiq example:* Checking whether Finiq has a much higher FPR for mobile transactions or specific `card4` networks than for desktop/other networks.

- **Human-in-the-Loop (HITL):** Designing an AI system so models recommend and explain, while trained humans make high-stakes final decisions.
  - *Finiq example:* The copilot explicitly labels findings as *suspicious signals* and asks the investigator to confirm fraud, request step-up auth, or clear the alert.

---

## 3. Graph Intelligence & GNNs

- **Node (Vertex):** An entity in a graph.
  - *Finiq example:* Each `transaction`, `card/account`, `device`, and `email_domain` is represented as a node.

- **Edge:** A connection/relationship between two nodes.
  - *Finiq example:* An edge connects `TXN-1042` to `DEVICE-8821` because that transaction was executed on that device.

- **Degree:** The number of edges connected to a node. High degree on a device or email node can signal shared infrastructure or fraud rings.
  - *Finiq example:* A `device` node with degree 12 means 12 transactions originated from it.

- **Connected Component:** A group of nodes where every node can be reached from any other node through a path of edges. Large unusual components often expose organized fraud clusters.
  - *Finiq example:* Finding that 3 cards and 2 email domains are all linked inside one connected component via a single shared device.

- **Graph-Derived Features:** Structural metrics computed from the graph and appended to a tabular model.
  - *Finiq example:* Adding `device_degree`, `component_size`, and `unique_cards_on_device` as columns inside LightGBM.

- **GNN (Graph Neural Network):** A neural network that learns directly over graph structure by passing and aggregating messages from neighboring nodes.
  - *Finiq example:* Using PyTorch Geometric to classify transaction nodes based on both their own features and their neighborhood context.

- **GraphSAGE (SAmple and aggreGatE):** A scalable, inductive GNN architecture that samples a fixed number of neighbors and aggregates their features to generate node embeddings—so it can generalize to *unseen* transactions/nodes at inference time.
  - *Finiq example:* Predicting fraud probability for held-out validation transactions without retraining the entire graph from scratch.

- **Ablation Study:** Systematically adding or removing one component at a time to prove whether it actually improves performance.
  - *Finiq example:* Comparing `Tabular-only LightGBM` vs. `LightGBM + NetworkX Graph Features` vs. `GraphSAGE` on the exact same test split.

---

## 4. LLMs, RAG & Agentic AI

- **Vector Embeddings:** Dense numerical vectors representing the semantic meaning of text so similar concepts lie close together in vector space.
  - *Finiq example:* Embedding fraud investigation playbook chunks with a Hugging Face sentence-transformer model so *"multiple cards on one device"* matches the *Device Sharing & Fraud Ring SOP*.

- **RAG (Retrieval-Augmented Generation):** Retrieving relevant external documents at query time and feeding them into an LLM prompt so answers are grounded in real policies instead of memory alone.
  - *Finiq example:* Fetching the exact card-testing playbook section before the copilot recommends next steps for an investigator.

- **Tool Calling / Function Calling:** Giving an LLM structured schemas for real Python functions so it can request live data instead of guessing.
  - *Finiq example:* The LLM emits a tool call to `get_shap_explanation("TXN-1042")` and waits for the real JSON output before writing its explanation.

- **Agentic Workflow:** A multi-step control loop where an LLM decides *which* tools to call, inspects the results, handles errors, and synthesizes a final response.
  - *Finiq example:* Finiq's copilot gathers risk score, SHAP drivers, SQL history, graph cluster, and policy text before composing an investigation brief.

- **LangGraph:** A graph-based orchestration framework for building stateful, controllable LLM agents with explicit nodes, edges, tool loops, and state schemas.
  - *Finiq example:* Modeling the copilot as a clean LangGraph state machine with a tool-calling node, tool-execution node, and grounded summary synthesis.

- **Hallucination:** When an LLM confidently invents facts, numbers, transaction IDs, or policies that are not supported by real data.
  - *Finiq example:* Claiming `TXN-1042` has risk score `0.94` when the tool actually returned `0.78`.

- **Groundedness:** A measure of how strictly an AI response sticks to the evidence returned by tools and retrieved documents.
  - *Finiq example:* Our agent evaluation suite verifies that every cited score, SHAP feature, transaction ID, and policy reference actually appears in that turn's tool outputs.

---

## 5. Systems, Evaluation & Engineering

- **MLflow:** An open-source platform for tracking experiments, hyperparameters, metrics, and model artifacts across runs.
  - *Finiq example:* Running MLflow locally to log PR-AUC, FPR, Brier score, and training time for every model version.

- **Latency vs. Cost Trade-off:** Balancing response speed against compute/API cost (or token usage).
  - *Finiq example:* Comparing fast free-tier cloud inference (Groq/Gemini API) vs. zero-network local inference (Ollama) by logging response time and token counts per investigation.

- **SQL Read-Only Guardrail:** Restricting an agent's database tool to safe `SELECT` queries with row limits and allowlisted tables to prevent destructive edits or slow runaway queries.
  - *Finiq example:* Ensuring the copilot's `query_related_transactions` tool can never execute `DROP`, `DELETE`, or `UPDATE` on SQLite.
