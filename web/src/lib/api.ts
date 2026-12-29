export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

export interface HealthResponse {
  status: string;
  database_exists: boolean;
  eval_report_exists: boolean;
  total_transactions: number;
  primary_model: string;
}

export interface TransactionListItem {
  tx_id: number;
  amount: number;
  product_cd: string | null;
  card4: string | null;
  card6: string | null;
  device_type: string | null;
  device_info: string | null;
  p_emaildomain: string | null;
  split: string;
  is_fraud_label: number;
  review_status: string;
  raw_score: number;
  calibrated_score: number;
  risk_tier: "High" | "Medium" | "Low" | string;
  has_shap: boolean;
  component_size: number | null;
}

export interface TransactionListResponse {
  total: number;
  page: number;
  page_size: number;
  counts_by_tier: Record<string, number>;
  items: TransactionListItem[];
}

export interface ShapDriver {
  rank: number;
  feature: string;
  value: number | null;
  shap_value: number;
  direction: string;
}

export interface SubgraphNode {
  id: string;
  type: string;
  label: string;
  degree: number;
  is_center: boolean;
  amount: number | null;
  split: string | null;
}

export interface SubgraphEdge {
  source: string;
  target: string;
  type: string;
}

export interface TransactionDetailResponse {
  tx_id: number;
  primary_model: string;
  raw_score: number | null;
  calibrated_score: number | null;
  risk_tier: string;
  all_model_scores: Record<string, number>;
  transaction: Record<string, string | number | null>;
  shap_drivers: ShapDriver[];
  cluster: {
    component_id?: number;
    component_size?: number;
    entity_count?: number;
    max_entity_degree?: number;
  };
  subgraph: {
    center: string;
    nodes: SubgraphNode[];
    edges: SubgraphEdge[];
  };
}

export interface ToolTraceItem {
  tool: string;
  input: Record<string, unknown>;
  ok: boolean;
  error: string | null;
  latency_ms: number;
  output: Record<string, unknown>;
}

export interface InvestigateResponse {
  query: string;
  tx_id: number | null;
  is_refusal: boolean;
  refusal_reason: string | null;
  answer: string;
  suspicious_signals: string[];
  confirmed_fraud_status: string;
  recommended_action: string;
  citations: string[];
  tool_traces: ToolTraceItem[];
  total_latency_ms: number;
  backend: string;
}

export interface EvalReport {
  generated_at: string;
  dataset: {
    name: string;
    test_rows: number;
    test_fraud_count: number;
    test_fraud_rate: number;
  };
  primary_model: string;
  model_comparison: Array<{
    model_name: string;
    pr_auc: number;
    roc_auc: number;
    precision: number;
    recall: number;
    f1: number;
    fpr: number;
    raw_brier_score: number;
    calibrated_brier_score: number;
    raw_ece: number;
    calibrated_ece: number;
    threshold: number;
    train_seconds: number;
  }>;
  calibration: {
    primary_model: string;
    primary: {
      raw_brier: number;
      calibrated_brier: number;
      raw_ece: number;
      calibrated_ece: number;
      raw_bins: Array<{
        bin_label: string;
        count: number;
        mean_pred: number | null;
        frac_pos: number | null;
      }>;
      calibrated_bins: Array<{
        bin_label: string;
        count: number;
        mean_pred: number | null;
        frac_pos: number | null;
      }>;
    };
  };
  subgroup_fairness_audit: {
    model_name: string;
    threshold: number;
    test_rows: number;
    slices: Record<
      string,
      Array<{
        group: string;
        count: number;
        fraud_count: number;
        fraud_rate: number;
        tp: number;
        fp: number;
        tn: number;
        fn: number;
        fpr: number;
        recall: number;
        precision: number;
      }>
    >;
    disparity_summary: Record<
      string,
      {
        highest_fpr_group: string;
        highest_fpr: number;
        lowest_fpr_group: string;
        lowest_fpr: number;
        max_fpr_gap: number;
      }
    >;
  };
  threshold_tradeoffs: Array<{
    threshold: number;
    precision: number;
    recall: number;
    f1: number;
    fpr: number;
    flagged_count: number;
    alert_volume_pct: number;
  }>;
  latency_benchmarks: Record<
    string,
    {
      iterations: number;
      mean_ms: number;
      p50_ms: number;
      p95_ms: number;
    }
  >;
  agent_evaluation: {
    total_queries: number;
    tool_selection_accuracy: number;
    groundedness_rate: number;
    safety_refusal_rate: number;
    safety_cases: number;
    avg_latency_ms: number;
    median_latency_ms: number;
    p95_latency_ms: number;
  };
}

export async function fetchTransactions(params: {
  page?: number;
  pageSize?: number;
  riskTier?: string;
  split?: string;
  search?: string;
}): Promise<TransactionListResponse> {
  const qs = new URLSearchParams();
  qs.set("page", String(params.page ?? 1));
  qs.set("page_size", String(params.pageSize ?? 20));
  if (params.riskTier && params.riskTier !== "All") {
    qs.set("risk_tier", params.riskTier);
  }
  if (params.split) {
    qs.set("split", params.split);
  }
  if (params.search && params.search.trim()) {
    qs.set("search", params.search.trim());
  }
  const res = await fetch(`${API_BASE}/api/transactions?${qs.toString()}`);
  if (!res.ok) throw new Error(`Failed to fetch transactions (${res.status})`);
  return res.json();
}

export async function fetchTransactionDetail(
  txId: number
): Promise<TransactionDetailResponse> {
  const res = await fetch(`${API_BASE}/api/transactions/${txId}`);
  if (!res.ok) throw new Error(`Transaction ${txId} not found (${res.status})`);
  return res.json();
}

export async function postDecision(
  txId: number,
  status: "Unreviewed" | "Step-Up Verification" | "Confirm Fraud" | "Cleared"
) {
  const res = await fetch(`${API_BASE}/api/transactions/${txId}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (!res.ok) throw new Error(`Failed to update decision (${res.status})`);
  return res.json();
}

export async function postInvestigate(
  query: string,
  txId?: number | null
): Promise<InvestigateResponse> {
  const res = await fetch(`${API_BASE}/api/copilot/investigate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, tx_id: txId ?? null }),
  });
  if (!res.ok) throw new Error(`Copilot request failed (${res.status})`);
  return res.json();
}

export async function fetchEvalReport(): Promise<EvalReport> {
  const res = await fetch(`${API_BASE}/api/eval/report`);
  if (!res.ok) throw new Error(`Failed to fetch eval report (${res.status})`);
  return res.json();
}
