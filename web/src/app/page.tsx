"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  ListFilter,
  Moon,
  Search,
  ShieldCheck,
  Sun,
} from "lucide-react";
import {
  fetchEvalReport,
  fetchTransactionDetail,
  fetchTransactions,
  postDecision,
  type EvalReport,
  type TransactionDetailResponse,
  type TransactionListResponse,
} from "@/lib/api";
import { CopilotPanel } from "@/components/CopilotPanel";
import { EvalView } from "@/components/EvalView";
import { ShapChart } from "@/components/ShapChart";
import { SubgraphView } from "@/components/SubgraphView";

type Tab = "queue" | "inspector" | "eval";

const TIER_STYLES: Record<string, string> = {
  High: "bg-rose-500/12 text-rose-700 border-rose-500/25 dark:text-rose-400",
  Medium:
    "bg-amber-500/12 text-amber-700 border-amber-500/25 dark:text-amber-300",
  Low: "bg-emerald-500/12 text-emerald-700 border-emerald-500/25 dark:text-emerald-400",
};

export default function HomePage() {
  const [dark, setDark] = useState(false);
  const [tab, setTab] = useState<Tab>("queue");

  // Queue state
  const [tier, setTier] = useState<string>("All");
  const [search, setSearch] = useState<string>("");
  const [page, setPage] = useState<number>(1);
  const [queueData, setQueueData] = useState<TransactionListResponse | null>(
    null
  );
  const [queueError, setQueueError] = useState<string | null>(null);
  const [queueLoading, setQueueLoading] = useState<boolean>(false);

  // Inspector state
  const [selectedTxId, setSelectedTxId] = useState<number | null>(null);
  const [detail, setDetail] = useState<TransactionDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [decisionBusy, setDecisionBusy] = useState<boolean>(false);

  // Eval state
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  useEffect(() => {
    let active = true;
    setQueueLoading(true);
    setQueueError(null);
    fetchTransactions({
      page,
      pageSize: 15,
      riskTier: tier,
      split: "test",
      search,
    })
      .then((res) => {
        if (!active) return;
        setQueueData(res);
        if (selectedTxId === null && res.items.length > 0) {
          setSelectedTxId(res.items[0].tx_id);
        }
      })
      .catch((e) => {
        if (!active) return;
        setQueueError(e instanceof Error ? e.message : "API unreachable");
      })
      .finally(() => {
        if (active) setQueueLoading(false);
      });
    return () => {
      active = false;
    };
  }, [page, tier, search]);

  useEffect(() => {
    if (selectedTxId === null) return;
    let active = true;
    setDetailLoading(true);
    fetchTransactionDetail(selectedTxId)
      .then((res) => {
        if (active) setDetail(res);
      })
      .catch(() => {
        if (active) setDetail(null);
      })
      .finally(() => {
        if (active) setDetailLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedTxId]);

  useEffect(() => {
    if (tab !== "eval" || evalReport) return;
    fetchEvalReport()
      .then(setEvalReport)
      .catch((e) =>
        setEvalError(e instanceof Error ? e.message : "Failed to load eval report")
      );
  }, [tab, evalReport]);

  function openInspector(txId: number) {
    setSelectedTxId(txId);
    setTab("inspector");
  }

  async function handleDecision(
    status: "Unreviewed" | "Step-Up Verification" | "Confirm Fraud" | "Cleared"
  ) {
    if (!detail) return;
    setDecisionBusy(true);
    try {
      await postDecision(detail.tx_id, status);
      setDetail({
        ...detail,
        transaction: { ...detail.transaction, review_status: status },
      });
    } finally {
      setDecisionBusy(false);
    }
  }

  const totalPages = queueData
    ? Math.max(1, Math.ceil(queueData.total / queueData.page_size))
    : 1;

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)]">
      {/* Top Navigation */}
      <header className="sticky top-0 z-20 border-b border-[var(--border)] bg-[var(--surface)]/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <ShieldCheck className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight">Finiq</div>
              <div className="text-[11px] text-[var(--text-muted)]">
                Graph-Aware Fraud Detection &amp; AI Copilot
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/60 p-1">
            <button
              type="button"
              onClick={() => setTab("queue")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "queue"
                  ? "bg-[var(--surface)] text-[var(--text)] shadow-xs"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              <ListFilter className="h-3.5 w-3.5" />
              Triage Queue
            </button>
            <button
              type="button"
              onClick={() => setTab("inspector")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "inspector"
                  ? "bg-[var(--surface)] text-[var(--text)] shadow-xs"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              <Activity className="h-3.5 w-3.5" />
              Inspector &amp; Copilot
            </button>
            <button
              type="button"
              onClick={() => setTab("eval")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "eval"
                  ? "bg-[var(--surface)] text-[var(--text)] shadow-xs"
                  : "text-[var(--text-muted)] hover:text-[var(--text)]"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              Model Evaluation
            </button>
          </nav>

          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            aria-label="Toggle theme"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)] transition hover:text-[var(--text)]"
          >
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-6">
        {/* VIEW 1: TRIAGE QUEUE */}
        {tab === "queue" && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-lg font-semibold tracking-tight">
                  Flagged Transactions Queue
                </h1>
                <p className="text-xs text-[var(--text-muted)]">
                  Chronological test split (7,500 rows) ranked by calibrated
                  LightGBM fraud probability. Click any row to inspect SHAP,
                  entity graph, and Copilot.
                </p>
              </div>
              <div className="relative w-64">
                <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-[var(--text-muted)]" />
                <input
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search TXN ID…"
                  className="w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] py-2 pl-8 pr-3 text-xs outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            {/* Filter chips */}
            <div className="flex flex-wrap items-center gap-2">
              {(["All", "High", "Medium", "Low"] as const).map((t) => {
                const count =
                  t === "All"
                    ? Object.values(queueData?.counts_by_tier || {}).reduce(
                        (a, b) => a + b,
                        0
                      )
                    : queueData?.counts_by_tier[t] ?? 0;
                return (
                  <button
                    key={t}
                    type="button"
                    onClick={() => {
                      setTier(t);
                      setPage(1);
                    }}
                    className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                      tier === t
                        ? "border-indigo-600 bg-indigo-600 text-white"
                        : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    {t}{" "}
                    <span className="ml-1 tabular-nums opacity-80">
                      {queueData ? count.toLocaleString() : "—"}
                    </span>
                  </button>
                );
              })}
            </div>

            {queueError && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-600 dark:text-rose-400">
                Could not connect to FastAPI backend ({queueError}). Start the
                API server with{" "}
                <code className="rounded bg-rose-500/10 px-1.5 py-0.5">
                  uvicorn src.api.main:app --reload
                </code>
                .
              </div>
            )}

            <div className="overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)]">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)]/50 text-[var(--text-muted)]">
                      <th className="px-4 py-3 font-medium">Transaction</th>
                      <th className="px-3 py-3 font-medium">Risk Tier</th>
                      <th className="px-3 py-3 font-medium">Cal. Prob.</th>
                      <th className="px-3 py-3 font-medium">Amount</th>
                      <th className="px-3 py-3 font-medium">Card / Product</th>
                      <th className="px-3 py-3 font-medium">Cluster</th>
                      <th className="px-3 py-3 font-medium">Review Status</th>
                      <th className="px-4 py-3 text-right font-medium">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]">
                    {queueLoading && !queueData && (
                      <tr>
                        <td
                          colSpan={8}
                          className="px-4 py-10 text-center text-[var(--text-muted)]"
                        >
                          Loading transactions…
                        </td>
                      </tr>
                    )}
                    {queueData?.items.map((row) => (
                      <tr
                        key={row.tx_id}
                        onClick={() => openInspector(row.tx_id)}
                        className="cursor-pointer transition hover:bg-[var(--surface-subtle)]/60"
                      >
                        <td className="px-4 py-3 font-mono font-medium">
                          TXN-{row.tx_id}
                        </td>
                        <td className="px-3 py-3">
                          <span
                            className={`inline-flex rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                              TIER_STYLES[row.risk_tier] || ""
                            }`}
                          >
                            {row.risk_tier}
                          </span>
                        </td>
                        <td className="px-3 py-3 tabular-nums font-semibold">
                          {(row.calibrated_score * 100).toFixed(1)}%
                        </td>
                        <td className="px-3 py-3 tabular-nums">
                          ${row.amount.toFixed(2)}
                        </td>
                        <td className="px-3 py-3 text-[var(--text-muted)]">
                          {row.card4 || "—"} {row.card6 || ""} ·{" "}
                          {row.product_cd || "—"}
                        </td>
                        <td className="px-3 py-3 tabular-nums text-[var(--text-muted)]">
                          {row.component_size ?? "—"} txns
                        </td>
                        <td className="px-3 py-3 text-[var(--text-muted)]">
                          {row.review_status}
                        </td>
                        <td className="px-4 py-3 text-right font-medium text-indigo-600 dark:text-indigo-400">
                          Inspect →
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="flex items-center justify-between border-t border-[var(--border)] px-4 py-2.5 text-xs text-[var(--text-muted)]">
                <span>
                  Page <span className="tabular-nums font-medium text-[var(--text)]">{page}</span> of{" "}
                  <span className="tabular-nums">{totalPages}</span> (
                  {queueData?.total.toLocaleString() ?? 0} rows)
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--border)] hover:bg-[var(--surface-subtle)] disabled:opacity-40"
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={page >= totalPages}
                    onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                    className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-[var(--border)] hover:bg-[var(--surface-subtle)] disabled:opacity-40"
                  >
                    <ChevronRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* VIEW 2: TRANSACTION INSPECTOR & COPILOT */}
        {tab === "inspector" && (
          <div className="space-y-5">
            {detailLoading && !detail && (
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-10 text-center text-sm text-[var(--text-muted)]">
                Loading transaction details…
              </div>
            )}

            {detail && (
              <>
                <div className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2.5">
                      <h1 className="font-mono text-xl font-semibold">
                        TXN-{detail.tx_id}
                      </h1>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                          TIER_STYLES[detail.risk_tier] || ""
                        }`}
                      >
                        {detail.risk_tier} Risk
                      </span>
                      <span className="rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-0.5 text-xs text-[var(--text-muted)]">
                        {String(detail.transaction.review_status || "Unreviewed")}
                      </span>
                    </div>
                    <p className="text-xs text-[var(--text-muted)]">
                      Calibrated LightGBM:{" "}
                      <strong className="tabular-nums text-[var(--text)]">
                        {((detail.calibrated_score ?? 0) * 100).toFixed(1)}%
                      </strong>{" "}
                      (raw {detail.raw_score?.toFixed(4)}) · Amount:{" "}
                      <strong className="tabular-nums text-[var(--text)]">
                        ${Number(detail.transaction.amount ?? 0).toFixed(2)}
                      </strong>{" "}
                      · {String(detail.transaction.card4 || "—")}{" "}
                      {String(detail.transaction.card6 || "")} · Product{" "}
                      {String(detail.transaction.product_cd || "—")}
                    </p>
                  </div>

                  {/* Human-in-the-loop decision buttons */}
                  <div className="flex flex-wrap gap-1.5">
                    {(
                      [
                        "Step-Up Verification",
                        "Cleared",
                        "Confirm Fraud",
                      ] as const
                    ).map((status) => (
                      <button
                        key={status}
                        type="button"
                        disabled={decisionBusy}
                        onClick={() => handleDecision(status)}
                        className={`rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                          detail.transaction.review_status === status
                            ? "border-indigo-600 bg-indigo-600 text-white"
                            : "border-[var(--border)] bg-[var(--surface-subtle)]/70 text-[var(--text)] hover:border-indigo-500/60"
                        }`}
                      >
                        {status}
                      </button>
                    ))}
                  </div>
                </div>

                {/* SHAP + Entity Graph */}
                <div className="grid gap-5 lg:grid-cols-2">
                  <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
                    <h2 className="text-sm font-semibold">
                      SHAP Feature Contributions
                    </h2>
                    <p className="mb-3 text-xs text-[var(--text-muted)]">
                      Positive (rose) increases fraud risk; negative (emerald)
                      reduces risk.
                    </p>
                    <ShapChart drivers={detail.shap_drivers} />
                  </div>

                  <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
                    <h2 className="text-sm font-semibold">
                      Entity Graph Neighborhood
                    </h2>
                    <p className="mb-3 text-xs text-[var(--text-muted)]">
                      Component #{detail.cluster.component_id ?? "—"} ·{" "}
                      {detail.cluster.component_size ?? 0} txns ·{" "}
                      {detail.subgraph.nodes.length} nodes /{" "}
                      {detail.subgraph.edges.length} edges shown.
                    </p>
                    <SubgraphView
                      nodes={detail.subgraph.nodes}
                      edges={detail.subgraph.edges}
                    />
                  </div>
                </div>

                {/* Embedded Copilot Panel */}
                <CopilotPanel txId={detail.tx_id} />
              </>
            )}
          </div>
        )}

        {/* VIEW 3: MODEL EVALUATION & FAIRNESS */}
        {tab === "eval" && (
          <div>
            {evalError && (
              <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-xs text-rose-600">
                {evalError}
              </div>
            )}
            {!evalReport && !evalError && (
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-10 text-center text-sm text-[var(--text-muted)]">
                Loading consolidated evaluation report…
              </div>
            )}
            {evalReport && <EvalView report={evalReport} />}
          </div>
        )}
      </main>
    </div>
  );
}
