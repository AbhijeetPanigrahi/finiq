"use client";

import React, { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EvalReport } from "@/lib/api";

export function EvalView({ report }: { report: EvalReport }) {
  const sliceNames = Object.keys(report.subgroup_fairness_audit.slices);
  const [activeSlice, setActiveSlice] = useState(sliceNames[0] || "ProductCD");

  const calibrationData = useMemo(() => {
    const raw = report.calibration.primary.raw_bins;
    const cal = report.calibration.primary.calibrated_bins;
    return cal
      .map((cb, idx) => ({
        bin: cb.bin_label,
        calibrated_pred: cb.mean_pred,
        calibrated_actual: cb.frac_pos,
        raw_pred: raw[idx]?.mean_pred ?? null,
        raw_actual: raw[idx]?.frac_pos ?? null,
        count: cb.count,
      }))
      .filter((d) => d.count > 0 && d.calibrated_pred !== null);
  }, [report]);

  const activeSliceRows = report.subgroup_fairness_audit.slices[activeSlice] || [];
  const activeDisparity =
    report.subgroup_fairness_audit.disparity_summary[activeSlice];

  const latEntries = [
    { key: "shap_sqlite_lookup", label: "SHAP SQLite Lookup" },
    { key: "risk_score_sqlite_lookup", label: "Risk Score Lookup" },
    { key: "single_txn_lightgbm_scoring", label: "LightGBM Inference" },
    { key: "graph_cluster_lookup", label: "Graph Cluster Lookup" },
  ];

  return (
    <div className="space-y-6">
      {/* Top KPI strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--text-muted)]">Best PR-AUC (LightGBM)</div>
          <div className="mt-1 text-2xl font-semibold tabular-nums">
            {report.model_comparison[0]?.pr_auc.toFixed(4)}
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            {report.dataset.test_rows.toLocaleString()} chronological test rows
          </div>
        </div>
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--text-muted)]">Calibrated ECE (LightGBM)</div>
          <div className="mt-1 text-2xl font-semibold tabular-nums">
            {report.calibration.primary.calibrated_ece.toFixed(4)}
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            Raw ECE: {report.calibration.primary.raw_ece.toFixed(4)}
          </div>
        </div>
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--text-muted)]">Copilot Groundedness</div>
          <div className="mt-1 text-2xl font-semibold tabular-nums">
            {(report.agent_evaluation.groundedness_rate * 100).toFixed(0)}%
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            {report.agent_evaluation.total_queries} queries · Tool acc{" "}
            {(report.agent_evaluation.tool_selection_accuracy * 100).toFixed(0)}%
          </div>
        </div>
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
          <div className="text-xs text-[var(--text-muted)]">Safety Refusal Rate</div>
          <div className="mt-1 text-2xl font-semibold tabular-nums text-emerald-600 dark:text-emerald-400">
            {(report.agent_evaluation.safety_refusal_rate * 100).toFixed(0)}%
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
            Median copilot: {report.agent_evaluation.median_latency_ms.toFixed(2)} ms
          </div>
        </div>
      </div>

      {/* 6-model comparison table */}
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold">6-Model Benchmark (Phases 1–2)</h2>
            <p className="text-xs text-[var(--text-muted)]">
              Sorted by PR-AUC on the identical 7,500-row chronological holdout split.
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] text-[var(--text-muted)]">
                <th className="py-2.5 pr-4 font-medium">Model</th>
                <th className="py-2.5 px-3 font-medium">PR-AUC</th>
                <th className="py-2.5 px-3 font-medium">ROC-AUC</th>
                <th className="py-2.5 px-3 font-medium">Precision</th>
                <th className="py-2.5 px-3 font-medium">Recall</th>
                <th className="py-2.5 px-3 font-medium">FPR</th>
                <th className="py-2.5 px-3 font-medium">Raw → Cal Brier</th>
                <th className="py-2.5 px-3 font-medium">Raw → Cal ECE</th>
                <th className="py-2.5 pl-3 text-right font-medium">Train (s)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {report.model_comparison.map((m, idx) => (
                <tr key={m.model_name} className={idx === 0 ? "bg-indigo-500/5" : ""}>
                  <td className="py-2.5 pr-4 font-mono font-medium">
                    {m.model_name}
                    {idx === 0 && (
                      <span className="ml-2 rounded-full bg-indigo-500/15 px-2 py-0.5 font-sans text-[10px] font-semibold text-indigo-600 dark:text-indigo-400">
                        Primary
                      </span>
                    )}
                  </td>
                  <td className="py-2.5 px-3 tabular-nums font-semibold">{m.pr_auc.toFixed(4)}</td>
                  <td className="py-2.5 px-3 tabular-nums">{m.roc_auc.toFixed(4)}</td>
                  <td className="py-2.5 px-3 tabular-nums">{m.precision.toFixed(3)}</td>
                  <td className="py-2.5 px-3 tabular-nums">{m.recall.toFixed(3)}</td>
                  <td className="py-2.5 px-3 tabular-nums">{(m.fpr * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-3 tabular-nums text-[var(--text-muted)]">
                    {m.raw_brier_score.toFixed(4)} →{" "}
                    <span className="text-[var(--text)]">{m.calibrated_brier_score.toFixed(4)}</span>
                  </td>
                  <td className="py-2.5 px-3 tabular-nums text-[var(--text-muted)]">
                    {m.raw_ece.toFixed(4)} →{" "}
                    <span className="text-[var(--text)]">{m.calibrated_ece.toFixed(4)}</span>
                  </td>
                  <td className="py-2.5 pl-3 text-right tabular-nums text-[var(--text-muted)]">
                    {m.train_seconds.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Calibration Curve & Threshold Trade-off */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <h3 className="text-sm font-semibold">Reliability / Calibration Curve</h3>
          <p className="mb-3 text-xs text-[var(--text-muted)]">
            Observed fraud frequency vs. predicted probability bin ({report.primary_model}).
          </p>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationData} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis
                  dataKey="calibrated_pred"
                  type="number"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: "var(--text-muted)" }}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: 1, y: 1 },
                  ]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--surface)",
                    borderColor: "var(--border)",
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="calibrated_actual"
                  name="Calibrated (Isotonic)"
                  stroke="#6366f1"
                  strokeWidth={2.2}
                  dot={{ r: 3.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <h3 className="text-sm font-semibold">Threshold Trade-off Curve</h3>
          <p className="mb-3 text-xs text-[var(--text-muted)]">
            Precision, Recall, and FPR across decision cutoffs.
          </p>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={report.threshold_tradeoffs}
                margin={{ top: 8, right: 12, bottom: 8, left: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                <XAxis dataKey="threshold" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--surface)",
                    borderColor: "var(--border)",
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="precision" stroke="#10b981" strokeWidth={2} />
                <Line type="monotone" dataKey="recall" stroke="#6366f1" strokeWidth={2} />
                <Line type="monotone" dataKey="fpr" stroke="#f43f5e" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Subgroup FPR Fairness Audit */}
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold">Subgroup FPR Fairness Audit</h3>
            <p className="text-xs text-[var(--text-muted)]">
              LightGBM @ threshold {report.subgroup_fairness_audit.threshold} ·{" "}
              {activeDisparity
                ? `Max FPR gap: ${(activeDisparity.max_fpr_gap * 100).toFixed(2)}% (${activeDisparity.highest_fpr_group} vs ${activeDisparity.lowest_fpr_group})`
                : "Test split breakdown"}
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {sliceNames.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setActiveSlice(s)}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  activeSlice === s
                    ? "border-indigo-600 bg-indigo-600 text-white"
                    : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-muted)] hover:text-[var(--text)]"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <div className="h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={activeSliceRows} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="group" tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
              <YAxis tick={{ fontSize: 11, fill: "var(--text-muted)" }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: "var(--surface)",
                  borderColor: "var(--border)",
                  borderRadius: 10,
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="fpr" name="FPR" fill="#f43f5e" radius={[4, 4, 0, 0]} />
              <Bar dataKey="recall" name="Recall" fill="#6366f1" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Latency Benchmark Cards */}
      <div>
        <h3 className="mb-3 text-sm font-semibold">Single-Transaction Latency (p50 / p95)</h3>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {latEntries.map(({ key, label }) => {
            const stats = report.latency_benchmarks[key];
            if (!stats) return null;
            return (
              <div
                key={key}
                className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4"
              >
                <div className="text-xs text-[var(--text-muted)]">{label}</div>
                <div className="mt-1.5 flex items-baseline gap-2 tabular-nums">
                  <span className="text-xl font-semibold">{stats.p50_ms.toFixed(2)} ms</span>
                  <span className="text-[11px] text-[var(--text-muted)]">p50</span>
                </div>
                <div className="mt-0.5 text-[11px] tabular-nums text-[var(--text-muted)]">
                  p95: {stats.p95_ms.toFixed(2)} ms · n={stats.iterations}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
