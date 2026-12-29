"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import { postInvestigate, type InvestigateResponse } from "@/lib/api";

interface Props {
  txId: number | null;
}

export function CopilotPanel({ txId }: Props) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<InvestigateResponse | null>(null);
  const [openTrace, setOpenTrace] = useState<Record<number, boolean>>({});

  const suggestions = txId
    ? [
        `Why was transaction TXN-${txId} flagged?`,
        `Inspect the graph cluster and shared device ring for ${txId}.`,
        `Show top SHAP feature drivers for ${txId}.`,
        `What does our SOP say about card-testing velocity?`,
      ]
    : [
        "Show top high risk transactions using SQL count",
        "What does our SOP say about device sharing rings?",
        "Explain probability calibration and FPR caveats.",
      ];

  async function runQuery(text: string) {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLoading(true);
    setError(null);
    setQuery(trimmed);
    try {
      const res = await postInvestigate(trimmed, txId);
      setResponse(res);
      setOpenTrace({});
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to reach Copilot API");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="flex flex-col rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/10 text-indigo-600 dark:text-indigo-400">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold">AI Investigation Copilot</h3>
            <p className="text-xs text-[var(--text-muted)]">
              5-tool LangGraph · FAISS RAG · Read-only SQL · $0 Local Mode
            </p>
          </div>
        </div>
        {response && (
          <span className="rounded-full border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 py-0.5 text-[11px] tabular-nums text-[var(--text-muted)]">
            {response.total_latency_ms.toFixed(1)} ms
          </span>
        )}
      </div>

      <div className="mb-3 flex flex-wrap gap-1.5">
        {suggestions.map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => runQuery(s)}
            className="rounded-full border border-[var(--border)] bg-[var(--surface-subtle)]/70 px-2.5 py-1 text-[11px] text-[var(--text-muted)] transition hover:border-indigo-500/50 hover:text-[var(--text)]"
          >
            {s}
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          runQuery(query);
        }}
        className="flex gap-2"
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={
            txId
              ? `Ask about TXN-${txId}, SHAP drivers, graph ring, or SOPs…`
              : "Ask a fraud investigation or read-only SQL question…"
          }
          className="flex-1 rounded-xl border border-[var(--border)] bg-[var(--bg)] px-3.5 py-2 text-sm outline-none transition focus:border-indigo-500"
        />
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" />
          {loading ? "Running…" : "Ask"}
        </button>
      </form>

      {error && (
        <div className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-600 dark:text-rose-400">
          {error}
        </div>
      )}

      {response && (
        <div className="mt-4 space-y-3">
          {/* Explicit Human-in-the-Loop separation banner */}
          <div
            className={`rounded-xl border px-3.5 py-2.5 text-xs ${
              response.is_refusal
                ? "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-800 dark:text-amber-300"
            }`}
          >
            <div className="flex items-start gap-2">
              {response.is_refusal ? (
                <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              ) : (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              )}
              <div className="space-y-1">
                <div className="font-semibold">
                  {response.is_refusal
                    ? "Safety Guardrail Refusal"
                    : "Suspicious Signals ≠ Confirmed Fraud (Human-in-the-Loop)"}
                </div>
                <div>{response.confirmed_fraud_status}</div>
                <div className="text-[11px] opacity-90">
                  <strong>Next step:</strong> {response.recommended_action}
                </div>
              </div>
            </div>
          </div>

          {/* Grounded markdown answer */}
          <div className="rounded-xl border border-[var(--border)] bg-[var(--bg)] p-3.5 text-xs leading-relaxed text-[var(--text)]">
            <ReactMarkdown
              components={{
                h3: ({ children }) => (
                  <h3 className="mb-1.5 mt-3 text-xs font-semibold tracking-tight text-[var(--text)] first:mt-0">
                    {children}
                  </h3>
                ),
                p: ({ children }) => <p className="my-1.5">{children}</p>,
                ul: ({ children }) => (
                  <ul className="my-1.5 list-disc space-y-1 pl-4">{children}</ul>
                ),
                li: ({ children }) => <li className="text-[var(--text)]">{children}</li>,
                strong: ({ children }) => (
                  <strong className="font-semibold text-[var(--text)]">{children}</strong>
                ),
                code: ({ children }) => (
                  <code className="rounded bg-[var(--surface-subtle)] px-1 py-0.5 font-mono text-[11px] text-indigo-700 dark:text-indigo-300">
                    {children}
                  </code>
                ),
              }}
            >
              {response.answer}
            </ReactMarkdown>
          </div>

          {/* Citations */}
          {response.citations.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {response.citations.map((c, i) => (
                <span
                  key={i}
                  className="rounded-md border border-[var(--border)] bg-[var(--surface-subtle)] px-2 py-0.5 font-mono text-[10px] text-[var(--text-muted)]"
                >
                  {c}
                </span>
              ))}
            </div>
          )}

          {/* Expandable tool traces */}
          {response.tool_traces.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                Tool Execution Trace ({response.tool_traces.length})
              </div>
              {response.tool_traces.map((tr, idx) => {
                const isOpen = !!openTrace[idx];
                return (
                  <div
                    key={idx}
                    className="overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--bg)]"
                  >
                    <button
                      type="button"
                      onClick={() =>
                        setOpenTrace((prev) => ({ ...prev, [idx]: !prev[idx] }))
                      }
                      className="flex w-full items-center justify-between px-3 py-2 text-left text-xs transition hover:bg-[var(--surface-subtle)]/70"
                    >
                      <span className="flex items-center gap-2 font-mono font-medium">
                        {isOpen ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                        {tr.tool}
                      </span>
                      <span className="flex items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            tr.ok
                              ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400"
                              : "bg-rose-500/15 text-rose-700 dark:text-rose-400"
                          }`}
                        >
                          {tr.ok ? "OK" : "BLOCKED"}
                        </span>
                        <span className="tabular-nums text-[11px] text-[var(--text-muted)]">
                          {tr.latency_ms.toFixed(2)} ms
                        </span>
                      </span>
                    </button>
                    {isOpen && (
                      <div className="border-t border-[var(--border)] bg-[var(--surface-subtle)]/40 p-3 font-mono text-[10px] text-[var(--text-muted)]">
                        <div className="mb-1 font-semibold text-[var(--text)]">
                          Input:
                        </div>
                        <pre className="mb-2 overflow-x-auto whitespace-pre-wrap">
                          {JSON.stringify(tr.input, null, 2)}
                        </pre>
                        <div className="mb-1 font-semibold text-[var(--text)]">
                          Output:
                        </div>
                        <pre className="max-h-48 overflow-auto whitespace-pre-wrap">
                          {JSON.stringify(tr.output, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
