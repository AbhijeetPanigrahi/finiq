"use client";

import React from "react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ShapDriver } from "@/lib/api";

export function ShapChart({ drivers }: { drivers: ShapDriver[] }) {
  if (!drivers.length) {
    return (
      <div className="flex h-60 items-center justify-center rounded-xl border border-dashed border-[var(--border)] px-4 text-center text-sm text-[var(--text-muted)]">
        No cached SHAP explanation for this transaction. Top-risk and sampled
        validation/test rows are pre-cached in SQLite.
      </div>
    );
  }

  const data = [...drivers].reverse().map((d) => ({
    feature: d.feature,
    shap: d.shap_value,
    value: d.value,
  }));

  return (
    <div className="h-[280px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 6, right: 18, left: 10, bottom: 6 }}
        >
          <XAxis
            type="number"
            tick={{ fontSize: 11, fill: "var(--text-muted)" }}
            axisLine={{ stroke: "var(--border)" }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="feature"
            width={108}
            tick={{ fontSize: 11, fill: "var(--text)" }}
            axisLine={false}
            tickLine={false}
          />
          <ReferenceLine x={0} stroke="var(--border)" />
          <Tooltip
            cursor={{ fill: "var(--surface-subtle)", opacity: 0.5 }}
            contentStyle={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border)",
              borderRadius: 10,
              fontSize: 12,
              color: "var(--text)",
            }}
            formatter={(val: unknown, _name: unknown, item: { payload?: { value?: number | null } }) => [
              `${Number(val) >= 0 ? "+" : ""}${Number(val).toFixed(4)} (val: ${item?.payload?.value ?? "n/a"})`,
              "SHAP",
            ]}
          />
          <Bar dataKey="shap" radius={[4, 4, 4, 4]}>
            {data.map((entry, idx) => (
              <Cell
                key={idx}
                fill={entry.shap >= 0 ? "#f43f5e" : "#10b981"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
