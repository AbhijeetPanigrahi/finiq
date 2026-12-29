"use client";

import React, { useMemo, useState } from "react";
import type { SubgraphEdge, SubgraphNode } from "@/lib/api";

interface Props {
  nodes: SubgraphNode[];
  edges: SubgraphEdge[];
}

const TYPE_COLOR: Record<string, string> = {
  transaction: "#6366f1", // indigo
  card: "#0ea5e9", // sky
  device: "#f43f5e", // rose
  addr: "#f59e0b", // amber
  p_email: "#10b981", // emerald
  r_email: "#8b5cf6", // violet
};

const TYPE_LABEL: Record<string, string> = {
  transaction: "Transaction",
  card: "Card",
  device: "Device",
  addr: "Billing Addr",
  p_email: "P-Email",
  r_email: "R-Email",
};

export function SubgraphView({ nodes, edges }: Props) {
  const [hovered, setHovered] = useState<SubgraphNode | null>(null);

  const layout = useMemo(() => {
    const cx = 240;
    const cy = 165;
    const pos: Record<string, { x: number; y: number }> = {};

    const center = nodes.find((n) => n.is_center);
    const entities = nodes.filter((n) => n.type !== "transaction");
    const peers = nodes.filter((n) => n.type === "transaction" && !n.is_center);

    if (center) pos[center.id] = { x: cx, y: cy };

    entities.forEach((n, i) => {
      const angle = (2 * Math.PI * i) / Math.max(entities.length, 1) - Math.PI / 2;
      pos[n.id] = { x: cx + Math.cos(angle) * 78, y: cy + Math.sin(angle) * 68 };
    });

    peers.forEach((n, i) => {
      const angle = (2 * Math.PI * i) / Math.max(peers.length, 1) - Math.PI / 2 + 0.25;
      pos[n.id] = { x: cx + Math.cos(angle) * 165, y: cy + Math.sin(angle) * 130 };
    });

    return pos;
  }, [nodes]);

  if (!nodes.length) {
    return (
      <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-[var(--border)] text-sm text-[var(--text-muted)]">
        No entity graph connections available for this transaction.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="relative overflow-hidden rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/40">
        <svg viewBox="0 0 480 330" className="h-[300px] w-full">
          {edges.map((e, idx) => {
            const p1 = layout[e.source];
            const p2 = layout[e.target];
            if (!p1 || !p2) return null;
            const isHighlighted =
              hovered && (hovered.id === e.source || hovered.id === e.target);
            return (
              <line
                key={idx}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={isHighlighted ? "#6366f1" : "currentColor"}
                strokeOpacity={isHighlighted ? 0.9 : 0.2}
                strokeWidth={isHighlighted ? 2 : 1.1}
              />
            );
          })}

          {nodes.map((n) => {
            const p = layout[n.id];
            if (!p) return null;
            const fill = n.is_center ? "#4f46e5" : TYPE_COLOR[n.type] || "#64748b";
            const r = n.is_center ? 16 : n.type === "transaction" ? 7 : 11;
            const isHovered = hovered?.id === n.id;
            return (
              <g
                key={n.id}
                transform={`translate(${p.x}, ${p.y})`}
                onMouseEnter={() => setHovered(n)}
                onMouseLeave={() => setHovered(null)}
                className="cursor-pointer"
              >
                {n.is_center && (
                  <circle r={22} fill={fill} fillOpacity={0.18} />
                )}
                <circle
                  r={isHovered ? r + 2.5 : r}
                  fill={fill}
                  stroke="#ffffff"
                  strokeWidth={n.is_center ? 2.5 : 1.5}
                />
                {(n.is_center || n.type !== "transaction") && (
                  <text
                    y={r + 12}
                    textAnchor="middle"
                    className="fill-[var(--text)] text-[9px] font-medium"
                  >
                    {n.is_center
                      ? `TXN-${n.label}`
                      : n.label.length > 14
                        ? `${n.label.slice(0, 13)}…`
                        : n.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {hovered && (
          <div className="absolute right-3 top-3 max-w-[210px] rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2 text-xs shadow-sm">
            <div className="font-semibold text-[var(--text)]">
              {hovered.is_center ? `TXN-${hovered.label} (Center)` : hovered.label}
            </div>
            <div className="mt-0.5 text-[var(--text-muted)]">
              Type: {TYPE_LABEL[hovered.type] || hovered.type} · Degree:{" "}
              <span className="tabular-nums font-medium text-[var(--text)]">
                {hovered.degree}
              </span>
            </div>
            {hovered.amount != null && (
              <div className="text-[var(--text-muted)]">
                Amount: ${hovered.amount.toFixed(2)} ({hovered.split})
              </div>
            )}
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-3 text-[11px] text-[var(--text-muted)]">
        {Object.entries(TYPE_LABEL).map(([k, label]) => (
          <span key={k} className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: TYPE_COLOR[k] }}
            />
            {label}
          </span>
        ))}
      </div>
    </div>
  );
}
