"""Phase 2: Build the NetworkX heterogeneous transaction-entity graph and export
lightweight cluster/neighborhood lookups for FastAPI, Next.js UI, and LangGraph tools.
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DB_PATH = ROOT_DIR / "data" / "finiq.db"

GRAPH_PATH = PROCESSED_DIR / "entity_graph.pkl"
SUMMARY_PATH = PROCESSED_DIR / "graph_summary.json"

# Entity columns used to build bipartite graph edges
ENTITY_SPECS = [
    ("card_key", "card"),
    ("addr1", "addr"),
    ("DeviceInfo", "device"),
    ("P_emaildomain", "p_email"),
    ("R_emaildomain", "r_email"),
]

# Ignore mega-hub entities (e.g. gmail.com) only when computing tight fraud-ring components
MAX_COMPONENT_HUB_DEGREE = 200


def _clean_entity_value(col: str, val) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "missing", "unk"}:
        return None
    return f"{col}:{s}"


def build_entity_graph(df: pd.DataFrame) -> nx.Graph:
    """Build an undirected bipartite graph linking transactions to shared entities."""
    G = nx.Graph()

    for row in df.itertuples(index=False):
        txn_node = f"txn:{row.TransactionID}"
        G.add_node(
            txn_node,
            node_type="transaction",
            txn_id=int(row.TransactionID),
            amount=float(row.TransactionAmt),
            split=str(row.split),
            is_fraud=int(row.isFraud),
            dt=int(row.TransactionDT),
        )

        for col, ntype in ENTITY_SPECS:
            raw_val = getattr(row, col, None)
            ent_node = _clean_entity_value(ntype, raw_val)
            if ent_node is None:
                continue
            if not G.has_node(ent_node):
                G.add_node(ent_node, node_type=ntype, label=str(raw_val))
            G.add_edge(txn_node, ent_node, edge_type=f"uses_{ntype}")

    return G


def compute_filtered_components(G: nx.Graph, max_hub_degree: int = MAX_COMPONENT_HUB_DEGREE) -> dict[str, tuple[int, int]]:
    """Compute connected components after removing mega-hub entity nodes.
    Returns mapping: txn_node -> (component_id, component_txn_count).
    """
    keep_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("node_type") == "transaction" or G.degree(n) <= max_hub_degree
    ]
    H = G.subgraph(keep_nodes)
    txn_to_comp: dict[str, tuple[int, int]] = {}
    for comp_id, comp in enumerate(nx.connected_components(H)):
        txn_nodes = [n for n in comp if n.startswith("txn:")]
        comp_size = len(txn_nodes)
        for tn in txn_nodes:
            txn_to_comp[tn] = (comp_id, comp_size)
    return txn_to_comp


def export_transaction_subgraph(
    G: nx.Graph,
    txn_id: int,
    max_nodes: int = 35,
    max_neighbors_per_entity: int = 6,
) -> dict:
    """Extract a clean, UI-ready 2-hop neighborhood centered on `txn_id`."""
    center = f"txn:{txn_id}"
    if center not in G:
        return {"center": center, "nodes": [], "edges": []}

    selected_nodes = {center}
    entity_neighbors = sorted(
        list(G.neighbors(center)),
        key=lambda n: G.degree(n),
    )

    for ent in entity_neighbors:
        selected_nodes.add(ent)
        related_txns = [
            n for n in G.neighbors(ent)
            if n != center and n.startswith("txn:")
        ]
        # Prefer most recent or bounded neighbors for clarity
        related_txns = sorted(related_txns, key=lambda n: G.nodes[n].get("dt", 0), reverse=True)
        for rt in related_txns[:max_neighbors_per_entity]:
            if len(selected_nodes) >= max_nodes:
                break
            selected_nodes.add(rt)
        if len(selected_nodes) >= max_nodes:
            break

    sub = G.subgraph(selected_nodes)
    nodes = []
    for n, data in sub.nodes(data=True):
        ntype = data.get("node_type", "unknown")
        nodes.append({
            "id": n,
            "type": ntype,
            "label": str(data.get("txn_id", data.get("label", n))),
            "degree": int(G.degree(n)),
            "is_center": n == center,
            "amount": data.get("amount") if ntype == "transaction" else None,
            "split": data.get("split") if ntype == "transaction" else None,
        })
    edges = [
        {"source": u, "target": v, "type": d.get("edge_type", "related")}
        for u, v, d in sub.edges(data=True)
    ]
    return {"center": center, "nodes": nodes, "edges": edges}


def _persist_cluster_table(txn_to_comp: dict[str, tuple[int, int]], G: nx.Graph) -> None:
    rows = []
    for n, (comp_id, comp_size) in txn_to_comp.items():
        txn_id = int(n.split(":")[1])
        deg = int(G.degree(n))
        ent_degrees = [G.degree(nb) for nb in G.neighbors(n)]
        max_ent_deg = int(max(ent_degrees)) if ent_degrees else 0
        rows.append((txn_id, int(comp_id), int(comp_size), deg, max_ent_deg))

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS graph_clusters (
                TransactionID INTEGER PRIMARY KEY,
                component_id INTEGER NOT NULL,
                component_size INTEGER NOT NULL,
                entity_count INTEGER NOT NULL,
                max_entity_degree INTEGER NOT NULL,
                FOREIGN KEY (TransactionID) REFERENCES transactions(TransactionID)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gc_comp ON graph_clusters(component_id)")
        conn.execute("DELETE FROM graph_clusters")
        conn.executemany(
            """
            INSERT INTO graph_clusters
            (TransactionID, component_id, component_size, entity_count, max_entity_degree)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sample_path = PROCESSED_DIR / "sample_transactions.parquet"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing {sample_path}. Run Phase 1 first.")

    df = pd.read_parquet(sample_path)
    print(f"Building NetworkX entity graph from {len(df):,} transactions...")
    G = build_entity_graph(df)

    with GRAPH_PATH.open("wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    txn_to_comp = compute_filtered_components(G, MAX_COMPONENT_HUB_DEGREE)
    _persist_cluster_table(txn_to_comp, G)

    # Summarize graph topology
    type_counts: dict[str, int] = {}
    for _, d in G.nodes(data=True):
        t = d.get("node_type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    comp_sizes: dict[int, int] = {}
    for _, (cid, csize) in txn_to_comp.items():
        comp_sizes[cid] = csize
    sizes_list = sorted(comp_sizes.values(), reverse=True)

    summary = {
        "total_nodes": int(G.number_of_nodes()),
        "total_edges": int(G.number_of_edges()),
        "node_types": type_counts,
        "max_component_hub_degree": MAX_COMPONENT_HUB_DEGREE,
        "num_filtered_components": int(len(sizes_list)),
        "largest_component_txns": int(sizes_list[0]) if sizes_list else 0,
        "top_10_component_sizes": [int(x) for x in sizes_list[:10]],
        "pct_txns_in_multi_txn_component": float(
            sum(1 for _, (_, cs) in txn_to_comp.items() if cs >= 2) / max(len(txn_to_comp), 1)
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print("Saved entity graph and graph_summary.json:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
