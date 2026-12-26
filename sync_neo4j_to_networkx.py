"""
sync_neo4j_to_networkx.py
=========================
Đồng bộ toàn bộ đồ thị hiện tại từ Neo4j (nodes + labels + properties + relationships)
về file snapshot cục bộ cho NetworkX (`dataset/neo4j_networkx_snapshot.pkl`),
giúp chế độ offline (`_use_local_graph`) có dữ liệu khớp 100% với Neo4j.

Cách chạy:
  python sync_neo4j_to_networkx.py
"""

import os
import sys
import json
import time
import pickle
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import networkx as nx
from neo4j import GraphDatabase

import config

SNAPSHOT_PKL = os.path.join(config.DATASET_DIR, "neo4j_networkx_snapshot.pkl")
SNAPSHOT_META_JSON = os.path.join(config.DATASET_DIR, "neo4j_snapshot_stats.json")


def export_neo4j_to_networkx():
    print("=" * 75)
    print("  ĐỒNG BỘ ĐỒ THỊ TỪ NEO4J SANG NETWORKX (OFFLINE SNAPSHOT)")
    print(f"  URI: {config.NEO4J_URI}")
    print("=" * 75)

    t0 = time.time()
    driver = GraphDatabase.driver(
        config.NEO4J_URI,
        auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
        connection_timeout=15,
    )

    G = nx.MultiDiGraph()
    edge_type_counts = Counter()

    try:
        db_kwargs = {"database": config.NEO4J_DATABASE} if getattr(config, "NEO4J_DATABASE", None) else {}
        with driver.session(**db_kwargs) as session:
            # 1. Kiểm tra kết nối
            session.run("RETURN 1 AS ping").single()
            print("\n[1/3] Kết nối Neo4j thành công. Đang tải toàn bộ Nodes...")

            # 2. Tải toàn bộ Nodes + properties + labels
            node_query = """
            MATCH (n)
            WHERE n.node_id IS NOT NULL OR n.id IS NOT NULL
            RETURN COALESCE(n.node_id, n.id) AS id, labels(n) AS labels, properties(n) AS props
            """
            node_count = 0
            for rec in session.run(node_query):
                nid = rec["id"]
                props = dict(rec["props"] or {})
                props["labels"] = list(rec["labels"] or [])
                G.add_node(nid, **props)
                node_count += 1

            print(f"      -> Đã tải {node_count:,} nodes.")

            # 3. Tải toàn bộ Relationships + properties
            print("[2/3] Đang tải toàn bộ Relationships...")
            rel_query = """
            MATCH (a)-[r]->(b)
            WHERE (a.node_id IS NOT NULL OR a.id IS NOT NULL)
              AND (b.node_id IS NOT NULL OR b.id IS NOT NULL)
            RETURN COALESCE(a.node_id, a.id) AS start_id,
                   COALESCE(b.node_id, b.id) AS end_id,
                   type(r) AS rel_type,
                   properties(r) AS props
            """
            edge_count = 0
            for rec in session.run(rel_query):
                u = rec["start_id"]
                v = rec["end_id"]
                rtype = rec["rel_type"]
                rprops = dict(rec["props"] or {})
                rprops["type"] = rtype
                G.add_edge(u, v, **rprops)
                edge_type_counts[rtype] += 1
                edge_count += 1

            print(f"      -> Đã tải {edge_count:,} relationships.")

    finally:
        driver.close()

    # 4. Lưu snapshot ra file
    print(f"[3/3] Đang lưu snapshot NetworkX ra: {SNAPSHOT_PKL} ...")
    os.makedirs(config.DATASET_DIR, exist_ok=True)
    with open(SNAPSHOT_PKL, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(SNAPSHOT_PKL) / (1024 * 1024)
    elapsed = time.time() - t0

    stats = {
        "synced_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "neo4j_uri": config.NEO4J_URI,
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "snapshot_file": SNAPSHOT_PKL,
        "snapshot_size_mb": round(size_mb, 2),
        "elapsed_seconds": round(elapsed, 2),
        "edge_types": dict(edge_type_counts.most_common()),
    }
    with open(SNAPSHOT_META_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("  ĐỒNG BỘ HOÀN TẤT!")
    print(f"  - Tổng Nodes:  {G.number_of_nodes():,}")
    print(f"  - Tổng Edges:  {G.number_of_edges():,}")
    print(f"  - Dung lượng:  {size_mb:.2f} MB")
    print(f"  - Thời gian:   {elapsed:.2f}s")
    print("  - Top loại cạnh:")
    for k, v in edge_type_counts.most_common(10):
        print(f"      + {k:22s}: {v:,}")
    print("=" * 75)
    return stats


if __name__ == "__main__":
    export_neo4j_to_networkx()
