"""
test_subtree.py — Kiểm tra Exception Subtree Expansion
Chạy: python test_subtree.py
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")

from graph_retriever_v2 import GraphRetrieverV2

query = (
    "When an F1 team commits a Minor Overspend Breach under the Financial Regulations, "
    "what mitigating factors defined in the General Regulatory Provisions can the Cost Cap "
    "Adjudication Panel take into account, and can late-payment interest be imposed "
    "notwithstanding standard settlement terms?"
)

print("=== Khởi tạo GraphRetrieverV2 ===")
retriever = GraphRetrieverV2()
print(f"Engine: {'NetworkX (fallback)' if retriever._use_local_graph else 'Neo4j'}")

print("\n=== Chạy retrieve() ===")
result = retriever.retrieve(query, top_m=25, max_hops=4, context_budget=12)

stats = result["stats"]
print("\n--- STATS ---")
for k, v in stats.items():
    print(f"  {k}: {v}")

print("\n--- EXCEPTIONS ---")
for exc in result["exceptions"]:
    print(f"  [{exc['edge_type']}] {exc['source_id']} → {exc['target_id']}")
    if exc.get("trich"):
        print(f"    trich: {exc['trich'][:80]}...")

print("\n--- SELECTED NODES (Top-12) ---")
for i, node in enumerate(result["selected_nodes"], 1):
    flags = []
    if node.get("is_exception"):         flags.append("EXCEPTION")
    if node.get("is_exception_subtree"): flags.append("SUBTREE")
    if node.get("is_bridge"):            flags.append("BRIDGE")
    if node.get("is_seed"):             flags.append("SEED")
    tag = f"[{', '.join(flags)}]" if flags else "[EXPANDED]"
    nd = node.get("node_data", {})
    print(f"  {i:2}. {node['node_id']:<35} score={node['score']:.4f}  {tag}")
    if nd.get("tieu_de"):
        print(f"      → {nd['tieu_de'][:70]}")
