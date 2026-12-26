"""
test_subtree_v2.py — Kiểm tra subtree với node có con thực sự
"""
import sys, json
sys.stdout.reconfigure(encoding="utf-8")

with open('dataset/relationships_full.json', 'r', encoding='utf-8') as f:
    data = json.load(f)['relations']

HIERARCHY_TYPES = {
    "THUOC_KHOAN", "THUOC_MUC", "THUOC_DIEU", "THUOC_SECTION",
    "THUOC_PHU_LUC", "THUOC_MUC_PHU_LUC", "THUOC_KHOAN_PHU_LUC",
    "THUOC_DIEU_NHO", "THUOC_DIEU_NHO_PHU_LUC",
    "THUOC_MUC_NHO", "THUOC_MUC_NHO_PHU_LUC", "THUOC_KHOAN_NHO_PHU_LUC",
}

# Build parent->children: child --THUOC_*--> parent
parent_to_children = {}
for r in data:
    if r['type'] in HIERARCHY_TYPES:
        child = r['start']
        parent = r['end']
        if parent not in parent_to_children:
            parent_to_children[parent] = []
        parent_to_children[parent].append((child, r['type']))

# Tìm các node có nhiều con nhất
top_parents = sorted(parent_to_children.items(), key=lambda x: len(x[1]), reverse=True)[:10]
print("=== Top 10 nodes có nhiều con nhất ===")
for pid, children in top_parents:
    print(f"  {pid}: {len(children)} con")
    for cid, ctype in children[:3]:
        print(f"    └── {cid} ({ctype})")

# Check D12.5.3 specifically  
print()
print("=== D12.5.3 children ===")
children_D12_5_3 = parent_to_children.get('khoan_D12_5_3', [])
print(f"  Total children: {len(children_D12_5_3)}")
for cid, ctype in children_D12_5_3:
    print(f"  └── {cid} ({ctype})")

# Check D10.3.2 specifically  
print()
print("=== D10.3.2 children ===")
children_D10_3_2 = parent_to_children.get('khoan_D10_3_2', [])
print(f"  Total children: {len(children_D10_3_2)}")

# Thử với muc_D10_3 (mức cao hơn)
print()
print("=== muc_D10_3 children ===")
children_muc = parent_to_children.get('muc_D10_3', [])
print(f"  Total children: {len(children_muc)}")
for cid, ctype in children_muc:
    print(f"  └── {cid} ({ctype})")

# Node nào có con cũng có cạnh NGOAI_LE/BAT_CHAP
print()
print("=== Nodes vừa có con VỪA là exception target ===")
exception_targets = set()
for r in data:
    if r['type'] in ('NGOAI_LE', 'BAT_CHAP'):
        exception_targets.add(r['start'])
        exception_targets.add(r['end'])

overlap = exception_targets & set(parent_to_children.keys())
print(f"  Overlap: {len(overlap)} nodes")
for nid in list(overlap)[:10]:
    kids = parent_to_children[nid]
    print(f"  {nid}: {len(kids)} con")
    for cid, ctype in kids[:3]:
        print(f"    └── {cid} ({ctype})")
