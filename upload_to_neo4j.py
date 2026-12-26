"""
upload_to_neo4j.py
==================
Nạp toàn bộ 11.054 nodes và 27.838 relationships từ folder dataset/ vào Neo4j.

Khắc phục lỗi script cũ (ghi chú #11 ngày 14/10):
  - Lưu ĐẦY ĐỦ thuộc tính quan hệ: mo_ta, nhom, trich, nhac, cum_phap_ly,
    hieu_luc_tu, ghi_chu_sua, so_lan
  - Gán đúng Label Neo4j theo trường 'loai' của từng node
  - Tạo indexes cho tìm kiếm nhanh

Cách chạy:
    python upload_to_neo4j.py

Yêu cầu:
    pip install neo4j
    Neo4j database đang chạy (Desktop hoặc Aura)
"""

import os
import json
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

try:
    from config import (
        DATASET_DIR, RELATIONSHIPS_FILE, HIERARCHY_TYPES,
        NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    )
except ImportError:
    print("Lỗi: Không tìm thấy config.py. Hãy tạo file config.py trước.")
    sys.exit(1)

from neo4j import GraphDatabase

# ─────────────────────────────────────────────────────────────────────────────
# Ánh xạ trường 'loai' trong JSON → Neo4j Label
# ─────────────────────────────────────────────────────────────────────────────
LOAI_TO_LABEL = {
    "Section":          "Section",
    "Dieu":             "Dieu",
    "Muc":              "Muc",
    "Khoan":            "Khoan",
    "DieuNho":          "DieuNho",
    "MucNho":           "MucNho",
    "KhoanNho":         "KhoanNho",
    "PhuLuc":           "PhuLuc",
    "MucPhuLuc":        "MucPhuLuc",
    "KhoanPhuLuc":      "KhoanPhuLuc",
    "DieuNhoPhuLuc":    "DieuNhoPhuLuc",
    "MucNhoPhuLuc":     "MucNhoPhuLuc",
    "KhoanNhoPhuLuc":   "KhoanNhoPhuLuc",
    "DinhNghia":        "DinhNghia",
}

# Tất cả các label có thể
ALL_LABELS = set(LOAI_TO_LABEL.values()) | {"Regulation"}


def load_all_nodes():
    """Đọc tất cả nodes từ 23 file JSON trong folder dataset/."""
    json_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if f.endswith(".json") and f != "relationships_full.json"
    ])

    all_nodes = {}
    for fn in json_files:
        file_path = os.path.join(DATASET_DIR, fn)
        # Xác định section code
        if "Regulations A" in fn:
            sec_code = "A"
        elif "Regulations B" in fn:
            sec_code = "B"
        elif "Regulations C" in fn:
            sec_code = "C"
        elif "Regulations D" in fn:
            sec_code = "D"
        elif "Regulations E" in fn:
            sec_code = "E"
        elif "Regulations F" in fn:
            sec_code = "F"
        elif "ISC Appendix" in fn:
            app_part = fn.split("(")[0].replace("FIA ISC Appendix", "").strip()
            sec_code = f"ISC_App_{app_part.replace(' ', '_')}"
        elif "ISC (" in fn:
            sec_code = "ISC"
        else:
            sec_code = fn.split(".")[0].strip().replace(" ", "_")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for node in data.get("nodes", []):
            nid = node["id"]
            node["section"] = sec_code
            all_nodes[nid] = node

    return all_nodes


def load_all_relations():
    """Đọc tất cả relationships từ relationships_full.json."""
    with open(RELATIONSHIPS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("relations", [])


def get_neo4j_label(loai):
    """Chuyển đổi 'loai' field sang Neo4j Label. Fallback = Regulation."""
    return LOAI_TO_LABEL.get(loai, "Regulation")


# ─────────────────────────────────────────────────────────────────────────────
# Neo4j Upload Functions
# ─────────────────────────────────────────────────────────────────────────────

def clear_database(driver):
    """Xóa sạch database trước khi nạp (tùy chọn)."""
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("   → Đã xóa sạch database.")


def create_constraints_and_indexes(driver):
    """Tạo constraints và indexes trên Neo4j."""
    with driver.session() as session:
        # Uniqueness constraint cho node_id trên label Regulation (label chung)
        try:
            session.run(
                "CREATE CONSTRAINT unique_node_id IF NOT EXISTS "
                "FOR (n:Regulation) REQUIRE n.node_id IS UNIQUE"
            )
            print("   → Tạo constraint unique_node_id trên :Regulation")
        except Exception as e:
            print(f"   ⚠ Constraint có thể đã tồn tại: {e}")

        # Index trên section để lọc nhanh
        try:
            session.run(
                "CREATE INDEX idx_section IF NOT EXISTS "
                "FOR (n:Regulation) ON (n.section)"
            )
            print("   → Tạo index idx_section")
        except Exception as e:
            print(f"   ⚠ Index section có thể đã tồn tại: {e}")

        # Index trên ma (mã điều luật)
        try:
            session.run(
                "CREATE INDEX idx_ma IF NOT EXISTS "
                "FOR (n:Regulation) ON (n.ma)"
            )
            print("   → Tạo index idx_ma")
        except Exception as e:
            print(f"   ⚠ Index ma có thể đã tồn tại: {e}")


def upload_nodes_batch(driver, all_nodes, batch_size=500):
    """
    Nạp nodes vào Neo4j theo batch.
    Mỗi node được gán 2 labels:
      - :Regulation (label chung cho tất cả)
      - :<Loai> (label cụ thể theo phân cấp: Section, Dieu, Muc, Khoan, ...)
    """
    node_list = list(all_nodes.values())
    total = len(node_list)
    uploaded = 0

    for i in range(0, total, batch_size):
        batch = node_list[i:i + batch_size]
        records = []
        for node in batch:
            records.append({
                "node_id":          node["id"],
                "section":          node.get("section", ""),
                "loai":             node.get("loai", ""),
                "ma":               node.get("ma", ""),
                "cap":              node.get("cap"),
                "tieu_de":          node.get("tieu_de", ""),
                "text":             node.get("text", ""),
                "cau_dan":          node.get("cau_dan", ""),
                # Technical fields (Section C)
                "thanh_phan":       node.get("thanh_phan"),
                "rv_kich_thuoc":    node.get("rv_kich_thuoc"),
                "huong_nhin":       node.get("huong_nhin"),
                "huong_dong_chay":  node.get("huong_dong_chay"),
                "dien_tich_toi_da": node.get("dien_tich_toi_da"),
                "gioi_han_xoay":    node.get("gioi_han_xoay"),
            })

        # Sử dụng UNWIND + MERGE để nạp batch
        # Gán label :Regulation cho tất cả, sau đó gán thêm label cụ thể
        with driver.session() as session:
            session.run("""
                UNWIND $records AS rec
                MERGE (n:Regulation {node_id: rec.node_id})
                SET n.section          = rec.section,
                    n.loai             = rec.loai,
                    n.ma               = rec.ma,
                    n.cap              = rec.cap,
                    n.tieu_de          = rec.tieu_de,
                    n.text             = rec.text,
                    n.cau_dan          = rec.cau_dan,
                    n.thanh_phan       = rec.thanh_phan,
                    n.rv_kich_thuoc    = rec.rv_kich_thuoc,
                    n.huong_nhin       = rec.huong_nhin,
                    n.huong_dong_chay  = rec.huong_dong_chay,
                    n.dien_tich_toi_da = rec.dien_tich_toi_da,
                    n.gioi_han_xoay    = rec.gioi_han_xoay
            """, records=records)

        uploaded += len(batch)
        print(f"   → Nodes: {uploaded}/{total} ({uploaded/total*100:.1f}%)", end="\r")

    print(f"\n   → Hoàn tất nạp {uploaded} nodes.")

    # Gán thêm label cụ thể cho từng loại node
    print("\n   Đang gán labels cụ thể cho từng loại node...")
    with driver.session() as session:
        for loai, label in LOAI_TO_LABEL.items():
            if label == "Regulation":
                continue
            result = session.run(f"""
                MATCH (n:Regulation {{loai: $loai}})
                SET n:{label}
                RETURN count(n) AS cnt
            """, loai=loai)
            cnt = result.single()["cnt"]
            if cnt > 0:
                print(f"   → Gán label :{label} cho {cnt} nodes")


def upload_relations_batch(driver, relations, batch_size=500):
    """
    Nạp relationships vào Neo4j theo batch.
    LƯU ĐẦY ĐỦ thuộc tính: mo_ta, nhom, trich, nhac, cum_phap_ly,
    hieu_luc_tu, ghi_chu_sua, so_lan
    """
    # Nhóm relations theo type để tạo đúng relationship type trong Neo4j
    relations_by_type = {}
    for r in relations:
        rtype = r.get("type", "UNKNOWN")
        if rtype not in relations_by_type:
            relations_by_type[rtype] = []
        relations_by_type[rtype].append(r)

    total = len(relations)
    uploaded = 0

    for rtype, rels in relations_by_type.items():
        for i in range(0, len(rels), batch_size):
            batch = rels[i:i + batch_size]
            records = []
            for r in batch:
                records.append({
                    "start_id":     r.get("start", ""),
                    "end_id":       r.get("end", ""),
                    "mo_ta":        r.get("mo_ta", ""),
                    "nhom":         r.get("nhom", ""),
                    "trich":        r.get("trich", ""),
                    "nhac":         r.get("nhac", ""),
                    "cum_phap_ly":  r.get("cum_phap_ly", ""),
                    "hieu_luc_tu":  r.get("hieu_luc_tu", ""),
                    "ghi_chu_sua":  r.get("ghi_chu_sua", ""),
                    "so_lan":       r.get("so_lan"),
                })

            # Dùng APOC hoặc dynamic relationship type
            # Vì Cypher không hỗ trợ dynamic rel type trực tiếp,
            # ta dùng APOC hoặc tạo query riêng cho từng type
            cypher = f"""
                UNWIND $records AS rec
                MATCH (a:Regulation {{node_id: rec.start_id}})
                MATCH (b:Regulation {{node_id: rec.end_id}})
                CREATE (a)-[r:`{rtype}` {{
                    mo_ta:       rec.mo_ta,
                    nhom:        rec.nhom,
                    trich:       rec.trich,
                    nhac:        rec.nhac,
                    cum_phap_ly: rec.cum_phap_ly,
                    hieu_luc_tu: rec.hieu_luc_tu,
                    ghi_chu_sua: rec.ghi_chu_sua,
                    so_lan:      rec.so_lan
                }}]->(b)
            """

            with driver.session() as session:
                session.run(cypher, records=records)

            uploaded += len(batch)
            print(f"   → Relations: {uploaded}/{total} ({uploaded/total*100:.1f}%) "
                  f"[{rtype}: {i+len(batch)}/{len(rels)}]", end="\r")

    print(f"\n   → Hoàn tất nạp {uploaded} relationships.")


def verify_upload(driver):
    """Kiểm tra dữ liệu sau khi nạp."""
    with driver.session() as session:
        # Đếm nodes
        result = session.run("MATCH (n:Regulation) RETURN count(n) AS cnt")
        node_count = result.single()["cnt"]

        # Đếm relationships
        result = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt")
        rel_count = result.single()["cnt"]

        # Đếm theo label
        result = session.run("""
            MATCH (n:Regulation)
            RETURN n.loai AS loai, count(n) AS cnt
            ORDER BY cnt DESC
        """)
        label_counts = [(r["loai"], r["cnt"]) for r in result]

        # Đếm theo relationship type
        result = session.run("""
            MATCH ()-[r]->()
            RETURN type(r) AS rel_type, count(r) AS cnt
            ORDER BY cnt DESC
        """)
        rel_type_counts = [(r["rel_type"], r["cnt"]) for r in result]

        # Kiểm tra một node cụ thể
        result = session.run("""
            MATCH (n:Regulation {node_id: 'khoan_B1_1_1'})-[r]-(m:Regulation)
            RETURN n.text AS text, type(r) AS rel, m.node_id AS neighbor
            LIMIT 5
        """)
        sample_neighbors = [(r["rel"], r["neighbor"]) for r in result]

    return {
        "node_count": node_count,
        "rel_count": rel_count,
        "label_counts": label_counts,
        "rel_type_counts": rel_type_counts,
        "sample_neighbors": sample_neighbors,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  UPLOAD FIA F1 REGULATIONS TO NEO4J")
    print("  Dataset: 23 JSON files + relationships_full.json")
    print("=" * 70)

    # 1. Đọc dữ liệu
    print("\n[1/5] Đang đọc nodes từ 23 file JSON...")
    all_nodes = load_all_nodes()
    print(f"   → Tổng cộng: {len(all_nodes)} nodes")

    print("\n[2/5] Đang đọc relationships...")
    relations = load_all_relations()
    print(f"   → Tổng cộng: {len(relations)} relationships")

    # 2. Kết nối Neo4j
    print(f"\n[3/5] Đang kết nối Neo4j tại {NEO4J_URI}...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print("   → Kết nối thành công!")
    except Exception as e:
        print(f"\n   ❌ Lỗi kết nối Neo4j: {e}")
        print("\n   Hướng dẫn sửa lỗi:")
        print("   1. Đảm bảo Neo4j đang chạy (Neo4j Desktop hoặc Aura)")
        print("   2. Kiểm tra config.py: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD")
        print("   3. Hoặc set biến môi trường: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD")
        return

    try:
        # 3. Xóa dữ liệu cũ (nếu có)
        print("\n   Đang xóa dữ liệu cũ trong database...")
        clear_database(driver)

        # 4. Tạo constraints và indexes
        print("\n   Đang tạo constraints và indexes...")
        create_constraints_and_indexes(driver)

        # 5. Nạp nodes
        print(f"\n[4/5] Đang nạp {len(all_nodes)} nodes vào Neo4j...")
        t0 = time.time()
        upload_nodes_batch(driver, all_nodes)
        t_nodes = time.time() - t0
        print(f"   → Thời gian: {t_nodes:.1f}s")

        # 6. Nạp relationships
        print(f"\n[5/5] Đang nạp {len(relations)} relationships vào Neo4j...")
        t0 = time.time()
        upload_relations_batch(driver, relations)
        t_rels = time.time() - t0
        print(f"   → Thời gian: {t_rels:.1f}s")

        # 7. Xác minh
        print("\n" + "=" * 70)
        print("  KIỂM TRA KẾT QUẢ UPLOAD")
        print("=" * 70)
        stats = verify_upload(driver)

        print(f"\n   📊 Tổng nodes trong Neo4j:         {stats['node_count']}")
        print(f"   📊 Tổng relationships trong Neo4j:  {stats['rel_count']}")

        expected_nodes = len(all_nodes)
        expected_rels  = len(relations)
        node_ok = stats["node_count"] == expected_nodes
        rel_ok  = stats["rel_count"]  == expected_rels

        print(f"\n   {'✅' if node_ok else '❌'} Nodes:         "
              f"{stats['node_count']}/{expected_nodes} "
              f"({'KHỚP' if node_ok else 'KHÔNG KHỚP'})")
        print(f"   {'✅' if rel_ok else '❌'} Relationships:  "
              f"{stats['rel_count']}/{expected_rels} "
              f"({'KHỚP' if rel_ok else 'KHÔNG KHỚP'})")

        print("\n   📋 Phân bổ nodes theo loại:")
        for loai, cnt in stats["label_counts"][:10]:
            print(f"      {loai:25s} {cnt:>6}")

        print("\n   📋 Phân bổ relationships theo type:")
        for rtype, cnt in stats["rel_type_counts"][:10]:
            print(f"      {rtype:25s} {cnt:>6}")

        if stats["sample_neighbors"]:
            print("\n   🔍 Mẫu: Hàng xóm của node 'khoan_B1_1_1':")
            for rel, neighbor in stats["sample_neighbors"]:
                print(f"      --[{rel}]--> {neighbor}")

        print("\n" + "=" * 70)
        print("  ✅ UPLOAD HOÀN TẤT!")
        print(f"  Tổng thời gian: {t_nodes + t_rels:.1f}s")
        print("=" * 70)

    finally:
        driver.close()


if __name__ == "__main__":
    main()
