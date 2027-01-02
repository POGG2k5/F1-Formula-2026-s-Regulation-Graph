import os
import json
import sys

# Configure UTF-8 for console output
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

def process_dataset(folder_path):
    print("=" * 60)
    dataset_dir = os.path.join(folder_path, "dataset")
    if not os.path.exists(dataset_dir):
        print(f"Lỗi: Không tìm thấy thư mục {dataset_dir}")
        return

    print("1. Đang tải danh sách các Nodes từ toàn bộ 23 file trong folder dataset/...")
    all_json_files = sorted([
        f for f in os.listdir(dataset_dir) 
        if f.endswith(".json") and f != "relationships_full.json"
    ])
    
    all_nodes = {}
    for fn in all_json_files:
        file_path = os.path.join(dataset_dir, fn)
        # Tự động gán mã phân loại Section / Tài liệu từ tên file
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
            # Lấy tên phụ lục ngắn gọn, ví dụ: Appendix A -> ISC_App_A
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

    print(f"-> Tổng số Nodes hợp nhất từ 23 files: {len(all_nodes)}")

    print("\n2. Đang phân tích đồ thị quan hệ từ dataset/relationships_full.json...")
    rel_path = os.path.join(dataset_dir, "relationships_full.json")
    with open(rel_path, "r", encoding="utf-8") as f:
        rel_data = json.load(f)
    relations = rel_data.get("relations", [])
    print(f"-> Tổng số Relationships: {len(relations)}")

    # Quan hệ phân cấp cây (Child -> Parent) - đầy đủ tất cả các cấp trong F1 regulations
    hierarchy_types = {
        "THUOC_SECTION", "THUOC_DIEU", "THUOC_MUC", "THUOC_KHOAN",
        "THUOC_DIEU_NHO", "THUOC_PHU_LUC", "THUOC_MUC_PHU_LUC",
        "THUOC_KHOAN_PHU_LUC", "THUOC_DIEU_NHO_PHU_LUC", "THUOC_MUC_NHO",
        "THUOC_MUC_NHO_PHU_LUC", "THUOC_KHOAN_NHO_PHU_LUC"
    }

    child_to_parent = {}
    parent_to_children = {}
    cross_references = {}
    node_exceptions = {}      # Lưu thông tin ngoại lệ theo từng node
    node_cross_refs = {}      # Lưu thông tin tham chiếu chéo theo từng node

    for r in relations:
        rtype = r.get("type")
        start = r.get("start")
        end = r.get("end")
        mo_ta = r.get("mo_ta", "")
        cum_phap_ly = r.get("cum_phap_ly", "")
        nhac = r.get("nhac", "")
        
        if rtype in hierarchy_types:
            child_to_parent[start] = end
            if end not in parent_to_children:
                parent_to_children[end] = []
            parent_to_children[end].append(start)
        else:
            if start not in cross_references:
                cross_references[start] = []
            cross_references[start].append({
                "type": rtype,
                "target_id": end,
                "description": mo_ta
            })

            # Bổ sung thông tin cho nhóm Exception (NGOAI_LE, BAT_CHAP)
            if rtype in ("NGOAI_LE", "BAT_CHAP"):
                phrase_tag = f" ({cum_phap_ly})" if cum_phap_ly else ""
                if start not in node_exceptions:
                    node_exceptions[start] = []
                node_exceptions[start].append(f"Exception/Exemption{phrase_tag}: {mo_ta}")

                # Node đích (end) cũng được ghi nhận là đối tượng của ngoại lệ
                if end not in node_exceptions:
                    node_exceptions[end] = []
                node_exceptions[end].append(f"Subject to exception/exemption under node {start}: {mo_ta}")

            # Bổ sung thông tin cho nhóm Cross-Regulation
            elif rtype in ("THAM_CHIEU", "QUY_DINH_TAI", "THEO_QUY_DINH", "NHAC_TOI"):
                tgt_label = nhac if nhac else end
                if start not in node_cross_refs:
                    node_cross_refs[start] = []
                node_cross_refs[start].append(f"Cross-reference to {tgt_label}: {mo_ta}")

                if end not in node_cross_refs:
                    node_cross_refs[end] = []
                node_cross_refs[end].append(f"Cross-referenced by node {start}: {mo_ta}")

    def build_breadcrumb(nid):
        crumbs = []
        curr = nid
        visited = set()
        while curr and curr in all_nodes and curr not in visited:
            visited.add(curr)
            n = all_nodes[curr]
            ma = n.get("ma") or n.get("id")
            title = n.get("tieu_de")
            loai = n.get("loai", "")
            if title:
                crumbs.append(f"{loai} {ma} ({title})".strip())
            else:
                crumbs.append(f"{loai} {ma}".strip())
            curr = child_to_parent.get(curr)
        crumbs.reverse()
        return crumbs

    # Thứ tự ban đầu của nodes để sắp xếp bullet points
    node_order = {nid: idx for idx, nid in enumerate(all_nodes.keys())}
    # Ancestor_lead
    def get_ancestor_lead_ins(nid):
        """Lấy câu dẫn mở đầu từ các node cha/ông nếu kết thúc bằng dấu hai chấm ':'"""
        lead_ins = []
        curr = child_to_parent.get(nid)
        visited = set()
        while curr and curr in all_nodes and curr not in visited:
            visited.add(curr)
            pnode = all_nodes[curr]
            p_text = pnode.get("text", "").strip()
            if p_text.endswith(":") or p_text.endswith(":-"):
                lead_ins.append(p_text)
            curr = child_to_parent.get(curr)
        lead_ins.reverse()
        return " > ".join(lead_ins) if lead_ins else ""
    # Childten Summary
    def get_children_summary(nid):
        """Lấy danh sách các điều/mục con trực tiếp cho node cha mang tính câu dẫn mở đầu"""
        children_ids = parent_to_children.get(nid, [])
        children_ids.sort(key=lambda x: node_order.get(x, 0))
        items = []
        for cid in children_ids:
            cnode = all_nodes.get(cid, {})
            c_text = cnode.get("text", "").strip()
            c_title = cnode.get("tieu_de", "").strip()
            c_ma = cnode.get("ma", "") or cid
            if c_text:
                items.append(f"[{c_ma}] {c_text}")
            elif c_title:
                items.append(f"[{c_ma}] {c_title}")
        return items

    print("\n3. Đang thực hiện Semantic Context Enrichment cho từng Node...")
    enriched_items = []
    
    # Metadata fields chuyên sâu trong technical regulations
    tech_fields = [
        ("thanh_phan", "Thành phần"),
        ("rv_kich_thuoc", "Kích thước RV"),
        ("huong_nhin", "Hướng nhìn"),
        ("huong_dong_chay", "Hướng dòng chảy"),
        ("dien_tich_toi_da", "Diện tích tối đa"),
        ("gioi_han_xoay", "Giới hạn xoay")
    ]

    for nid, node in all_nodes.items():
        crumbs = build_breadcrumb(nid)
        breadcrumb_str = " > ".join(crumbs)
        
        title = node.get("tieu_de", "").strip()
        body_text = node.get("text", "").strip()
        
        # 1. Kế thừa câu dẫn: Ưu tiên node có trường 'cau_dan', nếu không có thì lấy từ cha/ông (Ancestor Lead-in)
        node_cau_dan = node.get("cau_dan", "").strip()
        ancestor_lead_in = get_ancestor_lead_ins(nid)
        
        lead_in_to_add = ""
        if node_cau_dan and not body_text.startswith(node_cau_dan):
            lead_in_to_add = node_cau_dan
        elif ancestor_lead_in and not body_text.startswith(ancestor_lead_in):
            lead_in_to_add = ancestor_lead_in

        # 2. Nếu chính node này là câu dẫn kết thúc bằng ':' -> gộp các mục con vào
        body_text_enriched = body_text
        is_lead_in_parent = body_text.endswith(":") or body_text.endswith(":-")
        if is_lead_in_parent:
            child_items = get_children_summary(nid)
            if child_items:
                body_text_enriched = body_text + "\n" + "\n".join([f"- {it}" for it in child_items])

        # Build the full text string for embedding
        text_parts = []
        ma = node.get("ma") or nid
        sec = node.get("section", "")

        # 1. Định danh rõ ràng mã điều khoản bằng tiếng Anh ở ngay đầu chunk
        article_header = f"Article: {ma}"
        if sec:
            article_header += f" | Section: {sec}"
        text_parts.append(article_header)

        text_parts.append(f"Location: {breadcrumb_str}")
        if title:
            text_parts.append(f"Title: {title}")

        # 2. Bổ sung các mệnh đề ngoại lệ liên quan (tối đa 4 quan hệ nổi bật nhất)
        ex_list = node_exceptions.get(nid, [])
        if ex_list:
            text_parts.append("Exceptions: " + " | ".join(ex_list[:4]))

        # 3. Bổ sung các liên kết tham chiếu chéo (tối đa 4 tham chiếu)
        cr_list = node_cross_refs.get(nid, [])
        if cr_list:
            text_parts.append("Cross-references: " + " | ".join(cr_list[:4]))
        if lead_in_to_add:
            text_parts.append(f"Context: {lead_in_to_add}")
        if body_text_enriched:
            text_parts.append(f"Content: {body_text_enriched}")

        # Technical specs (Section C only) – label in English for better tokenization
        tech_field_labels_en = {
            "thanh_phan":    "Component",
            "rv_kich_thuoc": "RV Dimensions",
            "huong_nhin":    "View Direction",
            "huong_dong_chay": "Flow Direction",
            "dien_tich_toi_da": "Max Area (cm2)",
            "gioi_han_xoay": "Rotation Limit",
        }
        tech_specs = []
        for field_key, field_label in tech_fields:
            val = node.get(field_key)
            if val is not None and str(val).strip():
                label_en = tech_field_labels_en.get(field_key, field_key)
                tech_specs.append(f"{label_en}: {val}")
        if tech_specs:
            text_parts.append("Technical specs: " + "; ".join(tech_specs))

        refs = cross_references.get(nid, [])

        full_content_to_embed = "\n".join(text_parts)

        enriched_items.append({
            "id": nid,
            "section": node.get("section"),
            "loai": node.get("loai"),
            "ma": node.get("ma"),
            "cap": node.get("cap"),
            "tieu_de": title,
            "text_goc": body_text,
            "context_lead_in": ancestor_lead_in,
            "breadcrumb": crumbs,
            "breadcrumb_str": breadcrumb_str,
            "full_content_to_embed": full_content_to_embed,
            "char_count": len(full_content_to_embed),
            "cross_references": refs
        })

    # 4. Xuất file JSON và JSONL
    out_json = os.path.join(folder_path, "enriched_chunks_for_embedding.json")
    out_jsonl = os.path.join(folder_path, "enriched_chunks_for_embedding.jsonl")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(enriched_items, f, ensure_ascii=False, indent=2)

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for item in enriched_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n4. Hoàn tất chuẩn bị dữ liệu!")
    print(f"-> Đã ghi {len(enriched_items)} chunks vào:")
    print(f"   + {out_json}")
    print(f"   + {out_jsonl}")

    # In mẫu một chunk
    print("\n--- MẪU CHUNK SAU KHI LÀM GIÀU NGỮ CẢNH (ENRICHED) ---")
    sample = enriched_items[15]
    print(f"ID: {sample['id']}")
    print(sample['full_content_to_embed'])
    print("=" * 60)

if __name__ == "__main__":
    folder = r"c:\Users\Admin\Downloads\ML_Nhom 10"
    process_dataset(folder)
