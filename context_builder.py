"""
context_builder.py
==================
Đóng gói Subgraph từ graph_retriever.py thành:
1. Hồ sơ pháp lý có cấu trúc (Structured Legal Context) hiển thị trực quan
2. Prompt chuẩn hóa kèm chuỗi suy luận (Chain-of-Thought) để gửi cho LLM
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


class GraphContextBuilder:
    """
    Chuyển đổi kết quả truy xuất đồ thị thành văn bản có cấu trúc.
    """

    @staticmethod
    def build_structured_context(retrieval_result: dict, max_nodes: int = 10) -> str:
        """
        Tạo văn bản tóm lược toàn diện phục vụ người dùng và LLM.
        """
        query = retrieval_result.get("query", "")
        seeds = retrieval_result.get("seed_nodes", [])
        selected = retrieval_result.get("selected_nodes", [])[:max_nodes]
        exceptions = retrieval_result.get("exceptions", [])
        edges = retrieval_result.get("edges", [])

        lines = []
        lines.append("=" * 75)
        lines.append("  HO SO PHAP LY SUY LUAN TU DO THI FIA F1 (GRAPH REASONING CONTEXT)")
        lines.append(f"  Cau hoi: \"{query}\"")
        lines.append("=" * 75)

        # PHẦN 1: ĐIỀU KHOẢN GỐC TỪ VECTOR SEARCH
        lines.append("\n[1] CAC DIEU KHOAN TRONG TAM (SEMANTIC SEEDS):")
        if seeds:
            for s in seeds:
                bcrumb = s.get("hierarchy_breadcrumb") or s.get("breadcrumb") or s["node_id"]
                bcrumb = " ".join(bcrumb.replace("\r", " ").replace("\n", " ").split())
                tieu_de = f" - {s['tieu_de']}" if s.get("tieu_de") else ""
                lines.append(f"  - [{s['node_id']}] (Do tuong dong: {s['similarity']:.4f})")
                lines.append(f"    Vi tri: {bcrumb}{tieu_de}")
        else:
            lines.append("  (Khong co seed nodes)")

        # PHẦN 2: NGOẠI LỆ & ĐIỀU KHOẢN LOẠI TRỪ
        lines.append("\n[2] CAC TRUONG HOP NGOAI LE / DIEU KHOAN CHI PHOI (EXCEPTIONS VIA GRAPH):")
        if exceptions:
            for idx, ex in enumerate(exceptions, 1):
                etype = ex.get("edge_type", "NGOAI_LE")
                src = ex.get("source_id", "")
                tgt = ex.get("target_id", "")
                cum = ex.get("cum_phap_ly", "")
                trich = " ".join((ex.get("trich") or "").replace("\r", " ").replace("\n", " ").split())
                mo_ta = " ".join((ex.get("mo_ta") or "").replace("\r", " ").replace("\n", " ").split())

                lines.append(f"  {idx}. [{etype}] {src} -> {tgt}")
                if cum:
                    lines.append(f"     Cum tu phap ly: \"{cum}\"")
                if trich:
                    lines.append(f"     Trich dan: \"{trich}\"")
                elif mo_ta:
                    lines.append(f"     Mo ta: \"{mo_ta}\"")
        else:
            lines.append("  - Khong ghi nhan dieu khoan ngoai le loai tru truc tiep trong pham vi truy cuu.")

        # PHẦN 3: ĐƯỜNG DẪN SUY LUẬN LOGIC
        lines.append("\n[3] CHUOI LIEN KET SUY LUAN TREN DO THI (REASONING PATHS):")
        selected_ids = {n["node_id"] for n in selected}
        meaningful_edges = [
            e for e in edges
            if e["type"] in ("NGOAI_LE", "BAT_CHAP", "PHU_THUOC", "TUAN_THU",
                             "CHO_PHEP_BOI", "YEU_CAU_BOI", "VI_PHAM", "THAM_CHIEU", "THEO_QUY_DINH")
            and (e["start"] in selected_ids or e["end"] in selected_ids)
        ]

        if meaningful_edges:
            for e in meaningful_edges[:10]:
                props = e.get("props") or {}
                cum = props.get("cum_phap_ly")
                cum_str = f" ('{cum}')" if cum else ""
                lines.append(f"  - {e['start']} --[{e['type']}{cum_str}]--> {e['end']}")
        else:
            lines.append("  (Cac lien ket phan cap co ban)")

        # PHẦN 4: NỘI DUNG CHI TIẾT CÁC ĐIỀU LUẬT
        lines.append("\n[4] VAN BAN QUY PHAM DUOC CHON VA XEP HANG (PROVISIONS IN CONTEXT):")
        for rank, item in enumerate(selected, 1):
            nd = item.get("node_data") or {}
            nid = item.get("node_id", "")
            ma = nd.get("ma") or nid
            loai = nd.get("loai") or ""
            tieu_de = nd.get("tieu_de") or ""
            bcrumb = item.get("breadcrumb") or ""
            bcrumb = " ".join(bcrumb.replace("\r", " ").replace("\n", " ").split())
            
            # Clean text completely to prevent terminal carriage return bugs
            raw_text = nd.get("text") or ""
            text = " ".join(raw_text.replace("\r", " ").replace("\n", " ").split())

            tags = []
            if item.get("is_exception"):
                tags.append("NGOAI LE")
            if item.get("is_seed"):
                tags.append("SEED")

            tag_str = f" [{', '.join(tags)}]" if tags else ""

            lines.append(f"\n  ({rank}) [{ma}]{tag_str} - Loai: {loai} (Diem: {item['score']:.4f})")
            if bcrumb:
                lines.append(f"      Vi tri: {bcrumb}")
            if tieu_de:
                lines.append(f"      Tieu de: {tieu_de}")
            if text:
                text_display = text if len(text) < 350 else text[:340] + "..."
                lines.append(f"      Noi dung: {text_display}")

        lines.append("\n" + "=" * 75)
        return "\n".join(lines)

    @staticmethod
    def build_llm_prompt(query: str, retrieval_result: dict) -> str:
        """
        Tạo prompt hoàn chỉnh sẵn sàng gửi cho LLM.
        """
        structured_context = GraphContextBuilder.build_structured_context(retrieval_result)

        prompt = f"""Ban la Chuyen gia Co van Phap ly & Ky thuat giai dua Cong thuc 1 (FIA Formula One Regulations Expert).
Nhiem vu cua ban la tra loi cau hoi duoi day DUA HOAN TOAN TREN HO SO PHAP LY DO THI TRI THUC duoc cung cap.

YEU CAU QUAN TRONG:
1. TRA LOI CHINH XAC: Neu ro quy tac chung theo dieu luat nao.
2. CHI RO NGOAI LE: Neu co bat ky dieu khoan ngoai le (NGOAI_LE / BAT_CHAP) nao duoc phat hien trong Muc [2] hoac [4], ban BAT BUOC phai phan tich ro truong hop ngoai le do ap dung khi nao, cho ai va theo dieu luat cu the nao.
3. TRICH DAN DIEU LUAT CU THE: Trich dan ro ma dieu (vi du: Dieu B1.1.1, Khoan B3.4.1.a,...).
4. CHUOI SUY LUAN: Giai thich ngan gon logic lien ket giua quy dinh chung va ngoai le (su dung thong tin tu Muc [3]).

---
{structured_context}
---

CAU HOI CUA NGUOI DUNG:
"{query}"

CAU TRA LOI CUA BAN (Tieng Viet, ro rang, chat che, co trich dan dieu luat):
"""
        return prompt
