"""
search_regulations_v2.py
========================
Script tra cứu và so sánh đối chứng giữa:
- Phiên bản 1 (V1 Baseline): 2-Hop Vector + Graph Traversal
- Phiên bản 2 (V2 Proposed): DBSCAN Cluster-Guided Adaptive Multi-Hop Retrieval

Các chế độ:
  python search_regulations_v2.py "<query>" --mode v2 --visualize
  python search_regulations_v2.py "<query>" --mode compare
"""

import os
import sys
import json
import argparse
import time

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config
from graph_retriever import GraphRetriever
from graph_retriever_v2 import GraphRetrieverV2
from visualize_reasoning_v2 import generate_reasoning_html_v2


def run_v2(query: str, top_m: int = 25, max_hops: int = 4, context_budget: int = 10):
    retriever = GraphRetrieverV2()
    try:
        print("\n" + "=" * 80)
        print("  [PHIÊN BẢN V2: DBSCAN CLUSTER-GUIDED ADAPTIVE MULTI-HOP]")
        print(f"  Query: \"{query}\"")
        print("=" * 80)

        res = retriever.retrieve(
            query=query,
            top_m=top_m,
            max_hops=max_hops,
            context_budget=context_budget,
        )

        stats = res["stats"]
        print(f"\n[KẾT QUẢ V2]")
        print(f"  - Thời gian thực thi:        {stats['execution_time_seconds']}s")
        print(f"  - Ứng viên ban đầu (M):       {stats['num_candidates']}")
        print(f"  - Số cụm DBSCAN phân tách:   {stats['num_clusters']}")
        print(f"  - Số điểm nhiễu (Noise) lọc: {stats['num_noise']}")
        print(f"  - Cầu nối liên cụm (Bridge): {stats['num_bridge_paths']}")
        print(f"  - Điều khoản ngoại lệ:       {stats['num_exceptions']}")
        print(f"  - Điều khoản vào Context:    {stats['num_selected']}")

        print("\n" + "-" * 75)
        print("CÁC CỤM CHỦ ĐỀ NGỮ NGHĨA PHÁT HIỆN ĐƯỢC (DBSCAN CLUSTERS):")
        for cid, cdata in res["clusters"].items():
            print(f"  [Cụm {cid}] Hạt nhân: {cdata['core_node_id']} (Độ tương đồng: {cdata['top_sim']:.4f}, {cdata['size']} điều khoản)")
            for n in cdata["nodes"][:3]:
                bc = " ".join((n.get("breadcrumb") or "").replace("\r", " ").replace("\n", " ").split())
                print(f"     - {n['node_id']} ({n['similarity']:.4f}) | {bc[:65]}")

        if res["bridge_paths"]:
            print("\n" + "-" * 75)
            print("CHUỖI SUY LUẬN BẮC CẦU LIÊN CỤM (INTER-CLUSTER BRIDGING):")
            for bp in res["bridge_paths"]:
                print(f"  [Cầu nối {bp['length']} Hops]: Cụm {bp['from_cluster']} ({bp['from_node']}) <===> Cụm {bp['to_cluster']} ({bp['to_node']})")

        if res["exceptions"]:
            print("\n" + "-" * 75)
            print("[NGOẠI LỆ] CÁC ĐIỀU KHOẢN NGOẠI LỆ / BẤT CHẤP (EXCEPTION-FIRST):")
            for ex in res["exceptions"]:
                trich = " ".join((ex.get("trich") or "").replace("\r", " ").replace("\n", " ").split())
                print(f"  + [{ex['edge_type']}] {ex['source_id']} -> {ex['target_id']}")
                if trich:
                    print(f"    Trích: \"{trich[:100]}...\"")

        print("\n" + "-" * 75)
        print("TOP ĐIỀU KHOẢN ĐƯỢC CHỌN VÀO CONTEXT (BALANCED RERANKING):")
        for i, item in enumerate(res["selected_nodes"], 1):
            flag = ""
            if item.get("is_exception"):
                flag += " [NGOẠI LỆ]"
            if item.get("is_bridge"):
                flag += " [CẦU NỐI]"
            cid = item.get("cluster_id", -1)
            c_tag = f"Cụm {cid}" if cid >= 0 else "Khác"
            ma = item.get("node_data", {}).get("ma") or item["node_id"]
            print(f"  {i:>2}. Score: {item['score']:.4f} ({c_tag}){flag} | {ma}")
            if item.get("breadcrumb"):
                bc = " ".join(item['breadcrumb'].replace("\r", " ").replace("\n", " ").split())
                print(f"      Phân cấp: {bc[:75]}")

        print("=" * 80)
        return res
    finally:
        retriever.close()


def run_compare(query: str, top_k: int = 5):
    print("\n" + "=" * 85)
    print("  SO SÁNH THỰC NGHIỆM: V1 (2-HOP BASELINE) vs. V2 (DBSCAN MULTI-HOP PROPOSED)")
    print(f"  Query: \"{query}\"")
    print("=" * 85)

    # 1. Chạy V1
    print("\n>>> Đang chạy V1 (2-Hop Baseline)...")
    r1 = GraphRetriever()
    try:
        res1 = r1.retrieve(query, top_k_seed=top_k, context_budget=top_k)
    finally:
        r1.close()

    # 2. Chạy V2
    print(">>> Đang chạy V2 (DBSCAN + Multi-Hop)...")
    r2 = GraphRetrieverV2()
    try:
        res2 = r2.retrieve(query, top_m=25, max_hops=4, context_budget=top_k)
    finally:
        r2.close()

    # 3. Bảng so sánh chỉ số định lượng
    s1 = res1["stats"]
    s2 = res2["stats"]

    print("\n" + "=" * 85)
    print("  BẢNG SO SÁNH ĐỊNH LƯỢNG (A/B TESTING RESULTS)")
    print("=" * 85)
    print(f"{'Tiêu chí đánh giá':<40} | {'V1 (Baseline 2-Hop)':<20} | {'V2 (DBSCAN Multi-Hop)':<20}")
    print("-" * 85)
    print(f"{'Số ứng viên ban đầu (Seed Candidates)':<40} | {s1['num_seeds']:<20} | {s2['num_candidates']:<20}")
    print(f"{'Số cụm chủ đề phân tách (DBSCAN)':<40} | {'N/A (Chưa có)':<20} | {s2['num_clusters']:<20}")
    print(f"{'Số điểm nhiễu được lọc (Noise)':<40} | {'0 (Không lọc)':<20} | {s2['num_noise']:<20}")
    print(f"{'Cầu nối suy luận liên cụm (Bridge)':<40} | {'0 (Không có)':<20} | {s2['num_bridge_paths']:<20}")
    print(f"{'Độ sâu bước nhảy tối đa (Max Hops)':<40} | {'2 Hops':<20} | {'4 Hops':<20}")
    print(f"{'Số điều khoản ngoại lệ bắt được':<40} | {s1['num_exceptions']:<20} | {s2['num_exceptions']:<20}")
    print(f"{'Thời gian thực thi (giây)':<40} | {s1['execution_time_seconds']:<20} | {s2['execution_time_seconds']:<20}")
    print("=" * 85)

    v1_nodes = [n["node_id"] for n in res1["selected_nodes"]]
    v2_nodes = [n["node_id"] for n in res2["selected_nodes"]]
    print(f"\nV1 Nodes được chọn ({len(v1_nodes)}): {', '.join(v1_nodes)}")
    print(f"V2 Nodes được chọn ({len(v2_nodes)}): {', '.join(v2_nodes)}")

    new_in_v2 = set(v2_nodes) - set(v1_nodes)
    if new_in_v2:
        print(f"\n[ĐỘ PHỦ V2] Các điều khoản mới được V2 phát hiện qua cụm & cầu nối: {', '.join(new_in_v2)}")

    print("=" * 85)


def main():
    parser = argparse.ArgumentParser(
        description="Truy cứu & Suy luận Quy chuẩn FIA F1 V2 (DBSCAN + Multi-Hop)"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="When does a Competition commence?",
        help="Câu hỏi cần tra cứu",
    )
    parser.add_argument(
        "--mode",
        choices=["v2", "compare"],
        default="v2",
        help="Chế độ chạy: 'v2' (chỉ chạy V2), 'compare' (so sánh V1 vs V2)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Số lượng context budget (mặc định: 10)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Tạo file HTML và mở trình duyệt trực quan hóa V2",
    )

    args = parser.parse_args()

    if args.mode == "compare":
        run_compare(args.query, top_k=args.top_k)
    else:
        res = run_v2(args.query, context_budget=args.top_k)
        if args.visualize and res is not None:
            import webbrowser
            html_file = generate_reasoning_html_v2(res)
            abs_p = os.path.abspath(html_file)
            print(f"\n[TRỰC QUAN HÓA V2] Đã tạo file: {abs_p}")
            webbrowser.open(f"file:///{abs_p}")


if __name__ == "__main__":
    main()
