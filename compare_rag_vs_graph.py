"""
compare_rag_vs_graph.py
=======================
Script đánh giá & so sánh toàn diện giữa:
  1. Traditional Vector Search (RAG Retrieval Baseline)
  2. Regulation Graph V2 (DBSCAN Cluster-Guided Adaptive Multi-Hop - graph_retriever_v2.py)

Dựa trên bộ dữ liệu: "1000 lẻ 1 câu hỏi vì sao.json"
Đo lường đầy đủ 3 trục theo yêu cầu:
  - Tính hiệu quả (Effectiveness): Recall@5, Recall@10, MRR, Exception Coverage, Graph Gain
  - Hiệu năng (Performance): Avg Latency (ms), P95 Latency (ms) tách riêng cho từng mô hình
  - Chi phí (Cost & Resource): Độ dài context (ký tự & ước lượng token), dung lượng lưu trữ, RAM

Cách chạy:
  python compare_rag_vs_graph.py                     # Mặc định: 25 câu/nhóm (100 câu)
  python compare_rag_vs_graph.py --all               # Chạy toàn bộ 1001 câu
  python compare_rag_vs_graph.py --samples-per-cat 50
  python compare_rag_vs_graph.py --category exception --limit 20
"""

import os
import sys
import json
import time
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config
from sentence_transformers import SentenceTransformer
from graph_retriever_v2 import GraphRetrieverV2

BENCHMARK_FILE = os.path.join(config.PROJECT_DIR, "1000 lẻ 1 câu hỏi vì sao.json")
DEFAULT_OUTPUT = os.path.join(config.PROJECT_DIR, "comparison_report_1000.json")
CATEGORIES = ["single_hop", "hierarchy", "cross_regulation", "exception"]


def get_process_memory_mb():
    """Đo RAM tiến trình hiện tại (MB), trả về None nếu chưa cài psutil."""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024 * 1024), 2)
    except ImportError:
        return None


def estimate_vector_context_chars(metadata, indices):
    """Ước lượng tổng số ký tự context từ top-k kết quả Vector Search."""
    total_chars = 0
    for idx in indices:
        if 0 <= idx < len(metadata):
            item = metadata[idx]
            text = item.get("full_content_to_embed") or item.get("noi_dung") or item.get("tieu_de") or ""
            total_chars += len(text)
    return total_chars


def estimate_graph_context_chars(selected_nodes):
    """Ước lượng tổng số ký tự context từ các node được Graph chọn."""
    total_chars = 0
    for node in selected_nodes:
        ndata = node.get("node_data") or {}
        text = (
            ndata.get("full_content_to_embed")
            or ndata.get("noi_dung")
            or ndata.get("text")
            or ndata.get("tieu_de")
            or node.get("breadcrumb")
            or ""
        )
        total_chars += len(str(text))
    return total_chars


def load_questions(file_path=BENCHMARK_FILE):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file benchmark: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def select_questions(all_data, args):
    if args.category != "all":
        selected = [q for q in all_data if q.get("category") == args.category]
        return selected[: args.limit] if args.limit else selected

    if args.all:
        return all_data

    if args.limit and not args.samples_per_cat:
        return all_data[: args.limit]

    per_cat = args.samples_per_cat or 25
    by_cat = {}
    for q in all_data:
        by_cat.setdefault(q.get("category"), []).append(q)

    selected = []
    for c in CATEGORIES:
        selected.extend(by_cat.get(c, [])[:per_cat])
    return selected


def compute_retrieval_metrics(top_ids, expected_nodes, expected_exceptions, extra_exceptions=None):
    hit_5 = any(nid in expected_nodes for nid in top_ids[:5])
    hit_10 = any(nid in expected_nodes for nid in top_ids[:10])

    rank = 0
    for r, nid in enumerate(top_ids, 1):
        if nid in expected_nodes:
            rank = r
            break
    mrr = (1.0 / rank) if rank > 0 else 0.0

    found_ex_pool = set(top_ids)
    if extra_exceptions:
        found_ex_pool |= set(extra_exceptions)
    ex_hit = sum(1 for ex in expected_exceptions if ex in found_ex_pool)

    return hit_5, hit_10, mrr, ex_hit


def init_stat_bucket():
    return {
        "count": 0,
        "vec_r5": 0,
        "vec_r10": 0,
        "vec_mrr_sum": 0.0,
        "vec_exceptions": 0,
        "vec_latencies_ms": [],
        "vec_context_chars": [],
        "graph_r5": 0,
        "graph_r10": 0,
        "graph_mrr_sum": 0.0,
        "graph_exceptions": 0,
        "graph_latencies_ms": [],
        "graph_context_chars": [],
        "total_expected_exceptions": 0,
    }


def run_comparison(questions, top_m=25, max_hops=4, context_budget=10, output_file=DEFAULT_OUTPUT):
    total = len(questions)
    print("=" * 100)
    print(f"  ĐÁNH GIÁ SO SÁNH: TRADITIONAL VECTOR SEARCH (RAG) vs. REGULATION GRAPH V2")
    print(f"  Số câu hỏi: {total} | top_m={top_m} | max_hops={max_hops} | context_budget={context_budget}")
    print("=" * 100)

    # 1. Nạp tài nguyên Vector dùng chung
    print("\n[1/3] Đang nạp Embeddings & Metadata...")
    t_load0 = time.time()
    embeddings = np.load(config.EMBEDDINGS_NPY)
    with open(config.METADATA_JSON, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if len(metadata) != embeddings.shape[0]:
        min_len = min(len(metadata), embeddings.shape[0])
        metadata = metadata[:min_len]
        embeddings = embeddings[:min_len]

    print(f"[2/3] Đang nạp Embedding Model ({config.EMBEDDING_MODEL_NAME})...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    model.max_seq_length = config.MAX_SEQ_LENGTH
    vector_load_time = time.time() - t_load0

    # 2. Kết nối Regulation Graph V2 (dùng chung model & embeddings đã nạp)
    print("[3/3] Đang kết nối Neo4j & khởi tạo Regulation Graph V2...")
    retriever = None
    has_graph = False
    try:
        retriever = GraphRetrieverV2()
        retriever._embeddings = embeddings
        retriever._metadata = metadata
        retriever._id_to_idx = {
            m.get("id"): idx for idx, m in enumerate(metadata) if m.get("id")
        }
        retriever._model = model
        with retriever.driver.session() as s:
            s.run("RETURN 1 AS ping").single()
        has_graph = True
        print("-> Kết nối Regulation Graph V2 (Neo4j) thành công!")
    except Exception as e:
        print(f"[CẢNH BÁO] Không thể kết nối Neo4j: {e}")
        print("-> Chỉ chạy được Vector Search.")

    ram_after_load_mb = get_process_memory_mb()
    emb_disk_mb = os.path.getsize(config.EMBEDDINGS_NPY) / (1024 * 1024)
    meta_disk_mb = os.path.getsize(config.METADATA_JSON) / (1024 * 1024)

    all_cats = CATEGORIES + ["overall"]
    stats = {c: init_stat_bucket() for c in all_cats}
    per_query_logs = []

    print("\nĐang chạy benchmark trên từng câu hỏi...\n")
    t_eval_start = time.time()

    for i, item in enumerate(questions, 1):
        qid = item["id"]
        cat = item.get("category", "single_hop")
        query = item["question"]
        expected_nodes = set(item.get("expected_nodes", []))
        expected_exceptions = set(item.get("expected_exceptions", []))

        # ── A. Traditional Vector Search ──
        t_v0 = time.perf_counter()
        q_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        vec_scores = np.dot(embeddings, q_vec)
        vec_top_idx = np.argsort(vec_scores)[::-1][:context_budget]
        vec_ms = (time.perf_counter() - t_v0) * 1000.0

        vec_top_ids = [metadata[idx]["id"] for idx in vec_top_idx if idx < len(metadata)]
        vec_ctx_chars = estimate_vector_context_chars(metadata, vec_top_idx)

        v_h5, v_h10, v_mrr, v_ex = compute_retrieval_metrics(
            vec_top_ids, expected_nodes, expected_exceptions
        )

        # ── B. Regulation Graph V2 ──
        g_ms = 0.0
        g_ctx_chars = 0
        g_h5, g_h10, g_mrr, g_ex = False, False, 0.0, 0
        graph_top_ids = []

        if has_graph and retriever:
            t_g0 = time.perf_counter()
            try:
                g_res = retriever.retrieve(
                    query=query,
                    top_m=top_m,
                    max_hops=max_hops,
                    context_budget=context_budget,
                )
                g_ms = (time.perf_counter() - t_g0) * 1000.0

                selected_nodes = g_res.get("selected_nodes", [])
                graph_top_ids = [n["node_id"] for n in selected_nodes]
                g_ctx_chars = estimate_graph_context_chars(selected_nodes)

                found_ex = set()
                for ex in g_res.get("exceptions", []):
                    if ex.get("source_id"):
                        found_ex.add(ex["source_id"])
                    if ex.get("target_id"):
                        found_ex.add(ex["target_id"])
                for sn in selected_nodes:
                    if sn.get("is_exception"):
                        found_ex.add(sn["node_id"])

                g_h5, g_h10, g_mrr, g_ex = compute_retrieval_metrics(
                    graph_top_ids, expected_nodes, expected_exceptions, found_ex
                )
            except Exception as e:
                g_ms = (time.perf_counter() - t_g0) * 1000.0
                print(f"  [Lỗi Graph ở {qid}]: {e}")

        # ── C. Cập nhật thống kê ──
        num_ex = len(expected_exceptions)
        for c in (cat, "overall"):
            if c not in stats:
                continue
            b = stats[c]
            b["count"] += 1
            if v_h5:
                b["vec_r5"] += 1
            if v_h10:
                b["vec_r10"] += 1
            b["vec_mrr_sum"] += v_mrr
            b["vec_exceptions"] += v_ex
            b["vec_latencies_ms"].append(vec_ms)
            b["vec_context_chars"].append(vec_ctx_chars)

            if has_graph:
                if g_h5:
                    b["graph_r5"] += 1
                if g_h10:
                    b["graph_r10"] += 1
                b["graph_mrr_sum"] += g_mrr
                b["graph_exceptions"] += g_ex
                b["graph_latencies_ms"].append(g_ms)
                b["graph_context_chars"].append(g_ctx_chars)

            b["total_expected_exceptions"] += num_ex

        per_query_logs.append(
            {
                "id": qid,
                "category": cat,
                "vec_r10": v_h10,
                "vec_mrr": round(v_mrr, 4),
                "vec_latency_ms": round(vec_ms, 2),
                "vec_ctx_chars": vec_ctx_chars,
                "graph_r10": g_h10 if has_graph else None,
                "graph_mrr": round(g_mrr, 4) if has_graph else None,
                "graph_latency_ms": round(g_ms, 2) if has_graph else None,
                "graph_ctx_chars": g_ctx_chars if has_graph else None,
            }
        )

        pct = (i / total) * 100
        g_str = f"Graph R@10: {'[x]' if g_h10 else '[ ]'} ({g_ms:>6.0f}ms)" if has_graph else "Graph: N/A"
        print(
            f"[{i:>4}/{total:>4}] ({pct:>5.1f}%) {qid} ({cat:16s}) | "
            f"Vec R@10: {'[x]' if v_h10 else '[ ]'} ({vec_ms:>5.0f}ms) | {g_str}"
        )

    if retriever:
        retriever.close()

    total_wall_s = time.time() - t_eval_start

    # 3. Tổng hợp kết quả
    summary = {}
    for c in all_cats:
        b = stats[c]
        cnt = b["count"]
        if cnt == 0:
            continue

        vec_r5_pct = (b["vec_r5"] / cnt) * 100
        vec_r10_pct = (b["vec_r10"] / cnt) * 100
        vec_mrr_avg = b["vec_mrr_sum"] / cnt
        vec_avg_ms = float(np.mean(b["vec_latencies_ms"]))
        vec_p95_ms = float(np.percentile(b["vec_latencies_ms"], 95))
        vec_avg_chars = float(np.mean(b["vec_context_chars"]))

        tot_ex = b["total_expected_exceptions"]
        vec_ex_pct = (b["vec_exceptions"] / tot_ex * 100) if tot_ex > 0 else None

        entry = {
            "count": cnt,
            "vector": {
                "recall_at_5_pct": round(vec_r5_pct, 2),
                "recall_at_10_pct": round(vec_r10_pct, 2),
                "mrr": round(vec_mrr_avg, 4),
                "exception_coverage_pct": round(vec_ex_pct, 2) if vec_ex_pct is not None else None,
                "avg_latency_ms": round(vec_avg_ms, 2),
                "p95_latency_ms": round(vec_p95_ms, 2),
                "avg_context_chars": round(vec_avg_chars, 1),
                "est_avg_tokens": round(vec_avg_chars / 4.0, 1),
            },
        }

        if has_graph and b["graph_latencies_ms"]:
            g_r5_pct = (b["graph_r5"] / cnt) * 100
            g_r10_pct = (b["graph_r10"] / cnt) * 100
            g_mrr_avg = b["graph_mrr_sum"] / cnt
            g_avg_ms = float(np.mean(b["graph_latencies_ms"]))
            g_p95_ms = float(np.percentile(b["graph_latencies_ms"], 95))
            g_avg_chars = float(np.mean(b["graph_context_chars"]))
            g_ex_pct = (b["graph_exceptions"] / tot_ex * 100) if tot_ex > 0 else None

            entry["graph"] = {
                "recall_at_5_pct": round(g_r5_pct, 2),
                "recall_at_10_pct": round(g_r10_pct, 2),
                "mrr": round(g_mrr_avg, 4),
                "exception_coverage_pct": round(g_ex_pct, 2) if g_ex_pct is not None else None,
                "avg_latency_ms": round(g_avg_ms, 2),
                "p95_latency_ms": round(g_p95_ms, 2),
                "avg_context_chars": round(g_avg_chars, 1),
                "est_avg_tokens": round(g_avg_chars / 4.0, 1),
            }
            entry["graph_gain_r10_pct"] = round(g_r10_pct - vec_r10_pct, 2)
            entry["latency_ratio_graph_vs_vec"] = round(g_avg_ms / max(vec_avg_ms, 0.01), 2)

        summary[c] = entry

    # 4. In 3 bảng báo cáo
    cat_labels = {
        "single_hop": "1. Single-hop",
        "hierarchy": "2. Hierarchy",
        "cross_regulation": "3. Cross-Reg",
        "exception": "4. Exception",
        "overall": "★ OVERALL",
    }

    print("\n" + "=" * 100)
    print("  BẢNG 1: SO SÁNH TÍNH HIỆU QUẢ (EFFECTIVENESS)")
    print("=" * 100)
    print(
        f"{'Nhóm câu hỏi':16s} | {'N':>4s} | "
        f"{'Vec R@5':>7s} | {'Grp R@5':>7s} | "
        f"{'Vec R@10':>8s} | {'Grp R@10':>8s} | {'Gain':>7s} | "
        f"{'Vec MRR':>7s} | {'Grp MRR':>7s} | {'Ex.Cov (V->G)':>14s}"
    )
    print("-" * 100)
    for c in all_cats:
        if c not in summary:
            continue
        s = summary[c]
        v = s["vector"]
        g = s.get("graph")
        if c == "overall":
            print("-" * 100)
        if g:
            ex_v = f"{v['exception_coverage_pct']:.1f}%" if v["exception_coverage_pct"] is not None else "-"
            ex_g = f"{g['exception_coverage_pct']:.1f}%" if g["exception_coverage_pct"] is not None else "-"
            ex_str = f"{ex_v}->{ex_g}" if ex_v != "-" else "N/A"
            print(
                f"{cat_labels[c]:16s} | {s['count']:>4d} | "
                f"{v['recall_at_5_pct']:>6.1f}% | {g['recall_at_5_pct']:>6.1f}% | "
                f"{v['recall_at_10_pct']:>7.1f}% | {g['recall_at_10_pct']:>7.1f}% | "
                f"{s['graph_gain_r10_pct']:>+6.1f}% | "
                f"{v['mrr']:>7.3f} | {g['mrr']:>7.3f} | {ex_str:>14s}"
            )
        else:
            print(
                f"{cat_labels[c]:16s} | {s['count']:>4d} | "
                f"{v['recall_at_5_pct']:>6.1f}% | {'N/A':>7s} | "
                f"{v['recall_at_10_pct']:>7.1f}% | {'N/A':>8s} | {'N/A':>7s} | "
                f"{v['mrr']:>7.3f} | {'N/A':>7s} | {'N/A':>14s}"
            )

    print("\n" + "=" * 100)
    print("  BẢNG 2: SO SÁNH HIỆU NĂNG (LATENCY) & CHI PHÍ CONTEXT (TOKENS)")
    print("=" * 100)
    print(
        f"{'Nhóm câu hỏi':16s} | "
        f"{'Vec Avg':>9s} | {'Vec P95':>9s} | "
        f"{'Grp Avg':>9s} | {'Grp P95':>9s} | {'Chậm hơn':>8s} | "
        f"{'Vec Tok':>8s} | {'Grp Tok':>8s}"
    )
    print("-" * 100)
    for c in all_cats:
        if c not in summary:
            continue
        s = summary[c]
        v = s["vector"]
        g = s.get("graph")
        if c == "overall":
            print("-" * 100)
        if g:
            print(
                f"{cat_labels[c]:16s} | "
                f"{v['avg_latency_ms']:>7.1f}ms | {v['p95_latency_ms']:>7.1f}ms | "
                f"{g['avg_latency_ms']:>7.1f}ms | {g['p95_latency_ms']:>7.1f}ms | "
                f"{s['latency_ratio_graph_vs_vec']:>7.1f}x | "
                f"{v['est_avg_tokens']:>8.0f} | {g['est_avg_tokens']:>8.0f}"
            )
        else:
            print(
                f"{cat_labels[c]:16s} | "
                f"{v['avg_latency_ms']:>7.1f}ms | {v['p95_latency_ms']:>7.1f}ms | "
                f"{'N/A':>9s} | {'N/A':>9s} | {'N/A':>8s} | "
                f"{v['est_avg_tokens']:>8.0f} | {'N/A':>8s}"
            )

    print("\n" + "=" * 100)
    print("  BẢNG 3: CHI PHÍ HẠ TẦNG & TÀI NGUYÊN")
    print("=" * 100)
    print(f"  - Thời gian nạp Vector + Model:   {vector_load_time:.2f}s")
    print(f"  - Dung lượng Embeddings (.npy):  {emb_disk_mb:.2f} MB")
    print(f"  - Dung lượng Metadata (.json):   {meta_disk_mb:.2f} MB")
    if ram_after_load_mb is not None:
        print(f"  - RAM tiến trình sau khi nạp:    {ram_after_load_mb:.2f} MB")
    print(f"  - Tổng thời gian chạy benchmark: {total_wall_s:.1f}s")
    print("  - Kiến trúc hạ tầng:")
    print("      + Vector Search: Chỉ cần file .npy/.json + Embedding model (không cần DB).")
    print("      + Regulation Graph V2: Cần thêm Neo4j DB + bước trích xuất quan hệ & DBSCAN.")
    print("=" * 100)

    report = {
        "meta": {
            "benchmark_file": BENCHMARK_FILE,
            "total_questions": total,
            "top_m": top_m,
            "max_hops": max_hops,
            "context_budget": context_budget,
            "has_graph": has_graph,
            "total_wall_time_s": round(total_wall_s, 2),
            "vector_load_time_s": round(vector_load_time, 2),
            "embeddings_disk_mb": round(emb_disk_mb, 2),
            "metadata_disk_mb": round(meta_disk_mb, 2),
            "process_ram_mb": ram_after_load_mb,
        },
        "summary_by_category": summary,
        "per_query": per_query_logs,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Đã xuất báo cáo chi tiết ra: {output_file}")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="So sánh toàn diện Traditional Vector Search vs. Regulation Graph V2"
    )
    parser.add_argument("--samples-per-cat", type=int, default=None, help="Số câu mỗi nhóm (mặc định: 25)")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn tổng số câu")
    parser.add_argument(
        "--category",
        type=str,
        default="all",
        choices=["all"] + CATEGORIES,
        help="Chỉ chạy 1 nhóm câu hỏi cụ thể",
    )
    parser.add_argument("--all", action="store_true", help="Chạy toàn bộ 1001 câu")
    parser.add_argument("--top-m", type=int, default=25, help="Số ứng viên đầu vào cho Graph V2")
    parser.add_argument("--max-hops", type=int, default=4, help="Số hop tối đa của Graph V2")
    parser.add_argument("--budget", type=int, default=10, help="Context budget (top-K) cho cả 2 mô hình")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Đường dẫn file JSON xuất kết quả")

    args = parser.parse_args()
    all_data = load_questions()
    selected = select_questions(all_data, args)

    run_comparison(
        questions=selected,
        top_m=args.top_m,
        max_hops=args.max_hops,
        context_budget=args.budget,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
