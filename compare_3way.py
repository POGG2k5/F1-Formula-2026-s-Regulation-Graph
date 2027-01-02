"""
compare_3way.py
===============
Đánh giá & so sánh 3 phương pháp trên bộ "1000 lẻ 1 câu hỏi vì sao.json":
  1. Traditional RAG (Raw Text Only - embeddings_traditional.npy)
  2. Graph-Enriched Vector RAG (embeddings_bgem3.npy + metadata_bgem3.json)
  3. Regulation Graph V2 (graph_retriever_v2.py - Neo4j DBSCAN Adaptive Multi-Hop)

Đo lường:
  - Recall@5, Recall@10, MRR, Exception Coverage
  - Latency (Avg ms, P95 ms)
  - Context size (số ký tự & ước lượng token = chars / 4)

Cách chạy:
  python compare_3way.py                        # Mặc định: 25 câu/nhóm (100 câu)
  python compare_3way.py --samples-per-cat 50
  python compare_3way.py --all                  # Toàn bộ 1001 câu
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
from traditional_rag import TraditionalRAG

BENCHMARK_FILE = os.path.join(config.PROJECT_DIR, "1000 lẻ 1 câu hỏi vì sao.json")
TRICKY_FILE = os.path.join(config.PROJECT_DIR, "graph_tricky_reasoning_questions.json")
DEFAULT_OUTPUT = os.path.join(config.PROJECT_DIR, "comparison_3way_report.json")
CATEGORIES = ["single_hop", "hierarchy", "cross_regulation", "exception"]


def load_questions(file_path=BENCHMARK_FILE):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def select_questions(all_data, args, is_tricky=False):
    if args.category != "all":
        selected = [q for q in all_data if q.get("category") == args.category]
        return selected[: args.limit] if args.limit else selected
    if args.all or is_tricky:
        return all_data[: args.limit] if args.limit else all_data
    if args.limit and not args.samples_per_cat:
        return all_data[: args.limit]

    per_cat = args.samples_per_cat or 25
    by_cat = {}
    for q in all_data:
        by_cat.setdefault(q.get("category"), []).append(q)

    selected = []
    for c in by_cat:
        selected.extend(by_cat.get(c, [])[:per_cat])
    return selected


def compute_metrics(top_ids, expected_nodes, expected_exceptions, extra_exceptions=None):
    hit_5 = any(nid in expected_nodes for nid in top_ids[:5])
    hit_10 = any(nid in expected_nodes for nid in top_ids[:10])
    rank = 0
    for r, nid in enumerate(top_ids, 1):
        if nid in expected_nodes:
            rank = r
            break
    mrr = (1.0 / rank) if rank > 0 else 0.0

    pool = set(top_ids)
    if extra_exceptions:
        pool |= set(extra_exceptions)
    ex_hit = sum(1 for ex in expected_exceptions if ex in pool)
    return hit_5, hit_10, mrr, ex_hit


def init_model_stats():
    return {
        "r5": 0,
        "r10": 0,
        "mrr_sum": 0.0,
        "ex_hits": 0,
        "latencies_ms": [],
        "context_chars": [],
    }


def summarize_bucket(st, count, total_ex):
    if count == 0:
        return None
    lats = st["latencies_ms"]
    ctx = st["context_chars"]
    avg_ctx = float(np.mean(ctx)) if ctx else 0.0
    return {
        "recall_at_5": round(st["r5"] / count, 4),
        "recall_at_10": round(st["r10"] / count, 4),
        "mrr": round(st["mrr_sum"] / count, 4),
        "exception_coverage": round(st["ex_hits"] / total_ex, 4) if total_ex > 0 else None,
        "avg_latency_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        "avg_context_chars": round(avg_ctx, 1),
        "est_context_tokens": round(avg_ctx / 4.0, 1),
    }


def run_3way(questions, top_m=25, max_hops=4, context_budget=10, output_file=DEFAULT_OUTPUT):
    from sentence_transformers import SentenceTransformer

    print("=" * 105)
    print("  SO SÁNH 3 MÔ HÌNH: TRADITIONAL RAG vs. GRAPH-ENRICHED VECTOR RAG vs. REGULATION GRAPH V2")
    print(f"  Số câu hỏi: {len(questions)} | top_m={top_m} | max_hops={max_hops} | context_budget={context_budget}")
    print("=" * 105)

    print(f"\n[1/4] Đang nạp model dùng chung ({config.EMBEDDING_MODEL_NAME})...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    model.max_seq_length = config.MAX_SEQ_LENGTH

    print("[2/4] Đang nạp Traditional RAG (raw text)...")
    trad_rag = TraditionalRAG(model=model)

    print("[3/4] Đang nạp Graph-Enriched Vector RAG...")
    ge_embeddings = np.load(config.EMBEDDINGS_NPY)
    with open(config.METADATA_JSON, "r", encoding="utf-8") as f:
        ge_metadata = json.load(f)
    if len(ge_metadata) != ge_embeddings.shape[0]:
        min_len = min(len(ge_metadata), ge_embeddings.shape[0])
        ge_metadata = ge_metadata[:min_len]
        ge_embeddings = ge_embeddings[:min_len]

    print("[4/4] Đang kết nối Regulation Graph V2 (Neo4j)...")
    retriever = None
    has_graph = False
    try:
        from graph_retriever_v2 import GraphRetrieverV2
        retriever = GraphRetrieverV2()
        retriever._embeddings = ge_embeddings
        retriever._metadata = ge_metadata
        retriever._id_to_idx = {
            m.get("id"): idx for idx, m in enumerate(ge_metadata) if m.get("id")
        }
        retriever._model = model
        with retriever.driver.session() as s:
            s.run("RETURN 1 AS ping").single()
        has_graph = True
        print("-> Kết nối Regulation Graph V2 thành công!")
    except Exception as e:
        print(f"[CẢNH BÁO] Không kết nối được Neo4j: {e}")
        print("-> Tiếp tục so sánh 2 mô hình Vector (Traditional vs. Graph-Enriched).")

    model_keys = ["traditional_rag", "graph_enriched_rag"]
    if has_graph:
        model_keys.append("regulation_graph_v2")

    dynamic_cats = list(dict.fromkeys(q.get("category", "unknown") for q in questions))
    all_cats = dynamic_cats + ["overall"]
    counts = {c: 0 for c in all_cats}
    total_expected_ex = {c: 0 for c in all_cats}
    stats = {c: {mk: init_model_stats() for mk in model_keys} for c in all_cats}

    print("\nĐang đánh giá từng câu hỏi...\n")
    for i, item in enumerate(questions, 1):
        query = item.get("question", "")
        cat = item.get("category", "unknown")
        expected_nodes = set(item.get("expected_nodes", []))
        expected_exceptions = set(item.get("expected_exceptions", []))

        target_cats = [cat, "overall"] if cat in dynamic_cats else ["overall"]
        for c in target_cats:
            counts[c] += 1
            total_expected_ex[c] += len(expected_exceptions)

        # Encode query 1 lần cho cả 2 model Vector
        t_q0 = time.perf_counter()
        q_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        enc_ms = (time.perf_counter() - t_q0) * 1000.0

        # 1. Traditional RAG
        t0 = time.perf_counter()
        trad_scores = np.dot(trad_rag.embeddings, q_vec)
        trad_top = np.argsort(trad_scores)[::-1][:10]
        trad_ms = enc_ms + (time.perf_counter() - t0) * 1000.0
        trad_ids = [trad_rag.metadata[idx]["id"] for idx in trad_top]
        trad_chars = sum(len(trad_rag.metadata[idx].get("raw_text", "")) for idx in trad_top[:5])
        h5, h10, mrr, exh = compute_metrics(trad_ids, expected_nodes, expected_exceptions)
        for c in target_cats:
            st = stats[c]["traditional_rag"]
            st["r5"] += int(h5); st["r10"] += int(h10); st["mrr_sum"] += mrr
            st["ex_hits"] += exh; st["latencies_ms"].append(trad_ms); st["context_chars"].append(trad_chars)

        # 2. Graph-Enriched Vector RAG
        t0 = time.perf_counter()
        ge_scores = np.dot(ge_embeddings, q_vec)
        ge_top = np.argsort(ge_scores)[::-1][:10]
        ge_ms = enc_ms + (time.perf_counter() - t0) * 1000.0
        ge_ids = [ge_metadata[idx]["id"] for idx in ge_top]
        ge_chars = sum(len(ge_metadata[idx].get("full_content_to_embed", "")) for idx in ge_top[:5])
        h5, h10, mrr, exh = compute_metrics(ge_ids, expected_nodes, expected_exceptions)
        for c in target_cats:
            st = stats[c]["graph_enriched_rag"]
            st["r5"] += int(h5); st["r10"] += int(h10); st["mrr_sum"] += mrr
            st["ex_hits"] += exh; st["latencies_ms"].append(ge_ms); st["context_chars"].append(ge_chars)

        # 3. Regulation Graph V2
        if has_graph:
            t0 = time.perf_counter()
            res = retriever.retrieve(
                query, top_m=top_m, max_hops=max_hops, context_budget=context_budget
            )
            gr_ms = (time.perf_counter() - t0) * 1000.0
            sel_nodes = res.get("selected_nodes", [])
            gr_ids = [n.get("node_id") for n in sel_nodes if n.get("node_id")]
            ex_list = []
            for ex in res.get("exceptions", []):
                if ex.get("source_id"): ex_list.append(ex["source_id"])
                if ex.get("target_id"): ex_list.append(ex["target_id"])
            gr_chars = sum(
                len(str(
                    (n.get("node_data") or {}).get("full_content_to_embed")
                    or (n.get("node_data") or {}).get("noi_dung")
                    or (n.get("node_data") or {}).get("text")
                    or n.get("breadcrumb")
                    or ""
                ))
                for n in sel_nodes
            )
            h5, h10, mrr, exh = compute_metrics(gr_ids, expected_nodes, expected_exceptions, ex_list)
            for c in target_cats:
                st = stats[c]["regulation_graph_v2"]
                st["r5"] += int(h5); st["r10"] += int(h10); st["mrr_sum"] += mrr
                st["ex_hits"] += exh; st["latencies_ms"].append(gr_ms); st["context_chars"].append(gr_chars)

        if i % 20 == 0 or i == len(questions):
            print(f"  Tiến độ: {i}/{len(questions)} câu")

    if retriever is not None:
        retriever.close()

    # Tổng hợp & in bảng
    report = {"total_questions": len(questions), "models": model_keys, "results": {}}
    print("\n" + "=" * 105)
    print(f"{'Category':<18} | {'Model':<22} | {'R@5':>7} | {'R@10':>7} | {'MRR':>7} | {'ExCov':>7} | {'AvgMs':>8} | {'Tokens':>7}")
    print("-" * 105)
    for c in all_cats:
        if counts[c] == 0:
            continue
        report["results"][c] = {"count": counts[c], "models": {}}
        for mk in model_keys:
            summary = summarize_bucket(stats[c][mk], counts[c], total_expected_ex[c])
            report["results"][c]["models"][mk] = summary
            ex_str = f"{summary['exception_coverage']:.3f}" if summary["exception_coverage"] is not None else "  N/A"
            print(
                f"{c:<18} | {mk:<22} | {summary['recall_at_5']:>7.3f} | {summary['recall_at_10']:>7.3f} | "
                f"{summary['mrr']:>7.3f} | {ex_str:>7} | {summary['avg_latency_ms']:>8.1f} | {summary['est_context_tokens']:>7.1f}"
            )
        print("-" * 105)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n-> Đã lưu báo cáo tại: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="So sánh 3 mô hình RAG trên FIA F1 Regulations")
    parser.add_argument(
        "--dataset",
        choices=["1000", "tricky", "both"],
        default="both",
        help="Bộ câu hỏi: '1000' | 'tricky' | 'both' (mặc định: both)",
    )
    parser.add_argument("--all", action="store_true", help="Chạy toàn bộ 1001 câu hỏi")
    parser.add_argument("--samples-per-cat", type=int, default=25, help="Số câu mỗi nhóm (mặc định: 25)")
    parser.add_argument("--category", type=str, default="all", help="Nhóm câu hỏi: all | tên category")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu")
    parser.add_argument("--top-m", type=int, default=25)
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--context-budget", type=int, default=10)
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.dataset in ("1000", "both"):
        all_data = load_questions(BENCHMARK_FILE)
        questions = select_questions(all_data, args, is_tricky=False)
        out_file = (
            args.output
            if args.dataset == "1000"
            else os.path.join(config.PROJECT_DIR, "comparison_3way_1000.json")
        )
        print("\n>>> BỘ DỮ LIỆU 1: 1000 lẻ 1 câu hỏi vì sao.json")
        run_3way(
            questions,
            top_m=args.top_m,
            max_hops=args.max_hops,
            context_budget=args.context_budget,
            output_file=out_file,
        )

    if args.dataset in ("tricky", "both"):
        tricky_data = load_questions(TRICKY_FILE)
        questions = select_questions(tricky_data, args, is_tricky=True)
        out_file = (
            args.output
            if args.dataset == "tricky"
            else os.path.join(config.PROJECT_DIR, "comparison_3way_tricky.json")
        )
        print("\n>>> BỘ DỮ LIỆU 2: graph_tricky_reasoning_questions.json")
        run_3way(
            questions,
            top_m=args.top_m,
            max_hops=args.max_hops,
            context_budget=args.context_budget,
            output_file=out_file,
        )


if __name__ == "__main__":
    main()
