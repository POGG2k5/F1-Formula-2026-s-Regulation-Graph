"""
eval_1000_questions.py
======================
Script danh gia bo 1.000 cau hoi '1000 le 1 cau hoi vi sao.json'
tren ca Vector Search va Hybrid Graph Reasoning (Neo4j).
Ho tro chon mau can bang theo 4 nhom: single_hop, hierarchy, cross_regulation, exception.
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
from graph_retriever import GraphRetriever

BENCHMARK_1000_FILE = os.path.join(config.PROJECT_DIR, "1000 lẻ 1 câu hỏi vì sao.json")
RESULTS_1000_FILE = os.path.join(config.PROJECT_DIR, "benchmark_results_1000.json")

def load_1000_questions(file_path=BENCHMARK_1000_FILE):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Khong tim thay file: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def run_benchmark(questions, mode="compare", top_k_seed=7, context_budget=10, output_file=RESULTS_1000_FILE):
    total = len(questions)
    print("=" * 85)
    print(f"  BAT DAU DANH GIA TREN BO DU LIEU ({total} CAU HOI)")
    print(f"  Che do: {mode.upper()} | Seeds: {top_k_seed} | Context budget: {context_budget}")
    print("=" * 85)

    print("\n[1/3] Dang nap Embeddings va Metadata...")
    embeddings = np.load(config.EMBEDDINGS_NPY)
    with open(config.METADATA_JSON, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if len(metadata) != embeddings.shape[0]:
        min_len = min(len(metadata), embeddings.shape[0])
        metadata = metadata[:min_len]
        embeddings = embeddings[:min_len]

    print("[2/3] Dang khoi tao Model BAAI/bge-m3...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    model.max_seq_length = config.MAX_SEQ_LENGTH

    retriever = None
    has_graph = False
    if mode in ("compare", "hybrid"):
        print("[3/3] Dang ket noi Neo4j Graph Database...")
        try:
            retriever = GraphRetriever()
            retriever._ensure_vector_resources()
            retriever._metadata = metadata
            retriever._id_to_idx = {m.get("id"): idx for idx, m in enumerate(metadata) if m.get("id")}
            retriever._embeddings = embeddings
            with retriever.driver.session() as s:
                s.run("RETURN 1 AS ping").single()
            has_graph = True
            print("-> Ket noi Neo4j thanh cong!")
        except Exception as e:
            print(f"[CANH BAO] Khong the ket noi Neo4j: {e}")
            has_graph = False
            mode = "vector"
    else:
        print("[3/3] Che do chi kiem tra Vector Search")

    categories = ["single_hop", "exception", "cross_regulation", "hierarchy", "overall"]
    stats = {
        cat: {
            "count": 0,
            "vec_r5": 0, "vec_r10": 0, "vec_mrr": 0.0, "vec_exceptions": 0,
            "hyb_r5": 0, "hyb_r10": 0, "hyb_mrr": 0.0, "hyb_exceptions": 0,
            "total_expected_exceptions": 0,
        }
        for cat in categories
    }

    print("\nDang chay danh gia tung truy van...")
    start_eval_time = time.time()

    for i, item in enumerate(questions, 1):
        t_query_start = time.time()
        qid = item["id"]
        cat = item["category"]
        query = item["question"]
        expected_nodes = set(item.get("expected_nodes", []))
        expected_exceptions = set(item.get("expected_exceptions", []))

        # Vector search
        q_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        vec_scores = np.dot(embeddings, q_vec)
        vec_top10_idx = np.argsort(vec_scores)[::-1][:10]
        vec_top10_ids = [metadata[idx]["id"] for idx in vec_top10_idx if idx < len(metadata)]

        # Hybrid search
        hyb_top10_ids = []
        hyb_found_exceptions = set()
        if has_graph and retriever:
            try:
                hyb_res = retriever.retrieve(query, top_k_seed=top_k_seed, context_budget=context_budget)
                hyb_top10_ids = [n["node_id"] for n in hyb_res.get("selected_nodes", [])]
                for ex in hyb_res.get("exceptions", []):
                    hyb_found_exceptions.add(ex.get("source_id"))
                    hyb_found_exceptions.add(ex.get("target_id"))
                for sn in hyb_res.get("selected_nodes", []):
                    if sn.get("is_exception"):
                        hyb_found_exceptions.add(sn["node_id"])
            except Exception as e:
                hyb_top10_ids = list(vec_top10_ids)

        # Metrics Vector
        vec_hit_5 = any(nid in expected_nodes for nid in vec_top10_ids[:5])
        vec_hit_10 = any(nid in expected_nodes for nid in vec_top10_ids[:10])
        vec_rank = 0
        for r, nid in enumerate(vec_top10_ids, 1):
            if nid in expected_nodes:
                vec_rank = r
                break
        vec_mrr = (1.0 / vec_rank) if vec_rank > 0 else 0.0
        vec_ex_hit = sum(1 for ex in expected_exceptions if ex in vec_top10_ids)

        # Metrics Hybrid
        if has_graph:
            hyb_hit_5 = any(nid in expected_nodes for nid in hyb_top10_ids[:5])
            hyb_hit_10 = any(nid in expected_nodes for nid in hyb_top10_ids[:10])
            hyb_rank = 0
            for r, nid in enumerate(hyb_top10_ids, 1):
                if nid in expected_nodes:
                    hyb_rank = r
                    break
            hyb_mrr = (1.0 / hyb_rank) if hyb_rank > 0 else 0.0
            hyb_ex_hit = sum(1 for ex in expected_exceptions if ex in hyb_found_exceptions or ex in hyb_top10_ids)
        else:
            hyb_hit_5, hyb_hit_10, hyb_mrr, hyb_ex_hit = 0, 0, 0.0, 0

        # Accumulate
        target_cats = [cat, "overall"]
        num_expected_ex = len(expected_exceptions)
        for c in target_cats:
            if c not in stats:
                continue
            stats[c]["count"] += 1
            if vec_hit_5:  stats[c]["vec_r5"] += 1
            if vec_hit_10: stats[c]["vec_r10"] += 1
            stats[c]["vec_mrr"] += vec_mrr
            stats[c]["vec_exceptions"] += vec_ex_hit

            if hyb_hit_5:  stats[c]["hyb_r5"] += 1
            if hyb_hit_10: stats[c]["hyb_r10"] += 1
            stats[c]["hyb_mrr"] += hyb_mrr
            stats[c]["hyb_exceptions"] += hyb_ex_hit
            stats[c]["total_expected_exceptions"] += num_expected_ex

        elapsed_q = time.time() - t_query_start
        pct = (i / total) * 100
        ex_info = f"Ex: {hyb_ex_hit}/{num_expected_ex}" if num_expected_ex > 0 else "Ex: -"
        hyb_status = f"Hyb R@10: {'[x]' if hyb_hit_10 else '[ ]'}" if has_graph else "Hyb: N/A"
        print(f"[{i:>3}/{total:>3}] ({pct:>5.1f}%) {qid} ({cat:16s}) | "
              f"Vec R@10: {'[x]' if vec_hit_10 else '[ ]'} | {hyb_status} | {ex_info:9s} | {elapsed_q:.2f}s")

    if retriever:
        retriever.close()
    total_time = time.time() - start_eval_time

    # Print summary table
    print("\n" + "=" * 94)
    print("  BANG KET QUA DANH GIA THUC NGHIEM: VECTOR SEARCH vs. GRAPH REASONING")
    print(f"  File du lieu: 1000 le 1 cau hoi vi sao.json | Tong cau: {total} | Thoi gian: {total_time:.1f}s ({total_time/total:.2f}s/cau)")
    print("=" * 94)

    header = (
        f"{'Nhom cau hoi':20s} | {'So cau':>6s} | "
        f"{'Vector R@10':>11s} | {'Graph R@10':>10s} | {'Graph Gain':>10s} | "
        f"{'Vector MRR':>10s} | {'Graph MRR':>10s} | {'Ex. Coverage':>13s}"
    )
    print(header)
    print("-" * 94)

    cat_labels = {
        "single_hop": "1. Single-hop Direct",
        "exception": "2. Exception Logic",
        "cross_regulation": "3. Cross-Regulation",
        "hierarchy": "4. Hierarchy Scope",
        "overall": "★ TOAN BO (OVERALL)",
    }

    for cat in ["single_hop", "exception", "cross_regulation", "hierarchy", "overall"]:
        st = stats[cat]
        cnt = st["count"]
        if cnt == 0:
            continue
        vec_r10_pct = (st["vec_r10"] / cnt) * 100
        hyb_r10_pct = (st["hyb_r10"] / cnt) * 100 if has_graph else 0.0
        gain_pct = hyb_r10_pct - vec_r10_pct if has_graph else 0.0

        vec_mrr_avg = st["vec_mrr"] / cnt
        hyb_mrr_avg = (st["hyb_mrr"] / cnt) if has_graph else 0.0

        tot_ex = st["total_expected_exceptions"]
        if tot_ex > 0:
            ex_cov_vec = (st["vec_exceptions"] / tot_ex) * 100
            ex_cov_hyb = (st["hyb_exceptions"] / tot_ex) * 100 if has_graph else 0.0
            ex_str = f"{ex_cov_hyb:.1f}% ({ex_cov_hyb - ex_cov_vec:+.1f}%)" if has_graph else f"{ex_cov_vec:.1f}%"
        else:
            ex_str = "N/A"

        graph_r10_str = f"{hyb_r10_pct:>9.1f}%" if has_graph else "N/A"
        gain_str = f"{gain_pct:+.1f}%" if has_graph else "N/A"
        graph_mrr_str = f"{hyb_mrr_avg:>10.3f}" if has_graph else "N/A"

        row = (
            f"{cat_labels[cat]:20s} | {cnt:>6d} | "
            f"{vec_r10_pct:>10.1f}% | {graph_r10_str:>10s} | {gain_str:>10s} | "
            f"{vec_mrr_avg:>10.3f} | {graph_mrr_str:>10s} | {ex_str:>13s}"
        )
        if cat == "overall":
            print("-" * 94)
        print(row)
    print("=" * 94)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Da luu chi tiet so lieu danh gia vao: {output_file}")
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Danh gia 1000 cau hoi vi sao")
    parser.add_argument("--samples-per-cat", type=int, default=None, help="So cau lay deu cho moi nhom (vd: 25)")
    parser.add_argument("--limit", type=int, default=None, help="Gioi han tong so cau")
    parser.add_argument("--category", type=str, default="all", choices=["all", "single_hop", "exception", "cross_regulation", "hierarchy"])
    parser.add_argument("--mode", type=str, default="compare", choices=["compare", "vector", "hybrid"])
    parser.add_argument("--all", action="store_true", help="Chay toan bo 1000 cau")

    args = parser.parse_args()
    all_data = load_1000_questions()

    if args.category != "all":
        selected_questions = [q for q in all_data if q.get("category") == args.category]
        if args.limit:
            selected_questions = selected_questions[:args.limit]
    elif args.samples_per_cat:
        # Lay deu moi nhom N cau
        by_cat = {}
        for q in all_data:
            c = q.get("category")
            by_cat.setdefault(c, []).append(q)
        selected_questions = []
        for c in ["single_hop", "hierarchy", "cross_regulation", "exception"]:
            selected_questions.extend(by_cat.get(c, [])[:args.samples_per_cat])
    elif args.all:
        selected_questions = all_data
    elif args.limit:
        selected_questions = all_data[:args.limit]
    else:
        # Default: Chon mau can bang 25 cau moi nhom (tong 100 cau) de kiem tra nhanh
        by_cat = {}
        for q in all_data:
            c = q.get("category")
            by_cat.setdefault(c, []).append(q)
        selected_questions = []
        for c in ["single_hop", "hierarchy", "cross_regulation", "exception"]:
            selected_questions.extend(by_cat.get(c, [])[:25])
        print(f"-> Che do mac dinh: Chon mau can bang 25 cau x 4 nhom = {len(selected_questions)} cau.")

    run_benchmark(selected_questions, mode=args.mode)

