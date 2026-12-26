"""
eval_reasoning_4types.py
=======================
Đánh giá RAG (Vector Search) và Regulation Graph trên 4 dạng câu hỏi suy luận
trong `reasoning_questions_4types.json`:
  1. multi_step_reasoning
  2. exception_override
  3. cross_regulation_synthesis
  4. scenario_compliance

Tính toán theo từng dạng câu hỏi:
  - Token (đếm theo characters): avg_context_chars, est_avg_tokens (chars / 4)
  - Thời gian (Latency): avg_latency_ms, p95_latency_ms
  - Độ chính xác (Accuracy): Recall@5, Recall@10, MRR, Exception Coverage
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

QUESTIONS_FILE = os.path.join(config.PROJECT_DIR, "reasoning_questions_4types.json")
OUTPUT_FILE = os.path.join(config.PROJECT_DIR, "comparison_reasoning_4types.json")
CATEGORIES = [
    "multi_step_reasoning",
    "exception_override",
    "cross_regulation_synthesis",
    "scenario_compliance",
]


def load_vector_index():
    emb_path = config.EMBEDDINGS_NPY
    meta_path = config.METADATA_JSON
    if not os.path.exists(emb_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing embeddings or metadata: {emb_path}, {meta_path}")
    embeddings = np.load(emb_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return embeddings, metadata


def vector_search(query_emb, embeddings, metadata, top_k=10):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    norm_emb = embeddings / norms
    q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
    scores = np.dot(norm_emb, q_norm)
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_idx:
        item = metadata[idx]
        results.append({
            "node_id": item.get("node_id") or item.get("id"),
            "score": float(scores[idx]),
            "text": item.get("full_content_to_embed") or item.get("text") or item.get("content") or "",
        })
    return results


def compute_metrics(retrieved_ids, expected_nodes, expected_exceptions):
    expected_set = set(expected_nodes)
    r5 = 1.0 if any(nid in expected_set for nid in retrieved_ids[:5]) else 0.0
    r10 = 1.0 if any(nid in expected_set for nid in retrieved_ids[:10]) else 0.0
    mrr = 0.0
    for rank, nid in enumerate(retrieved_ids, start=1):
        if nid in expected_set:
            mrr = 1.0 / rank
            break
    exc_cov = None
    if expected_exceptions:
        exc_set = set(expected_exceptions)
        exc_cov = sum(1 for e in exc_set if e in retrieved_ids[:10]) / len(exc_set)
    return r5, r10, mrr, exc_cov


def summarize(records):
    if not records:
        return {}
    latencies = [r["latency_ms"] for r in records]
    chars = [r["context_chars"] for r in records]
    exc_vals = [r["exc_cov"] for r in records if r["exc_cov"] is not None]
    avg_chars = float(np.mean(chars))
    return {
        "recall_at_5_pct": round(float(np.mean([r["r5"] for r in records])) * 100, 2),
        "recall_at_10_pct": round(float(np.mean([r["r10"] for r in records])) * 100, 2),
        "mrr": round(float(np.mean([r["mrr"] for r in records])), 4),
        "exception_coverage_pct": round(float(np.mean(exc_vals)) * 100, 2) if exc_vals else None,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_context_chars": round(avg_chars, 1),
        "est_avg_tokens": round(avg_chars / 4.0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG vs Regulation Graph on 4 reasoning question types")
    parser.add_argument("--questions", default=QUESTIONS_FILE)
    parser.add_argument("--output", default=OUTPUT_FILE)
    parser.add_argument("--top-m", type=int, default=25)
    parser.add_argument("--max-hops", type=int, default=4)
    parser.add_argument("--budget", type=int, default=10)
    args = parser.parse_args()

    with open(args.questions, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print(f"Loaded {len(questions)} questions. Loading model & indexes...")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    embeddings, metadata = load_vector_index()
    retriever = GraphRetrieverV2()

    by_cat = {c: {"vector": [], "graph": []} for c in CATEGORIES}

    for q in questions:
        cat = q["category"]
        if cat not in by_cat:
            by_cat[cat] = {"vector": [], "graph": []}
        q_text = q["question"]
        exp_nodes = q.get("expected_nodes", [])
        exp_exc = q.get("expected_exceptions", [])

        t0 = time.perf_counter()
        q_emb = model.encode(q_text)
        vec_res = vector_search(q_emb, embeddings, metadata, top_k=10)
        vec_ms = (time.perf_counter() - t0) * 1000
        vec_ids = [r["node_id"] for r in vec_res]
        vec_chars = sum(len(r["text"]) for r in vec_res)
        r5, r10, mrr, exc = compute_metrics(vec_ids, exp_nodes, exp_exc)
        by_cat[cat]["vector"].append({
            "r5": r5, "r10": r10, "mrr": mrr, "exc_cov": exc,
            "latency_ms": vec_ms, "context_chars": vec_chars,
        })

        t1 = time.perf_counter()
        graph_res = retriever.retrieve(q_text, top_m=args.top_m, max_hops=args.max_hops, context_budget=args.budget)
        graph_ms = (time.perf_counter() - t1) * 1000
        if isinstance(graph_res, dict):
            nodes = graph_res.get("selected_nodes") or graph_res.get("nodes") or []
            graph_ids = [n.get("node_id") or n.get("id") for n in nodes]
            graph_chars = sum(
                len(str(n.get("full_content_to_embed") or n.get("content") or n.get("text") or n.get("noi_dung") or ""))
                for n in nodes
            )
        else:
            graph_ids = [n.get("node_id") or n.get("id") for n in graph_res]
            graph_chars = sum(
                len(str(n.get("full_content_to_embed") or n.get("content") or n.get("text") or n.get("noi_dung") or ""))
                for n in graph_res
            )
        r5, r10, mrr, exc = compute_metrics(graph_ids, exp_nodes, exp_exc)
        by_cat[cat]["graph"].append({
            "r5": r5, "r10": r10, "mrr": mrr, "exc_cov": exc,
            "latency_ms": graph_ms, "context_chars": graph_chars,
        })

    report = {"summary_by_category": {}}
    print("\n=== RESULTS BY REASONING CATEGORY ===")
    for cat, data in by_cat.items():
        if not data["vector"]:
            continue
        v_sum = summarize(data["vector"])
        g_sum = summarize(data["graph"])
        report["summary_by_category"][cat] = {
            "count": len(data["vector"]),
            "vector": v_sum,
            "graph": g_sum,
        }
        print(f"\n[{cat}] (n={len(data['vector'])})")
        print(f"  RAG   | R@5: {v_sum['recall_at_5_pct']}% | R@10: {v_sum['recall_at_10_pct']}% | MRR: {v_sum['mrr']} | Time: {v_sum['avg_latency_ms']}ms | Chars: {v_sum['avg_context_chars']} (~{v_sum['est_avg_tokens']} tok)")
        print(f"  Graph | R@5: {g_sum['recall_at_5_pct']}% | R@10: {g_sum['recall_at_10_pct']}% | MRR: {g_sum['mrr']} | Time: {g_sum['avg_latency_ms']}ms | Chars: {g_sum['avg_context_chars']} (~{g_sum['est_avg_tokens']} tok)")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()
