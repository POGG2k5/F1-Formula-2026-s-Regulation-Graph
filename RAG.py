"""
search_regulations.py
  1. hybrid (mac dinh): Vector Search + Neo4j Graph Traversal + Exception-First Reranking
  2. vector: Vector Search thuan tuy (Cosine Similarity)
  3. compare: So sanh doi chieu truc tiep giua Vector Search va Graph Reasoning
"""

import os
import sys
import json
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config


def search_vector(query: str, top_k: int = 5):
    """Tim kiem bang Vector Search thuan tuy (Baseline)."""
    if not os.path.exists(config.EMBEDDINGS_NPY) or not os.path.exists(config.METADATA_JSON):
        print("Loi: Khong tim thay embeddings_multilingual.npy hoac metadata_multilingual.json.")
        return []

    from sentence_transformers import SentenceTransformer

    embeddings = np.load(config.EMBEDDINGS_NPY)
    with open(config.METADATA_JSON, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    model.max_seq_length = config.MAX_SEQ_LENGTH
    query_vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]

    scores = np.dot(embeddings, query_vec)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    print("\n" + "=" * 75)
    print("  [VECTOR SEARCH THUAN TUY - BASELINE]")
    print(f"  Query: \"{query}\"")
    print(f"  Top {top_k} ket qua co do tuong dong ngu nghia cao nhat:")
    print("=" * 75)

    for rank, idx in enumerate(top_indices, 1):
        item = metadata[idx]
        score = float(scores[idx])
        results.append({"rank": rank, "score": score, "item": item})

        bcrumb = " ".join(item.get('breadcrumb_str', '').replace("\r", " ").replace("\n", " ").split())
        print(f"\n[{rank}] Similarity: {score:.4f} | ID: {item['id']}")
        print(f"    Phan cap  : {bcrumb}")
        if item.get("tieu_de"):
            print(f"    Tieu de   : {item['tieu_de']}")

        full_text = item.get("full_content_to_embed", "")
        lines = full_text.split("\n")
        detail_lines = [l for l in lines if not l.startswith("Location:") and not l.startswith("Title:")]
        if detail_lines:
            print("    Noi dung:")
            for l in detail_lines[:3]:
                clean_l = " ".join(l.replace("\r", " ").replace("\n", " ").split())
                if clean_l:
                    print(f"      {clean_l[:120]}")
        else:
            print("    Noi dung: (Node phan cap / chi co tieu de)")

    return results


def search_hybrid(query: str, top_k_seed: int = 5, context_budget: int = 8):
    """Tim kiem ket hop Vector Search + Neo4j Graph Traversal + Exception Reranking."""
    from graph_retriever import GraphRetriever
    from context_builder import GraphContextBuilder

    retriever = GraphRetriever()
    try:
        retrieval_res = retriever.retrieve(
            query,
            top_k_seed=top_k_seed,
            context_budget=context_budget,
        )
        formatted_context = GraphContextBuilder.build_structured_context(
            retrieval_res, max_nodes=context_budget
        )
        print("\n" + formatted_context)
        return retrieval_res
    finally:
        retriever.close()


def search_compare(query: str, top_k: int = 5):
    """So sanh truc tiep ket qua giua Vector-only va Hybrid Graph Reasoning."""
    print("\n" + "=" * 75)
    print("  SO SANH DOI CHUNG: VECTOR SEARCH THUAN vs. HYBRID GRAPH REASONING")
    print("=" * 75)

    # 1. Chay Vector Search
    vec_results = search_vector(query, top_k=top_k)

    # 2. Chay Hybrid Graph Search
    hybrid_res = search_hybrid(query, top_k_seed=top_k, context_budget=top_k)

    # 3. Phan tich khac biet
    print("\n" + "=" * 75)
    print("  TONG KET SO SANH GIUA 2 PHUONG PHAP:")
    print("=" * 75)

    vec_ids = set(r["item"]["id"] for r in vec_results)
    hybrid_selected = hybrid_res.get("selected_nodes", [])
    hybrid_ids = set(n["node_id"] for n in hybrid_selected)
    exceptions = hybrid_res.get("exceptions", [])

    print(f"- So node Vector Search tim thay:     {len(vec_ids)}")
    print(f"- So node Graph Reasoning dua vao:    {len(hybrid_ids)}")
    print(f"- So ngoai le (Exceptions) bat duoc:  {len(exceptions)}")

    if exceptions:
        print("\n[NGOAI LE] CAC DIEU KHOAN NGOAI LE MA CHI GRAPH REASONING MOI PHAT HIEN:")
        for ex in exceptions:
            trich_clean = " ".join((ex.get("trich") or "").replace("\r", " ").replace("\n", " ").split())
            print(f"  + [{ex['edge_type']}] {ex['source_id']} -> {ex['target_id']}")
            if trich_clean:
                print(f"    Trich: \"{trich_clean[:110]}...\"")
    else:
        print("\n- Cau hoi nay khong chua dieu khoan ngoai le loai tru.")

    print("\n" + "=" * 75)


def main():
    parser = argparse.ArgumentParser(
        description="Truy cuu & Suy luan Quy chuan FIA F1 bang Knowledge Graph"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="When does a Competition commence?",
        help="Cau hoi can tra cuu (Tieng Anh hoac Tieng Viet)",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "compare"],
        default="hybrid",
        help="Che do tim kiem: 'hybrid' (mac dinh), 'vector' (thuan), 'compare' (so sanh)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="So luong ket qua lay mau (mac dinh: 5)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Tao file HTML va mo trinh duyet truc quan hoa do thi suy luan",
    )

    args = parser.parse_args()

    res = None
    if args.mode == "vector":
        search_vector(args.query, top_k=args.top_k)
    elif args.mode == "compare":
        search_compare(args.query, top_k=args.top_k)
    else:
        res = search_hybrid(args.query, top_k_seed=args.top_k)

    if args.visualize and res is not None:
        from visualize_reasoning import generate_reasoning_html
        import webbrowser
        html_file = generate_reasoning_html(res)
        abs_p = os.path.abspath(html_file)
        print(f"\n[TRUC QUAN HOA] Da tao file: {abs_p}")
        webbrowser.open(f"file:///{abs_p}")



if __name__ == "__main__":
    main()
