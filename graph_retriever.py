"""
graph_retriever.py
==================
Bộ máy truy xuất lai (Hybrid Graph Retrieval Engine) kết hợp Vector Search
và Graph Traversal trên Neo4j cho quy chuẩn FIA F1.

Các thành phần chính:
1. Seed Node Retrieval: Vector search trên embeddings_multilingual.npy (Top-K)
2. Ancestor Context: Truy vết cây phân cấp (THUOC_DIEU, THUOC_MUC, ...)
3. Multi-hop Logic Expansion: Mở rộng 1-2 bước nhảy qua cạnh logic (NGOAI_LE, BAT_CHAP, PHU_THUOC...)
4. Exception-First Rule: Luôn đảm bảo không bỏ sót các điều khoản ngoại lệ/bất chấp
5. Hybrid Reranking: Chấm điểm kết hợp Vector Similarity + Graph Path Score
"""

import os
import sys
import time
import json
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config
from neo4j import GraphDatabase


class GraphRetriever:
    """
    Bộ truy cứu đồ thị tri thức quy chuẩn FIA F1.
    """

    def __init__(self, driver=None):
        # 1. Kết nối Neo4j
        if driver is not None:
            self.driver = driver
        else:
            self.driver = GraphDatabase.driver(
                config.NEO4J_URI,
                auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
            )

        # 2. Lazy load dữ liệu vector
        self._embeddings = None
        self._metadata = None
        self._id_to_idx = {}
        self._model = None
        self._last_query_vec = None

    # ─────────────────────────────────────────────────────────────────────────
    # Vector Index Loading
    # ─────────────────────────────────────────────────────────────────────────

    def _ensure_vector_resources(self):
        """Tải ma trận embeddings và metadata khi cần."""
        if self._embeddings is None:
            if not os.path.exists(config.EMBEDDINGS_NPY) or not os.path.exists(config.METADATA_JSON):
                raise FileNotFoundError(
                    f"Không tìm thấy file embeddings ({config.EMBEDDINGS_NPY}) "
                    f"hoặc metadata ({config.METADATA_JSON})."
                )
            self._embeddings = np.load(config.EMBEDDINGS_NPY)
            with open(config.METADATA_JSON, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

            # Map node_id -> row index trong embeddings matrix
            for idx, item in enumerate(self._metadata):
                nid = item.get("id")
                if nid:
                    self._id_to_idx[nid] = idx

        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            self._model.max_seq_length = config.MAX_SEQ_LENGTH

    # ─────────────────────────────────────────────────────────────────────────
    # Bước 1: Vector Search tìm Seed Nodes
    # ─────────────────────────────────────────────────────────────────────────

    def find_seed_nodes(self, query: str, top_k: int = config.TOP_K_SEED):
        """
        Dùng sentence-transformers encode câu hỏi và tính Cosine Similarity.
        Trả về danh sách (node_id, similarity_score, metadata_dict).
        """
        self._ensure_vector_resources()

        # Encode query (L2-normalized)
        q_vec = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        self._last_query_vec = q_vec  # Lưu để dùng cho reranking

        # Dot product = Cosine Similarity vì vectors đã normalize
        scores = np.dot(self._embeddings, q_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]

        seeds = []
        for rank, idx in enumerate(top_indices, 1):
            meta = self._metadata[idx]
            seeds.append({
                "rank": rank,
                "node_id": meta["id"],
                "similarity": float(scores[idx]),
                "breadcrumb": meta.get("breadcrumb_str", ""),
                "tieu_de": meta.get("tieu_de", ""),
                "full_text": meta.get("full_content_to_embed", ""),
            })

        return seeds

    # ─────────────────────────────────────────────────────────────────────────
    # Bước 2: Ancestor Context Traversal (Ngữ cảnh cha/ông)
    # ─────────────────────────────────────────────────────────────────────────

    def get_ancestor_hierarchy(self, session, node_id: str):
        """
        Truy ngược cây phân cấp để lấy chuỗi đường dẫn hoàn chỉnh.
        Ví dụ: Section B > Điều B1 > Mục B1.1 > Khoản B1.1.1
        """
        cypher = """
            MATCH path = (child:Regulation {node_id: $nid})-[:THUOC_KHOAN|THUOC_MUC|THUOC_DIEU|THUOC_SECTION|THUOC_PHU_LUC|THUOC_MUC_PHU_LUC|THUOC_KHOAN_PHU_LUC|THUOC_DIEU_NHO|THUOC_DIEU_NHO_PHU_LUC|THUOC_MUC_NHO|THUOC_MUC_NHO_PHU_LUC|THUOC_KHOAN_NHO_PHU_LUC*1..6]->(ancestor)
            WITH path, length(path) AS len
            ORDER BY len DESC
            LIMIT 1
            RETURN [n in nodes(path) | {
                node_id: n.node_id,
                ma: coalesce(n.ma, n.node_id),
                loai: coalesce(n.loai, ''),
                tieu_de: coalesce(n.tieu_de, '')
            }] AS chain
        """
        result = session.run(cypher, nid=node_id).single()
        if result and result["chain"]:
            chain = result["chain"]
            # Đảo ngược để từ gốc Section -> Lá
            chain_rev = list(reversed(chain))
            breadcrumb = " > ".join(
                f"{c['ma']}" + (f" ({c['tieu_de']})" if c['tieu_de'] else "")
                for c in chain_rev
            )
            return {"chain": chain_rev, "breadcrumb": breadcrumb}
        return {"chain": [], "breadcrumb": ""}

    # ─────────────────────────────────────────────────────────────────────────
    # Bước 3: Multi-hop Logic Expansion (Mở rộng đồ thị con)
    # ─────────────────────────────────────────────────────────────────────────

    def expand_logic_subgraph(self, session, seed_ids: list, max_hops: int = config.MAX_HOPS):
        """
        Mở rộng từ danh sách seed_ids qua các cạnh logic:
        - Hop 1: tất cả các quan hệ logic (NGOAI_LE, BAT_CHAP, PHU_THUOC, TUAN_THU, THAM_CHIEU...)
        - Hop 2: mở rộng tiếp các cạnh logic quan trọng (NGOAI_LE, BAT_CHAP, PHU_THUOC)
        """
        logic_edge_types = list(config.LOGIC_EDGE_TYPES)

        # Cypher query mở rộng đa bước nhảy
        cypher = """
            MATCH (seed:Regulation)
            WHERE seed.node_id IN $seed_ids

            // Hop 1: Cạnh logic trực tiếp
            OPTIONAL MATCH (seed)-[r1]-(hop1:Regulation)
            WHERE type(r1) IN $logic_types

            // Hop 2: Cạnh logic cấp 2 (ưu tiên NGOAI_LE, BAT_CHAP, PHU_THUOC)
            OPTIONAL MATCH (hop1)-[r2]-(hop2:Regulation)
            WHERE type(r2) IN ['NGOAI_LE', 'BAT_CHAP', 'PHU_THUOC']
              AND hop2.node_id <> seed.node_id

            RETURN seed.node_id AS seed_id,
                   // R1 info
                   type(r1) AS r1_type,
                   startNode(r1).node_id AS r1_start,
                   endNode(r1).node_id   AS r1_end,
                   properties(r1)        AS r1_props,
                   hop1 {.*}             AS hop1_node,
                   // R2 info
                   type(r2) AS r2_type,
                   startNode(r2).node_id AS r2_start,
                   endNode(r2).node_id   AS r2_end,
                   properties(r2)        AS r2_props,
                   hop2 {.*}             AS hop2_node
        """

        records = list(session.run(cypher, seed_ids=seed_ids, logic_types=logic_edge_types))

        discovered_nodes = {}  # node_id -> node_dict
        discovered_edges = []  # list of edge_dict
        edge_keys = set()

        for rec in records:
            # 1. Xử lý Hop 1
            h1 = rec.get("hop1_node")
            r1_type = rec.get("r1_type")
            if h1 and h1.get("node_id") and r1_type:
                h1_id = h1["node_id"]
                if h1_id not in discovered_nodes:
                    discovered_nodes[h1_id] = {
                        "node_id": h1_id,
                        "node_data": h1,
                        "hop": 1,
                        "primary_rel": r1_type,
                        "reached_from": rec["seed_id"],
                    }

                edge_key = (rec["r1_start"], r1_type, rec["r1_end"])
                if edge_key not in edge_keys:
                    edge_keys.add(edge_key)
                    discovered_edges.append({
                        "start": rec["r1_start"],
                        "type": r1_type,
                        "end": rec["r1_end"],
                        "props": rec.get("r1_props") or {},
                        "hop": 1,
                    })

            # 2. Xử lý Hop 2
            h2 = rec.get("hop2_node")
            r2_type = rec.get("r2_type")
            if h2 and h2.get("node_id") and r2_type:
                h2_id = h2["node_id"]
                if h2_id not in discovered_nodes:
                    discovered_nodes[h2_id] = {
                        "node_id": h2_id,
                        "node_data": h2,
                        "hop": 2,
                        "primary_rel": r2_type,
                        "reached_from": h1_id if h1 else rec["seed_id"],
                    }

                edge_key = (rec["r2_start"], r2_type, rec["r2_end"])
                if edge_key not in edge_keys:
                    edge_keys.add(edge_key)
                    discovered_edges.append({
                        "start": rec["r2_start"],
                        "type": r2_type,
                        "end": rec["r2_end"],
                        "props": rec.get("r2_props") or {},
                        "hop": 2,
                    })

        return discovered_nodes, discovered_edges

    # ─────────────────────────────────────────────────────────────────────────
    # Bước 4: Exception Detection & Hybrid Reranking
    # ─────────────────────────────────────────────────────────────────────────

    def rerank_and_filter(
        self,
        seeds: list,
        expanded_nodes: dict,
        expanded_edges: list,
        session,
        alpha: float = 0.8,
        context_budget: int = config.CONTEXT_BUDGET,
    ):
        """
        Chấm điểm tổng hợp: Score = alpha * VectorSim + (1 - alpha) * GraphPathScore.
        Áp dụng Exception-First: Tất cả các quan hệ NGOAI_LE / BAT_CHAP luôn được giữ lại.
        """
        # Map seed_id -> similarity
        seed_sim_map = {s["node_id"]: s["similarity"] for s in seeds}

        # Thu thập các exceptions rõ ràng
        exceptions = []
        exception_node_ids = set()

        for edge in expanded_edges:
            etype = edge["type"]
            if etype in ("NGOAI_LE", "BAT_CHAP"):
                props = edge.get("props") or {}
                src_id = edge["start"]
                tgt_id = edge["end"]
                exception_node_ids.add(src_id)
                exception_node_ids.add(tgt_id)

                exceptions.append({
                    "edge_type": etype,
                    "source_id": src_id,
                    "target_id": tgt_id,
                    "cum_phap_ly": props.get("cum_phap_ly", ""),
                    "trich": props.get("trich", ""),
                    "mo_ta": props.get("mo_ta", ""),
                })

        # Lấy đầy đủ thông tin nodes của seeds từ Neo4j nếu chưa có
        all_candidate_ids = set(seed_sim_map.keys()) | set(expanded_nodes.keys()) | exception_node_ids
        nodes_detail = {}

        # Trước hết lấy từ expanded_nodes
        for nid, data in expanded_nodes.items():
            nodes_detail[nid] = data["node_data"]

        # Các nodes còn thiếu (thường là seeds) -> query từ Neo4j
        missing_ids = [nid for nid in all_candidate_ids if nid not in nodes_detail]
        if missing_ids:
            cypher = """
                MATCH (n:Regulation) WHERE n.node_id IN $ids
                RETURN n {.*} AS node
            """
            for row in session.run(cypher, ids=missing_ids):
                node = row["node"]
                nodes_detail[node["node_id"]] = node

        # Tính điểm cho từng candidate node
        scored_candidates = []

        for nid in all_candidate_ids:
            ndata = nodes_detail.get(nid, {})
            is_seed = nid in seed_sim_map
            is_exception = nid in exception_node_ids

            # Vector similarity (nếu không phải seed, tính tương đối hoặc thừa kế từ seed dẫn xuất)
            if is_seed:
                vec_sim = seed_sim_map[nid]
            else:
                # Tính cosine similarity thực tế thay vì decay approximation
                idx = self._id_to_idx.get(nid)
                if idx is not None and self._last_query_vec is not None:
                    vec_sim = float(np.dot(self._embeddings[idx], self._last_query_vec))
                else:
                    # Fallback: decay-based approximation
                    reached_info = expanded_nodes.get(nid, {})
                    hop = reached_info.get("hop", 1)
                    parent_seed = reached_info.get("reached_from")
                    parent_sim = seed_sim_map.get(parent_seed, 0.4)
                    vec_sim = parent_sim * (config.HOP_DECAY ** hop)

            # Graph path score
            edge_scores = []
            relevant_edges = [
                e for e in expanded_edges
                if e["start"] == nid or e["end"] == nid
            ]
            for e in relevant_edges:
                w = config.EDGE_WEIGHTS.get(e["type"], 0.4)
                decay = config.HOP_DECAY ** (e.get("hop", 1) - 1)
                edge_scores.append(w * decay)

            graph_score = max(edge_scores) if edge_scores else 0.0

            # Điểm tổng hợp
            combined_score = (alpha * vec_sim) + ((1.0 - alpha) * graph_score)

            # Ưu đãi điểm đặc biệt nếu là ngoại lệ
            if is_exception:
                combined_score += 0.25

            scored_candidates.append({
                "node_id": nid,
                "score": combined_score,
                "vec_sim": vec_sim,
                "graph_score": graph_score,
                "is_seed": is_seed,
                "is_exception": is_exception,
                "node_data": ndata,
            })

        # Chiến lược Seed-First: Bảo toàn thứ tự vector rank của seed nodes
        # để MRR của Hybrid KHÔNG thấp hơn Vector Search baseline.

        # 1. Seeds: giữ nguyên thứ tự vector similarity (ưu tiên cao nhất)
        seed_candidates = [c for c in scored_candidates if c["is_seed"]]
        seed_candidates.sort(key=lambda x: x["vec_sim"], reverse=True)
        seed_ids = set(c["node_id"] for c in seed_candidates)

        # 2. Exception nodes (chỉ chọn nếu không phải seed)
        exception_candidates = [
            c for c in scored_candidates
            if c["is_exception"] and c["node_id"] not in seed_ids
        ]
        exception_candidates.sort(key=lambda x: x["score"], reverse=True)
        exception_ids = set(c["node_id"] for c in exception_candidates)

        # 3. Graph-expanded nodes còn lại, sắp xếp theo combined score
        remaining_candidates = [
            c for c in scored_candidates
            if c["node_id"] not in seed_ids and c["node_id"] not in exception_ids
        ]
        remaining_candidates.sort(key=lambda x: x["score"], reverse=True)

        # Giới hạn tối đa 2 node Định Nghĩa để không làm loãng quy định chính
        filtered_remaining = []
        dn_count = sum(1 for c in seed_candidates + exception_candidates if c["node_data"].get("loai") == "DinhNghia")
        for c in remaining_candidates:
            if c["node_data"].get("loai") == "DinhNghia":
                if dn_count >= 2:
                    continue
                dn_count += 1
            filtered_remaining.append(c)

        # Gộp theo thứ tự ưu tiên: Seeds → Exceptions → Graph Neighbors
        # KHÔNG sắp xếp lại - giữ nguyên thứ tự seed-first để bảo toàn MRR
        selected = seed_candidates + exception_candidates + filtered_remaining
        selected = selected[:context_budget]

        return selected, exceptions

    # ─────────────────────────────────────────────────────────────────────────
    # Pipeline chính: retrieve()
    # ─────────────────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k_seed: int = config.TOP_K_SEED,
        max_hops: int = config.MAX_HOPS,
        context_budget: int = config.CONTEXT_BUDGET,
        alpha: float = 0.8,
    ):
        """
        Thực hiện toàn bộ quy trình Hybrid Retrieval:
        1. Vector search -> seeds
        2. Neo4j Traversal -> logic expansion + ancestors
        3. Exception detection
        4. Reranking -> top relevant nodes
        """
        t0 = time.time()

        # 1. Tìm Seed Nodes
        seeds = self.find_seed_nodes(query, top_k=top_k_seed)
        seed_ids = [s["node_id"] for s in seeds]

        with self.driver.session() as session:
            # 2. Lấy phân cấp cho từng seed
            for s in seeds:
                anc = self.get_ancestor_hierarchy(session, s["node_id"])
                s["hierarchy_breadcrumb"] = anc["breadcrumb"]
                s["hierarchy_chain"] = anc["chain"]

            # 3. Mở rộng đồ thị qua quan hệ logic
            expanded_nodes, expanded_edges = self.expand_logic_subgraph(
                session, seed_ids, max_hops=max_hops
            )

            # 4. Reranking & Bắt ngoại lệ
            selected_nodes, exceptions = self.rerank_and_filter(
                seeds=seeds,
                expanded_nodes=expanded_nodes,
                expanded_edges=expanded_edges,
                session=session,
                alpha=alpha,
                context_budget=context_budget,
            )

            # 5. Bổ sung thông tin phân cấp cho các selected nodes
            for item in selected_nodes:
                nid = item["node_id"]
                anc = self.get_ancestor_hierarchy(session, nid)
                item["breadcrumb"] = anc["breadcrumb"]

        t_total = time.time() - t0

        return {
            "query": query,
            "seed_nodes": seeds,
            "selected_nodes": selected_nodes,
            "exceptions": exceptions,
            "edges": expanded_edges,
            "stats": {
                "num_seeds": len(seeds),
                "num_expanded_nodes": len(expanded_nodes),
                "num_expanded_edges": len(expanded_edges),
                "num_exceptions": len(exceptions),
                "num_selected": len(selected_nodes),
                "execution_time_seconds": round(t_total, 3),
            },
        }

    def close(self):
        """Đóng kết nối Neo4j driver."""
        if self.driver:
            self.driver.close()


# ─────────────────────────────────────────────────────────────────────────────
# CLI Test Demo
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_q = sys.argv[1] if len(sys.argv) > 1 else "When does a Competition commence?"

    print("=" * 70)
    print("  GRAPH RETRIEVER TEST")
    print(f"  Query: \"{test_q}\"")
    print("=" * 70)

    retriever = GraphRetriever()
    try:
        res = retriever.retrieve(test_q, top_k_seed=3, context_budget=10)

        print(f"\nThoi gian thuc thi: {res['stats']['execution_time_seconds']}s")
        print(f"- So Seed nodes tu Vector Search: {res['stats']['num_seeds']}")
        print(f"- So Nodes mo rong qua Neo4j:    {res['stats']['num_expanded_nodes']}")
        print(f"- So Canh mo rong qua Neo4j:     {res['stats']['num_expanded_edges']}")
        print(f"- So Ngoai le phat hien:         {res['stats']['num_exceptions']}")
        print(f"- So Nodes chon vao context:     {res['stats']['num_selected']}")

        print("\n" + "-" * 70)
        print("DANH SACH SEED NODES (VECTOR SEARCH):")
        for s in res["seed_nodes"]:
            print(f"  [{s['rank']}] Sim: {s['similarity']:.4f} | ID: {s['node_id']}")
            print(f"      Vi tri: {s.get('hierarchy_breadcrumb') or s.get('breadcrumb')}")

        if res["exceptions"]:
            print("\n" + "-" * 70)
            print("[NGOAI LE] CAC NGOAI LE DA PHAT HIEN (EXCEPTION-FIRST):")
            for ex in res["exceptions"]:
                print(f"  - [{ex['edge_type']}] {ex['source_id']} -> {ex['target_id']}")
                if ex.get("cum_phap_ly"):
                    print(f"    Cum tu: \"{ex['cum_phap_ly']}\"")
                if ex.get("trich"):
                    trich_c = " ".join(ex['trich'].replace("\r", " ").replace("\n", " ").split())
                    print(f"    Trich dan: {trich_c[:100]}...")

        print("\n" + "-" * 70)
        print("DANH SACH NODES DA CHON VAO CONTEXT (RERANKED):")
        for i, node in enumerate(res["selected_nodes"], 1):
            flag = " [SEED]" if node["is_seed"] else ""
            if node["is_exception"]:
                flag += " [NGOAI LE]"
            nd = node["node_data"]
            ma = nd.get("ma") or node["node_id"]
            print(f"  {i:>2}. Score: {node['score']:.4f}{flag} | {ma}")
            if node.get("breadcrumb"):
                b_c = " ".join(node['breadcrumb'].replace("\r", " ").replace("\n", " ").split())
                print(f"      Phan cap: {b_c}")
            raw_t = (nd.get("text") or "")
            clean_t = " ".join(raw_t.replace("\r", " ").replace("\n", " ").split())
            if clean_t:
                print(f"      Noi dung: {clean_t[:120]}...")

    finally:
        retriever.close()
