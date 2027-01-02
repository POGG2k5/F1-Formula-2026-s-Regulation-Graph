"""
graph_retriever_v2.py
=====================
Bộ máy truy xuất và suy luận đa tầng mới (V2) kết hợp:
1. Candidate Pooling (Mở rộng dải ứng viên ban đầu M=20~30)
2. Phân cụm mật độ DBSCAN (Density-Based Clustering trên Cosine Distance)
   - Tự động tách các chủ đề con độc lập (Sub-topics)
   - Lọc bỏ nhiễu / ngoại lai (Noise Filtering - label -1)
   - Xác định nút hạt nhân (Core Nodes) của từng cụm
3. Multi-Hop Adaptive Expansion (Mở rộng 3-4 bước nhảy có định hướng)
   - Intra-cluster Deep Walk: Đi sâu vào từng cụm qua các cạnh logic
   - Inter-cluster Bridging: Tìm đường đi ngắn nhất (shortestPath) bắc cầu giữa các cụm
   - Exception-First Rule: Bắt trọn 100% các điều khoản ngoại lệ NGOAI_LE / BAT_CHAP
4. Cluster-Balanced Reranking: Đảm bảo công bằng ngân sách context cho mọi chủ đề
5. Dual-Engine Resilience: Tự động chạy trên Neo4j (khi online) hoặc Fallback In-Memory Graph (NetworkX)
"""

import os
import sys
import time
import json
import numpy as np
from sklearn.cluster import DBSCAN
import networkx as nx

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config
from neo4j import GraphDatabase


class GraphRetrieverV2:
    """
    Bộ truy cứu đồ thị tri thức FIA F1 V2: DBSCAN + Adaptive Multi-hop Reasoning.
    """

    def __init__(self, driver=None):
        self.driver = None
        self._use_local_graph = False
        self._local_graph = None

        # 1. Thử kết nối Neo4j
        if driver is not None:
            self.driver = driver
        else:
            try:
                test_driver = GraphDatabase.driver(
                    config.NEO4J_URI,
                    auth=(config.NEO4J_USER, config.NEO4J_PASSWORD),
                    connection_timeout=3.0,
                )
                test_driver.verify_connectivity()
                self.driver = test_driver
            except Exception as e:
                # Nếu Neo4j Aura tạm nghỉ (paused) hoặc mất DNS, tự động chuyển sang đồ thị nội bộ NetworkX
                self._use_local_graph = True
                self.driver = None

        self._embeddings = None
        self._metadata = None
        self._id_to_idx = {}
        self._id_to_meta = {}
        self._model = None
        self._last_query_vec = None

        if self._use_local_graph:
            self._init_local_graph()

    def _init_local_graph(self):
        """Khởi tạo đồ thị NetworkX từ relationships_full.json khi Neo4j Aura offline."""
        rel_path = os.path.join(config.PROJECT_DIR, "dataset", "relationships_full.json")
        if not os.path.exists(rel_path):
            raise FileNotFoundError(f"Không tìm thấy file quan hệ đồ thị: {rel_path}")

        with open(rel_path, "r", encoding="utf-8") as f:
            data = json.load(f)["relations"]

        self._local_graph = nx.MultiDiGraph()
        for r in data:
            self._local_graph.add_edge(
                r["start"],
                r["end"],
                type=r["type"],
                cum_phap_ly=r.get("cum_phap_ly", ""),
                trich=r.get("trich", ""),
                mo_ta=r.get("mo_ta", ""),
                nhom=r.get("nhom", ""),
            )

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Vector Index & Resource Loading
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

            for idx, item in enumerate(self._metadata):
                nid = item.get("id")
                if nid:
                    self._id_to_idx[nid] = idx
                    self._id_to_meta[nid] = item

        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            self._model.max_seq_length = config.MAX_SEQ_LENGTH

    # ─────────────────────────────────────────────────────────────────────────
    # 2. Candidate Pooling (Lấy tập ứng viên rộng M=20~30)
    # ─────────────────────────────────────────────────────────────────────────

    def find_candidate_seeds(self, query: str, top_m: int = 25):
        self._ensure_vector_resources()

        q_vec = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        self._last_query_vec = q_vec

        scores = np.dot(self._embeddings, q_vec)
        top_indices = np.argsort(scores)[::-1][:top_m]

        candidates = []
        for rank, idx in enumerate(top_indices, 1):
            meta = self._metadata[idx]
            candidates.append({
                "rank": rank,
                "node_id": meta["id"],
                "similarity": float(scores[idx]),
                "breadcrumb": meta.get("breadcrumb_str", ""),
                "tieu_de": meta.get("tieu_de", ""),
                "full_text": meta.get("full_content_to_embed", ""),
                "embedding_idx": idx,
            })

        return candidates

    # ─────────────────────────────────────────────────────────────────────────
    # 3. DBSCAN Clustering trên không gian Vector Embeddings
    # ─────────────────────────────────────────────────────────────────────────

    def cluster_candidates_dbscan(
        self,
        candidates: list,
        eps: float = 0.12,
        min_samples: int = 2,
    ):
        if not candidates:
            return {}, []

        cand_vecs = np.array([self._embeddings[c["embedding_idx"]] for c in candidates])
        sim_mat = np.dot(cand_vecs, cand_vecs.T)
        dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)

        db = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
        labels = db.fit_predict(dist_mat)

        clusters = {}
        noise_nodes = []

        for idx, label in enumerate(labels):
            item = candidates[idx]
            item["cluster_id"] = int(label)

            if label == -1:
                noise_nodes.append(item)
            else:
                cid = int(label)
                if cid not in clusters:
                    clusters[cid] = []
                clusters[cid].append(item)

        if not clusters:
            clusters[0] = candidates[:5]
            noise_nodes = candidates[5:]
            for c in clusters[0]:
                c["cluster_id"] = 0

        cluster_info = {}
        for cid, nodes in clusters.items():
            nodes.sort(key=lambda x: x["similarity"], reverse=True)
            core_node = nodes[0]
            core_node["is_core"] = True
            for n in nodes[1:]:
                n["is_core"] = False

            cluster_info[cid] = {
                "cluster_id": cid,
                "core_node_id": core_node["node_id"],
                "core_title": core_node.get("tieu_de") or core_node["node_id"],
                "size": len(nodes),
                "nodes": nodes,
                "top_sim": core_node["similarity"],
            }

        return cluster_info, noise_nodes

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Ancestor Traversal
    # ─────────────────────────────────────────────────────────────────────────

    def get_ancestor_hierarchy(self, session, node_id: str):
        if self._use_local_graph:
            meta = self._id_to_meta.get(node_id, {})
            bcrumb = meta.get("breadcrumb_str", "")
            return {"chain": [], "breadcrumb": bcrumb}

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
        try:
            result = session.run(cypher, nid=node_id).single()
            if result and result["chain"]:
                chain = result["chain"]
                chain_rev = list(reversed(chain))
                breadcrumb = " > ".join(
                    f"{c['ma']}" + (f" ({c['tieu_de']})" if c['tieu_de'] else "")
                    for c in chain_rev
                )
                return {"chain": chain_rev, "breadcrumb": breadcrumb}
        except Exception:
            pass

        meta = self._id_to_meta.get(node_id, {})
        return {"chain": [], "breadcrumb": meta.get("breadcrumb_str", "")}

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Adaptive Multi-Hop Logic Expansion & Inter-Cluster Bridging
    # ─────────────────────────────────────────────────────────────────────────

    def expand_multihop_reasoning(
        self,
        session,
        cluster_info: dict,
        max_hops: int = 4,
    ):
        logic_edge_types = set(config.LOGIC_EDGE_TYPES)
        discovered_nodes = {}
        discovered_edges = []
        edge_keys = set()
        bridge_paths = []

        # Danh sách core seeds
        seed_ids = []
        for c in cluster_info.values():
            for n in c["nodes"][:2]:
                if n["node_id"] not in seed_ids:
                    seed_ids.append(n["node_id"])

        if self._use_local_graph:
            # -----------------------------------------------------------------
            # Local NetworkX Graph Traversal
            # -----------------------------------------------------------------
            G = self._local_graph

            # Phase A: BFS Multi-hop Expansion (up to 3 hops)
            for sid in seed_ids:
                if sid not in G:
                    continue

                curr_layer = {sid}
                for h in range(1, 4):
                    next_layer = set()
                    for u in curr_layer:
                        # Đi cả in_edges và out_edges
                        for v in list(G.successors(u)) + list(G.predecessors(u)):
                            edge_data_list = []
                            if G.has_edge(u, v):
                                for k, d in G.get_edge_data(u, v).items():
                                    edge_data_list.append((u, v, d))
                            if G.has_edge(v, u):
                                for k, d in G.get_edge_data(v, u).items():
                                    edge_data_list.append((v, u, d))
                        # Hop3
                            for s_node, t_node, d in edge_data_list:
                                rel_type = d.get("type")
                                if rel_type in logic_edge_types:
                                    if h == 3 and rel_type not in ("NGOAI_LE", "BAT_CHAP", "PHU_THUOC", "THAY_THE_BOI"):
                                        continue

                                    other = t_node if s_node == u else s_node
                                    if other not in discovered_nodes and other not in seed_ids:
                                        meta = self._id_to_meta.get(other, {})
                                        discovered_nodes[other] = {
                                            "node_id": other,
                                            "node_data": {
                                                "node_id": other,
                                                "ma": meta.get("ma", other),
                                                "loai": meta.get("loai", "Regulation"),
                                                "tieu_de": meta.get("tieu_de", ""),
                                                "text": meta.get("full_content_to_embed", ""),
                                            },
                                            "hop": h,
                                            "primary_rel": rel_type,
                                            "reached_from": u,
                                            "is_bridge": False,
                                        }
                                        next_layer.add(other)

                                    ek = (s_node, rel_type, t_node)
                                    if ek not in edge_keys:
                                        edge_keys.add(ek)
                                        discovered_edges.append({
                                            "start": s_node,
                                            "type": rel_type,
                                            "end": t_node,
                                            "props": d,
                                            "hop": h,
                                            "is_bridge": False,
                                        })
                    curr_layer = next_layer

            # Phase B: Inter-Cluster Bridging via Shortest Path (up to 4 hops)
            cluster_list = list(cluster_info.values())
            if len(cluster_list) >= 2:
                # Tạo sub-view chỉ gồm các cạnh logic
                logic_subgraph = nx.Graph()
                for u, v, k, d in G.edges(keys=True, data=True):
                    if d.get("type") in logic_edge_types:
                        logic_subgraph.add_edge(u, v, **d)

                for i in range(len(cluster_list)):
                    for j in range(i + 1, len(cluster_list)):
                        c_a = cluster_list[i]["core_node_id"]
                        c_b = cluster_list[j]["core_node_id"]

                        if c_a in logic_subgraph and c_b in logic_subgraph:
                            try:
                                path = nx.shortest_path(logic_subgraph, source=c_a, target=c_b)
                                if 1 < len(path) <= 5:  # tối đa 4 bước nhảy
                                    p_len = len(path) - 1
                                    bridge_paths.append({
                                        "from_cluster": cluster_list[i]["cluster_id"],
                                        "to_cluster": cluster_list[j]["cluster_id"],
                                        "from_node": c_a,
                                        "to_node": c_b,
                                        "length": p_len,
                                    })
                                    for idx_p, p_nid in enumerate(path):
                                        meta = self._id_to_meta.get(p_nid, {})
                                        if p_nid not in discovered_nodes:
                                            discovered_nodes[p_nid] = {
                                                "node_id": p_nid,
                                                "node_data": {
                                                    "node_id": p_nid,
                                                    "ma": meta.get("ma", p_nid),
                                                    "loai": meta.get("loai", "Regulation"),
                                                    "tieu_de": meta.get("tieu_de", ""),
                                                    "text": meta.get("full_content_to_embed", ""),
                                                },
                                                "hop": p_len,
                                                "primary_rel": "BRIDGE",
                                                "reached_from": c_a,
                                                "is_bridge": True,
                                            }
                                        else:
                                            discovered_nodes[p_nid]["is_bridge"] = True

                                        if idx_p < len(path) - 1:
                                            u_n = path[idx_p]
                                            v_n = path[idx_p + 1]
                                            e_dict = logic_subgraph.get_edge_data(u_n, v_n) or {}
                                            r_t = e_dict.get("type", "LIEN_KET")
                                            ek = (u_n, r_t, v_n)
                                            if ek not in edge_keys:
                                                edge_keys.add(ek)
                                                discovered_edges.append({
                                                    "start": u_n,
                                                    "type": r_t,
                                                    "end": v_n,
                                                    "props": e_dict,
                                                    "hop": p_len,
                                                    "is_bridge": True,
                                                })
                            except nx.NetworkXNoPath:
                                pass

        else:
            # -----------------------------------------------------------------
            # Neo4j Cypher Traversal
            # -----------------------------------------------------------------
            cypher_expansion = """
                MATCH (seed:Regulation)
                WHERE seed.node_id IN $seed_ids
                OPTIONAL MATCH (seed)-[r1]-(hop1:Regulation) WHERE type(r1) IN $logic_types
                OPTIONAL MATCH (hop1)-[r2]-(hop2:Regulation) WHERE type(r2) IN $logic_types AND hop2.node_id <> seed.node_id
                OPTIONAL MATCH (hop2)-[r3]-(hop3:Regulation)
                WHERE type(r3) IN ['NGOAI_LE', 'BAT_CHAP', 'PHU_THUOC', 'THAY_THE_BOI']
                  AND hop3.node_id <> hop1.node_id AND hop3.node_id <> seed.node_id
                RETURN seed.node_id AS seed_id,
                       type(r1) AS r1_type, startNode(r1).node_id AS r1_start, endNode(r1).node_id AS r1_end, properties(r1) AS r1_props, hop1 {.*} AS hop1_node,
                       type(r2) AS r2_type, startNode(r2).node_id AS r2_start, endNode(r2).node_id AS r2_end, properties(r2) AS r2_props, hop2 {.*} AS hop2_node,
                       type(r3) AS r3_type, startNode(r3).node_id AS r3_start, endNode(r3).node_id AS r3_end, properties(r3) AS r3_props, hop3 {.*} AS hop3_node
            """
            records = list(session.run(cypher_expansion, seed_ids=seed_ids, logic_types=list(logic_edge_types)))
            for rec in records:
                for h_idx in [1, 2, 3]:
                    h_node = rec.get(f"hop{h_idx}_node")
                    r_type = rec.get(f"r{h_idx}_type")
                    if h_node and h_node.get("node_id") and r_type:
                        hid = h_node["node_id"]
                        if hid not in discovered_nodes:
                            discovered_nodes[hid] = {
                                "node_id": hid,
                                "node_data": h_node,
                                "hop": h_idx,
                                "primary_rel": r_type,
                                "reached_from": rec["seed_id"],
                                "is_bridge": False,
                            }
                        ek = (rec[f"r{h_idx}_start"], r_type, rec[f"r{h_idx}_end"])
                        if ek not in edge_keys:
                            edge_keys.add(ek)
                            discovered_edges.append({
                                "start": rec[f"r{h_idx}_start"],
                                "type": r_type,
                                "end": rec[f"r{h_idx}_end"],
                                "props": rec.get(f"r{h_idx}_props") or {},
                                "hop": h_idx,
                                "is_bridge": False,
                            })

            cluster_list = list(cluster_info.values())
            if len(cluster_list) >= 2:
                cypher_bridge = """
                    MATCH (a:Regulation), (b:Regulation)
                    WHERE a.node_id = $cid_a AND b.node_id = $cid_b AND a <> b
                    MATCH path = shortestPath((a)-[:NGOAI_LE|BAT_CHAP|PHU_THUOC|TUAN_THU|THAM_CHIEU|THAY_THE_BOI|THEO_QUY_DINH*1..4]-(b))
                    RETURN [n in nodes(path) | n {.*}] AS path_nodes,
                           [r in relationships(path) | {
                               type: type(r),
                               start: startNode(r).node_id,
                               end: endNode(r).node_id,
                               props: properties(r)
                           }] AS path_edges,
                           length(path) AS path_len
                    ORDER BY path_len ASC
                    LIMIT 1
                """
                for i in range(len(cluster_list)):
                    for j in range(i + 1, len(cluster_list)):
                        c_a = cluster_list[i]["core_node_id"]
                        c_b = cluster_list[j]["core_node_id"]
                        b_res = session.run(cypher_bridge, cid_a=c_a, cid_b=c_b).single()
                        if b_res and b_res["path_nodes"]:
                            p_nodes = b_res["path_nodes"]
                            p_edges = b_res["path_edges"]
                            p_len = b_res["path_len"]
                            bridge_paths.append({
                                "from_cluster": cluster_list[i]["cluster_id"],
                                "to_cluster": cluster_list[j]["cluster_id"],
                                "from_node": c_a,
                                "to_node": c_b,
                                "length": p_len,
                            })
                            for pn in p_nodes:
                                nid = pn["node_id"]
                                if nid not in discovered_nodes:
                                    discovered_nodes[nid] = {
                                        "node_id": nid,
                                        "node_data": pn,
                                        "hop": p_len,
                                        "primary_rel": "BRIDGE",
                                        "reached_from": c_a,
                                        "is_bridge": True,
                                    }
                                else:
                                    discovered_nodes[nid]["is_bridge"] = True

                            for pe in p_edges:
                                ek = (pe["start"], pe["type"], pe["end"])
                                if ek not in edge_keys:
                                    edge_keys.add(ek)
                                    discovered_edges.append({
                                        "start": pe["start"],
                                        "type": pe["type"],
                                        "end": pe["end"],
                                        "props": pe.get("props") or {},
                                        "hop": p_len,
                                        "is_bridge": True,
                                    })

        return discovered_nodes, discovered_edges, bridge_paths

    # ─────────────────────────────────────────────────────────────────────────
    # 6. Exception Subtree Expansion
    # Sau khi phát hiện nút ngoại lệ (NGOAI_LE/BAT_CHAP), tự động kéo toàn bộ
    # nhánh con (subtree) của nó bất kể có nằm trong Top-25 seeds hay không.
    # Hướng: tìm mọi node x sao cho x --THUOC_*--> exception_node (con thuộc cha)
    # ─────────────────────────────────────────────────────────────────────────

    # Các loại cạnh phân cấp: hướng child -> parent
    HIERARCHY_TYPES = {
        "THUOC_KHOAN", "THUOC_MUC", "THUOC_DIEU", "THUOC_SECTION",
        "THUOC_PHU_LUC", "THUOC_MUC_PHU_LUC", "THUOC_KHOAN_PHU_LUC",
        "THUOC_DIEU_NHO", "THUOC_DIEU_NHO_PHU_LUC",
        "THUOC_MUC_NHO", "THUOC_MUC_NHO_PHU_LUC", "THUOC_KHOAN_NHO_PHU_LUC",
    }

    def expand_exception_subtree(
        self,
        session,
        exception_node_ids: set,
        discovered_nodes: dict,
        discovered_edges: list,
        edge_keys: set,
    ):
        """
        Với mỗi nút ngoại lệ (NGOAI_LE / BAT_CHAP), tìm toàn bộ nút con
        (subtree) của nó trong cây phân cấp — bất kể nút con có nằm trong
        Top-25 seeds ban đầu hay không.

        Cơ chế:
        - Trong đồ thị: child --THUOC_*--> parent
        - Để tìm con của 'exception_node', tìm tất cả predecessors của nó
          qua các cạnh HIERARCHY_TYPES (trong MultiDiGraph hướng child→parent,
          predecessors(parent) = các con trực tiếp của parent).
        - Duyệt BFS đệ quy để bắt toàn bộ subtree.

        Returns:
            subtree_nodes (dict): các node con tìm được, keyed by node_id
        """
        subtree_nodes = {}

        if self._use_local_graph:
            G = self._local_graph
            for exc_id in exception_node_ids:
                if exc_id not in G:
                    continue
                # BFS: tìm node x mà x --THUOC_*--> exc_id (và đệ quy xuống)
                queue = [exc_id]
                visited = {exc_id}
                while queue:
                    parent_id = queue.pop(0)
                    # predecessors trong MultiDiGraph = tất cả u mà u-->parent_id
                    for child_id in G.predecessors(parent_id):
                        if child_id in visited:
                            continue
                        # Kiểm tra cạnh child_id --> parent_id có phải THUOC_* không
                        edge_data_map = G.get_edge_data(child_id, parent_id) or {}
                        for _, d in edge_data_map.items():
                            rel_type = d.get("type", "")
                            if rel_type in self.HIERARCHY_TYPES:
                                visited.add(child_id)
                                queue.append(child_id)

                                # Thêm vào discovered_nodes nếu chưa có
                                if child_id not in discovered_nodes:
                                    meta = self._id_to_meta.get(child_id, {})
                                    discovered_nodes[child_id] = {
                                        "node_id": child_id,
                                        "node_data": {
                                            "node_id": child_id,
                                            "ma": meta.get("ma", child_id),
                                            "loai": meta.get("loai", "Regulation"),
                                            "tieu_de": meta.get("tieu_de", ""),
                                            "text": meta.get("full_content_to_embed", ""),
                                        },
                                        "hop": 0,  # hop=0 đánh dấu là subtree của exception
                                        "primary_rel": rel_type,
                                        "reached_from": parent_id,
                                        "is_bridge": False,
                                        "is_exception_subtree": True,
                                    }
                                    subtree_nodes[child_id] = discovered_nodes[child_id]
                                else:
                                    # Đánh dấu thêm cờ subtree
                                    discovered_nodes[child_id]["is_exception_subtree"] = True
                                    subtree_nodes[child_id] = discovered_nodes[child_id]

                                # Thêm cạnh phân cấp vào edge list để visualize
                                ek = (child_id, rel_type, parent_id)
                                if ek not in edge_keys:
                                    edge_keys.add(ek)
                                    discovered_edges.append({
                                        "start": child_id,
                                        "type": rel_type,
                                        "end": parent_id,
                                        "props": dict(d),
                                        "hop": 0,
                                        "is_bridge": False,
                                        "is_exception_subtree": True,
                                    })
                                break  # chỉ cần 1 cạnh THUOC_* là đủ

        else:
            # Neo4j path: dùng Cypher để lấy subtree
            cypher_subtree = """
                MATCH (exc:Regulation)
                WHERE exc.node_id IN $exc_ids
                OPTIONAL MATCH (child)-[:THUOC_KHOAN|THUOC_MUC|THUOC_DIEU|THUOC_SECTION|
                    THUOC_PHU_LUC|THUOC_MUC_PHU_LUC|THUOC_KHOAN_PHU_LUC|
                    THUOC_DIEU_NHO|THUOC_DIEU_NHO_PHU_LUC|
                    THUOC_MUC_NHO|THUOC_MUC_NHO_PHU_LUC|THUOC_KHOAN_NHO_PHU_LUC*1..3]->(exc)
                RETURN DISTINCT child {.*} AS child_node, exc.node_id AS parent_exc_id
            """
            if session:
                try:
                    records = list(session.run(cypher_subtree, exc_ids=list(exception_node_ids)))
                    for rec in records:
                        child_node = rec.get("child_node")
                        parent_exc_id = rec.get("parent_exc_id")
                        if child_node and child_node.get("node_id"):
                            cid = child_node["node_id"]
                            if cid not in discovered_nodes:
                                discovered_nodes[cid] = {
                                    "node_id": cid,
                                    "node_data": child_node,
                                    "hop": 0,
                                    "primary_rel": "SUBTREE",
                                    "reached_from": parent_exc_id,
                                    "is_bridge": False,
                                    "is_exception_subtree": True,
                                }
                                subtree_nodes[cid] = discovered_nodes[cid]
                            else:
                                discovered_nodes[cid]["is_exception_subtree"] = True
                                subtree_nodes[cid] = discovered_nodes[cid]
                except Exception:
                    pass

        return subtree_nodes

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Cluster-Balanced Reranking & Exception-First
    # ─────────────────────────────────────────────────────────────────────────

    def rerank_and_filter_v2(
        self,
        cluster_info: dict,
        expanded_nodes: dict,
        expanded_edges: list,
        bridge_paths: list,
        session,
        context_budget: int = 10,
        alpha: float = 0.75,
    ):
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

        # ── Exception Subtree Expansion ──────────────────────────────────────
        # Với mỗi nút ngoại lệ đã phát hiện, kéo toàn bộ nhánh con của nó
        # (subtree) vào pool ứng viên — bất kể có nằm trong Top-25 seeds hay không.
        edge_keys_set = {(e["start"], e["type"], e["end"]) for e in expanded_edges}
        subtree_nodes = self.expand_exception_subtree(
            session=session,
            exception_node_ids=exception_node_ids,
            discovered_nodes=expanded_nodes,
            discovered_edges=expanded_edges,
            edge_keys=edge_keys_set,
        )
        # Đánh dấu tất cả subtree node vào exception_node_ids để hưởng bonus
        exception_subtree_ids = set(subtree_nodes.keys())
        # ─────────────────────────────────────────────────────────────────────

        all_seed_ids = set()
        node_to_cluster = {}
        seed_sim_map = {}

        for cid, cdata in cluster_info.items():
            for n in cdata["nodes"]:
                nid = n["node_id"]
                all_seed_ids.add(nid)
                node_to_cluster[nid] = cid
                seed_sim_map[nid] = n["similarity"]

        all_candidate_ids = set(all_seed_ids) | set(expanded_nodes.keys()) | exception_node_ids | exception_subtree_ids

        nodes_detail = {}
        for nid, data in expanded_nodes.items():
            nodes_detail[nid] = data["node_data"]

        missing_ids = [nid for nid in all_candidate_ids if nid not in nodes_detail]
        for nid in missing_ids:
            meta = self._id_to_meta.get(nid, {})
            nodes_detail[nid] = {
                "node_id": nid,
                "ma": meta.get("ma", nid),
                "loai": meta.get("loai", "Regulation"),
                "tieu_de": meta.get("tieu_de", ""),
                "text": meta.get("full_content_to_embed", ""),
            }

        scored_candidates = []
        for nid in all_candidate_ids:
            ndata = nodes_detail.get(nid, {})
            is_seed = nid in all_seed_ids
            is_exception = nid in exception_node_ids
            is_bridge = expanded_nodes.get(nid, {}).get("is_bridge", False)
            is_exception_subtree = nid in exception_subtree_ids
            cid = node_to_cluster.get(nid, -1)

            if is_seed:
                vec_sim = seed_sim_map[nid]
            else:
                idx = self._id_to_idx.get(nid)
                if idx is not None and self._last_query_vec is not None:
                    vec_sim = float(np.dot(self._embeddings[idx], self._last_query_vec))
                else:
                    vec_sim = 0.50

            edge_scores = []
            relevant_edges = [e for e in expanded_edges if e["start"] == nid or e["end"] == nid]
            for e in relevant_edges:
                w = config.EDGE_WEIGHTS.get(e["type"], 0.4)
                decay = config.HOP_DECAY ** (e.get("hop", 1) - 1)
                edge_scores.append(w * decay)
            graph_score = max(edge_scores) if edge_scores else 0.0

            combined_score = (alpha * vec_sim) + ((1.0 - alpha) * graph_score)

            if is_exception:
                combined_score += 0.30
            if is_exception_subtree:
                combined_score += 0.20   # Con của exception node — cũng quan trọng
            if is_bridge:
                combined_score += 0.15

            scored_candidates.append({
                "node_id": nid,
                "score": combined_score,
                "vec_sim": vec_sim,
                "graph_score": graph_score,
                "is_seed": is_seed,
                "is_exception": is_exception,
                "is_exception_subtree": is_exception_subtree,
                "is_bridge": is_bridge,
                "cluster_id": cid,
                "node_data": ndata,
            })

        selected = []
        selected_ids = set()

        # 1. Ngoại lệ (Exception nodes)
        exception_candidates = [c for c in scored_candidates if c["is_exception"]]
        exception_candidates.sort(key=lambda x: x["score"], reverse=True)
        for c in exception_candidates:
            if c["node_id"] not in selected_ids:
                selected.append(c)
                selected_ids.add(c["node_id"])

        # 1.5 Nhánh con của ngoại lệ (Exception Subtree) — ưu tiên ngay sau exception
        subtree_candidates = [
            c for c in scored_candidates
            if c.get("is_exception_subtree") and c["node_id"] not in selected_ids
        ]
        subtree_candidates.sort(key=lambda x: x["score"], reverse=True)
        for c in subtree_candidates:
            if c["node_id"] not in selected_ids:
                selected.append(c)
                selected_ids.add(c["node_id"])

        # 2. Core Seed của TẤT CẢ các cụm
        for cid, cdata in cluster_info.items():
            core_id = cdata["core_node_id"]
            if core_id not in selected_ids:
                match = next((c for c in scored_candidates if c["node_id"] == core_id), None)
                if match:
                    selected.append(match)
                    selected_ids.add(core_id)

        # 3. Nút cầu nối liên cụm
        bridge_candidates = [c for c in scored_candidates if c["is_bridge"] and c["node_id"] not in selected_ids]
        bridge_candidates.sort(key=lambda x: x["score"], reverse=True)
        for c in bridge_candidates:
            if len(selected) >= context_budget:
                break
            selected.append(c)
            selected_ids.add(c["node_id"])

        # 4. Lấp đầy còn lại
        remaining = [c for c in scored_candidates if c["node_id"] not in selected_ids]
        remaining.sort(key=lambda x: x["score"], reverse=True)

        dn_count = sum(1 for c in selected if c["node_data"].get("loai") == "DinhNghia")
        for c in remaining:
            if len(selected) >= context_budget:
                break
            if c["node_data"].get("loai") == "DinhNghia":
                if dn_count >= 2:
                    continue
                dn_count += 1
            selected.append(c)
            selected_ids.add(c["node_id"])

        return selected[:context_budget], exceptions

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Pipeline hoàn chỉnh: retrieve()
    # ─────────────────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_m: int = 25,
        max_hops: int = 4,
        context_budget: int = 10,
        eps: float = 0.12,
        min_samples: int = 2,
    ):
        t0 = time.time()

        candidates = self.find_candidate_seeds(query, top_m=top_m)
        cluster_info, noise_nodes = self.cluster_candidates_dbscan(
            candidates, eps=eps, min_samples=min_samples
        )

        session = self.driver.session() if self.driver else None

        try:
            for cid, cdata in cluster_info.items():
                for n in cdata["nodes"]:
                    anc = self.get_ancestor_hierarchy(session, n["node_id"])
                    n["hierarchy_breadcrumb"] = anc["breadcrumb"]

            expanded_nodes, expanded_edges, bridge_paths = self.expand_multihop_reasoning(
                session, cluster_info, max_hops=max_hops
            )

            selected_nodes, exceptions = self.rerank_and_filter_v2(
                cluster_info=cluster_info,
                expanded_nodes=expanded_nodes,
                expanded_edges=expanded_edges,
                bridge_paths=bridge_paths,
                session=session,
                context_budget=context_budget,
            )
            for item in selected_nodes:
                nid = item["node_id"]
                anc = self.get_ancestor_hierarchy(session, nid)
                item["breadcrumb"] = anc["breadcrumb"]
        finally:
            if session:
                session.close()

        t_total = time.time() - t0

        return {
            "query": query,
            "version": "v2_dbscan_multihop",
            "clusters": cluster_info,
            "noise_nodes": noise_nodes,
            "selected_nodes": selected_nodes,
            "exceptions": exceptions,
            "bridge_paths": bridge_paths,
            "edges": expanded_edges,
            "stats": {
                "engine": "Local In-Memory NetworkX" if self._use_local_graph else "Neo4j Aura",
                "num_candidates": len(candidates),
                "num_clusters": len(cluster_info),
                "num_noise": len(noise_nodes),
                "num_expanded_nodes": len(expanded_nodes),
                "num_expanded_edges": len(expanded_edges),
                "num_bridge_paths": len(bridge_paths),
                "num_exceptions": len(exceptions),
                "num_exception_subtree": len([n for n in selected_nodes if n.get("is_exception_subtree")]),
                "num_selected": len(selected_nodes),
                "execution_time_seconds": round(t_total, 3),
            },
        }

    def close(self):
        if self.driver:
            self.driver.close()
