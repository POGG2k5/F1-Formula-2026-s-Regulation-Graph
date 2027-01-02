# Truy xuất Quy định FIA Formula 1 2026 sử dụng Regulation Graph

Dự án xây dựng và đánh giá hệ thống truy xuất quy định pháp lý FIA Formula 1 2026 (gồm các bộ Regulations A–F, ISC và 16 phụ lục) trên nền tảng **Knowledge Graph** kết hợp **Vector Embedding (`BAAI/bge-m3`)**, nhằm khắc phục hạn chế bỏ sót điều khoản ngoại lệ và dẫn chiếu chéo của tìm kiếm văn bản thuần túy.

---

## Kiến trúc tổng thể (Pipeline 6 bước)

![Pipeline tổng thể 6 bước của hệ thống](hinh_3_2_mau.jpg)

1. **Cấu hình trung tâm (`config.py`, `.env`):** Quản lý đường dẫn dữ liệu, thông số kết nối Neo4j Aura, mô hình embedding `BAAI/bge-m3` (1024 chiều), hệ số suy giảm `HOP_DECAY = 0.7` và bảng trọng số cạnh `EDGE_WEIGHTS`.
2. **Làm giàu ngữ cảnh (`prepare_embeddings_data.py`):** Hợp nhất 23 file JSON và `relationships_full.json` (11.054 nodes, 27.838 quan hệ), bổ sung `Article`, `Location` breadcrumb, câu dẫn kế thừa, ngoại lệ và tham chiếu chéo vào `enriched_chunks_for_embedding.json`.
3. **Mã hóa Vector (`embed_dataset_bgem3.py`):** Sinh ma trận embedding chuẩn hóa L2 `embeddings_bgem3.npy` (43,18 MB) và `metadata_bgem3.json` (12,41 MB).
4. **Xây dựng & đồng bộ đồ thị (`upload_to_neo4j.py`, `sync_neo4j_to_networkx.py`):** Nạp đồ thị lên Neo4j Aura Cloud và đồng bộ bản chụp offline `dataset/neo4j_networkx_snapshot.pkl` (14,98 MB) bằng NetworkX `MultiDiGraph`.
5. **Ba mô hình truy xuất đối chứng:**
   - **Traditional RAG (`traditional_rag.py`):** Cosine Similarity trên văn bản thô (`embeddings_traditional.npy`).
   - **Graph-Enriched Vector RAG:** Cosine Similarity trên vector đã làm giàu ngữ cảnh (`embeddings_bgem3.npy`).
   - **Regulation Graph V2 (`graph_retriever_v2.py`):** Candidate Pooling (Top-25) $\rightarrow$ Phân cụm mật độ DBSCAN (`eps=0.12, min_samples=2`) $\rightarrow$ Duyệt đa bước (1–3 hop trong cụm, `shortestPath` tối đa 4 hop liên cụm, `expand_exception_subtree`) $\rightarrow$ Reranking theo 5 tầng ưu tiên (`context_budget=10`).
6. **Đánh giá benchmark (`compare_3way.py`):** Đối chứng 3 mô hình trên bộ 40 câu hỏi suy luận (`graph_tricky_reasoning_questions.json`) và xuất kết quả ra `comparison_3way_tricky_40.json`.

---

## Kết quả thực nghiệm tổng thể (40 câu hỏi suy luận)

| Mô hình | Recall@5 | Recall@10 | MRR | Exception Coverage | Avg Latency (ms) | Est. Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Traditional RAG (raw text)** | 35,0% | 45,0% | 0,2836 | 17,24% | 156,66 | 461,4 |
| **Graph-Enriched Vector RAG** | 62,5% | 75,0% | 0,5375 | 46,55% | 156,65 | 1.843,1 |
| **Regulation Graph V2** | **70,0%** | **77,5%** | **0,5708** | **84,48%** | 3.035,57 | 1.272,4 |

---

## Hướng dẫn chạy nhanh

```powershell
# 1. Truy vấn bằng Regulation Graph V2 (kèm trực quan hóa HTML)
python search_regulations_v2.py "When does a Competition commence?" --mode v2 --visualize

# 2. Truy vấn bằng Vector Search (RAG baseline)
python RAG.py "When does a Competition commence?" --mode vector --top_k 10

# 3. Đồng bộ Neo4j Aura về NetworkX offline
python sync_neo4j_to_networkx.py

# 4. Chạy đánh giá đối chứng 3 mô hình
python compare_3way.py --dataset tricky
```
