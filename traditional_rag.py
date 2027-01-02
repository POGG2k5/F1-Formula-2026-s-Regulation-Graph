"""
traditional_rag.py
==================
RAG truyền thống (Pure / Raw-Text Vector RAG) dùng để làm baseline so sánh với:
  - Graph-Enriched Vector RAG (embeddings_bgem3.npy / metadata_bgem3.json)
  - Regulation Graph V2 (graph_retriever_v2.py)

Điểm khác biệt cốt lõi:
  - CHỈ đọc nội dung văn bản thô (tieu_de + text) trực tiếp từ dataset/*.json.
  - KHÔNG gắn breadcrumb phân cấp (Location / Section / Article).
  - KHÔNG gắn thông tin cạnh đồ thị / cross-reference / ngoại lệ.
  - Dùng cùng model BAAI/bge-m3 trong config.py để đảm bảo so sánh công bằng.

Cách dùng:
  python traditional_rag.py --build                       # Xây dựng index thô
  python traditional_rag.py "When does a Competition commence?" --top_k 5
"""

import os
import sys
import glob
import json
import time
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import config

TRAD_EMBEDDINGS_NPY = os.path.join(config.PROJECT_DIR, "embeddings_traditional.npy")
TRAD_METADATA_JSON = os.path.join(config.PROJECT_DIR, "metadata_traditional.json")

# Bỏ qua các file không phải dữ liệu quy định thô
SKIP_FILES = {
    "relationships_full.json",
    "neo4j_snapshot_stats.json",
}


def load_raw_chunks(dataset_dir: str = config.DATASET_DIR):
    """Đọc toàn bộ node có văn bản thô từ dataset/*.json (không làm giàu đồ thị)."""
    json_files = sorted(glob.glob(os.path.join(dataset_dir, "*.json")))
    chunks = []
    seen_ids = set()

    for fpath in json_files:
        fname = os.path.basename(fpath)
        if fname in SKIP_FILES:
            continue

        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[CẢNH BÁO] Bỏ qua file lỗi {fname}: {e}")
            continue

        if not isinstance(data, dict) or "nodes" not in data:
            continue

        for node in data["nodes"]:
            node_id = node.get("id")
            if not node_id or node_id in seen_ids:
                continue

            title = (node.get("tieu_de") or "").strip()
            text = (node.get("text") or node.get("noi_dung") or "").strip()

            # Chỉ ghép tiêu đề và nội dung thô, KHÔNG thêm breadcrumb / cross-reference
            if title and text:
                raw_text = f"{title}\n{text}"
            else:
                raw_text = text or title

            if not raw_text:
                continue

            seen_ids.add(node_id)
            chunks.append({
                "vector_index": len(chunks),
                "id": node_id,
                "loai": node.get("loai", ""),
                "ma": node.get("ma", ""),
                "tieu_de": title,
                "raw_text": raw_text,
                "source_file": fname,
            })

    return chunks


def build_index(batch_size: int = 64, device: str = None):
    """Embed toàn bộ raw chunks bằng BAAI/bge-m3 và lưu ra đĩa."""
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    print("=" * 75)
    print("  [BUILD] TRADITIONAL RAG INDEX (RAW TEXT ONLY - NO GRAPH ENRICHMENT)")
    print("=" * 75)

    print(f"[1/3] Đang đọc dữ liệu thô từ: {config.DATASET_DIR}")
    chunks = load_raw_chunks()
    print(f"      -> Tổng số raw chunks hợp lệ: {len(chunks)}")

    print(f"[2/3] Đang nạp model: {config.EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=device)
    model.max_seq_length = config.MAX_SEQ_LENGTH

    texts = [c["raw_text"] for c in chunks]
    print(f"[3/3] Đang mã hóa {len(texts)} chunks (batch_size={batch_size})...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    np.save(TRAD_EMBEDDINGS_NPY, embeddings)
    with open(TRAD_METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    emb_mb = os.path.getsize(TRAD_EMBEDDINGS_NPY) / (1024 * 1024)
    meta_mb = os.path.getsize(TRAD_METADATA_JSON) / (1024 * 1024)
    print("\n" + "=" * 75)
    print("  HOÀN TẤT XÂY DỰNG TRADITIONAL RAG INDEX!")
    print(f"  - Embeddings : {TRAD_EMBEDDINGS_NPY} ({emb_mb:.2f} MB, shape={embeddings.shape})")
    print(f"  - Metadata   : {TRAD_METADATA_JSON} ({meta_mb:.2f} MB)")
    print(f"  - Thời gian  : {elapsed:.2f}s")
    print("=" * 75)


class TraditionalRAG:
    """Bộ truy xuất RAG truyền thống (Cosine Similarity trên văn bản thô)."""

    def __init__(
        self,
        embeddings_path: str = TRAD_EMBEDDINGS_NPY,
        metadata_path: str = TRAD_METADATA_JSON,
        model=None,
    ):
        if not os.path.exists(embeddings_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError(
                "Chưa tìm thấy index Traditional RAG. Hãy chạy: python traditional_rag.py --build"
            )
        self.embeddings = np.load(embeddings_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if len(self.metadata) != self.embeddings.shape[0]:
            min_len = min(len(self.metadata), self.embeddings.shape[0])
            self.metadata = self.metadata[:min_len]
            self.embeddings = self.embeddings[:min_len]

        if model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
            self.model.max_seq_length = config.MAX_SEQ_LENGTH
        else:
            self.model = model

    def search(self, query: str, top_k: int = 5):
        query_vec = self.model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        scores = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            item = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "id": item["id"],
                "item": item,
            })
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Traditional RAG (Raw Text Only) - Baseline so sánh"
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="When does a Competition commence?",
        help="Câu hỏi cần tra cứu",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Xây dựng index embeddings_traditional.npy và metadata_traditional.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size khi encode (mặc định: 64)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị chạy model: cuda / cpu (mặc định: tự động)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Số lượng kết quả trả về (mặc định: 5)",
    )
    args = parser.parse_args()

    if args.build:
        build_index(batch_size=args.batch_size, device=args.device)
        return

    rag = TraditionalRAG()
    results = rag.search(args.query, top_k=args.top_k)

    print("\n" + "=" * 75)
    print("  [TRADITIONAL RAG - RAW TEXT BASELINE]")
    print(f"  Query: \"{args.query}\"")
    print("=" * 75)
    for r in results:
        item = r["item"]
        preview = " ".join(item["raw_text"].replace("\r", " ").replace("\n", " ").split())
        print(f"\n[{r['rank']}] Similarity: {r['score']:.4f} | ID: {r['id']} | Ma: {item.get('ma', '')}")
        print(f"    File : {item.get('source_file', '')}")
        print(f"    Text : {preview[:180]}")


if __name__ == "__main__":
    main()
