"""
embed_dataset_bgem3.py
  - embeddings_bgem3.npy  (11054, 1024)
  - metadata_bgem3.json   (metadata đồng bộ 1-1)
"""

import os
import sys
import json
import time
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

def run_embedding_bgem3(batch_size=32):
    folder = r"c:\Users\Admin\Downloads\ML_Nhom 10"
    json_path = os.path.join(folder, "enriched_chunks_for_embedding.json")

    if not os.path.exists(json_path):
        print(f"Lỗi: Không tìm thấy file dữ liệu: {json_path}")
        return

    print("=" * 70)
    print("  TIẾN TRÌNH MÃ HÓA EMBEDDINGS VỚI BAAI/bge-m3 (1024-DIM)")
    print("=" * 70)

    print("\n[1/4] Đang nạp dữ liệu chunks đã làm giàu ngữ cảnh...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    total_chunks = len(data)
    print(f"-> Tổng số chunks cần mã hóa: {total_chunks}")

    texts_to_embed = [item["full_content_to_embed"] for item in data]

    print("\n[2/4] Đang khởi tạo mô hình BAAI/bge-m3...")
    import torch
    from sentence_transformers import SentenceTransformer

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    print(f"-> Thiết bị sử dụng: {device.upper()}")
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"   GPU: {gpu_name} ({gpu_mem:.1f} GB VRAM) - Tăng tốc phần cứng")

    model_name = "BAAI/bge-m3"
    print(f"-> Model: {model_name}")
    t_load = time.time()
    model = SentenceTransformer(model_name, device=device)
    if use_cuda:
        model.half()  # FP16 giúp tiết kiệm VRAM và tăng tốc gấp 3 lần
    model.max_seq_length = 512
    print(f"-> Model loaded in {time.time() - t_load:.2f}s")
    print(f"   Max sequence length: {model.max_seq_length} tokens")

    actual_batch_size = 16 if use_cuda else batch_size
    print(f"\n[3/4] Bắt đầu mã hóa {total_chunks} chunks (batch_size={actual_batch_size})...")
    start_time = time.time()
    try:
        embeddings = model.encode(
            texts_to_embed,
            batch_size=actual_batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        )
    except Exception as e:
        if use_cuda:
            print(f"\n[Cảnh báo GPU]: {e}. Tự động chuyển đổi sang CPU fallback...")
            torch.cuda.empty_cache()
            model = model.to("cpu").float()
            embeddings = model.encode(
                texts_to_embed,
                batch_size=16,
                show_progress_bar=True,
                normalize_embeddings=True
            )
        else:
            raise e

    # Đảm bảo lưu dưới dạng float32 để đồng bộ chuẩn xác cho mọi tác vụ downstream
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    elapsed = time.time() - start_time
    chunks_per_sec = total_chunks / elapsed

    print(f"\n-> Hoàn thành mã hóa trong: {elapsed:.2f}s ({elapsed/60:.2f} phút)!")
    print(f"-> Tốc độ trung bình: {chunks_per_sec:.2f} chunks/giây")
    print(f"-> Kích thước ma trận embeddings: {embeddings.shape}")

    # Đảm bảo shape đúng (11054, 1024)
    assert embeddings.shape == (total_chunks, 1024), f"Shape không hợp lệ: {embeddings.shape}"

    print("\n[4/4] Lưu ma trận vector và metadata độc lập...")
    npy_out  = os.path.join(folder, "embeddings_bgem3.npy")
    meta_out = os.path.join(folder, "metadata_bgem3.json")

    metadata = []
    for idx, item in enumerate(data):
        metadata.append({
            "vector_index": idx,
            "id": item["id"],
            "section": item["section"],
            "loai": item["loai"],
            "ma": item["ma"],
            "tieu_de": item["tieu_de"],
            "breadcrumb_str": item["breadcrumb_str"],
            "full_content_to_embed": item["full_content_to_embed"]
        })

    # Lưu vector matrix .npy
    np.save(npy_out, embeddings)
    npy_size_mb = os.path.getsize(npy_out) / (1024 * 1024)
    print(f"-> Đã lưu Vector Matrix ({npy_size_mb:.2f} MB) vào: {npy_out}")

    # Lưu metadata .json
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    meta_size_mb = os.path.getsize(meta_out) / (1024 * 1024)
    print(f"-> Đã lưu Metadata ({meta_size_mb:.2f} MB) vào: {meta_out}")

    print("\n" + "=" * 70)
    print("  HOÀN TẤT BƯỚC 2: TẠO EMBEDDINGS BGE-M3 THÀNH CÔNG!")
    print("=" * 70)

if __name__ == "__main__":
    run_embedding_bgem3()
