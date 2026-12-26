"""
config.py
=========
Cấu hình chung cho hệ thống Graph Reasoning FIA F1 Regulations.
Bao gồm: Neo4j connection, embedding model, siêu tham số truy xuất.
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

# ─────────────────────────────────────────────────────────────────────────────
# Đường dẫn thư mục dự án
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_DIR = r"c:\Users\Admin\Downloads\ML_Nhom 10"
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")

# Các file dữ liệu chính
RELATIONSHIPS_FILE = os.path.join(DATASET_DIR, "relationships_full.json")
EMBEDDINGS_NPY     = os.path.join(PROJECT_DIR, "embeddings_bgem3.npy")
METADATA_JSON      = os.path.join(PROJECT_DIR, "metadata_bgem3.json")

# ─────────────────────────────────────────────────────────────────────────────
# Neo4j Connection (Neo4j Aura Cloud)
# ─────────────────────────────────────────────────────────────────────────────
NEO4J_URI      = os.environ.get("NEO4J_URI",      "neo4j+s://024e6b3d.databases.neo4j.io")
NEO4J_USER     = os.environ.get("NEO4J_USER") or os.environ.get("NEO4J_USERNAME", "024e6b3d")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "kW9ZPxZe63Qg6b2pl-SWEckMFyUwrJ0Nb0JeWrPT5so")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "024e6b3d")

# ─────────────────────────────────────────────────────────────────────────────
# Embedding Model (BAAI/bge-m3 1024-dim đa ngữ chuyên sâu)
# ─────────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DIM        = 1024
MAX_SEQ_LENGTH       = 512

# ─────────────────────────────────────────────────────────────────────────────
# Graph Search - Siêu tham số
# ─────────────────────────────────────────────────────────────────────────────

# Số seed nodes lấy từ Vector Search
TOP_K_SEED = 10

# Số bước nhảy tối đa trên đồ thị
MAX_HOPS = 2

# Hệ số giảm điểm sau mỗi hop
HOP_DECAY = 0.7

# Số node tối đa đưa vào context cho LLM
CONTEXT_BUDGET = 20

# Luôn lấy cạnh NGOAI_LE / BAT_CHAP dù điểm thấp
ALWAYS_INCLUDE_EXCEPTIONS = True

# Trọng số cho từng loại cạnh (dùng trong reranking)
EDGE_WEIGHTS = {
    "NGOAI_LE":       0.9,
    "BAT_CHAP":       0.9,
    "PHU_THUOC":      0.8,
    "TUAN_THU":       0.8,
    "CHO_PHEP_BOI":   0.75,
    "YEU_CAU_BOI":    0.75,
    "VI_PHAM":        0.75,
    "THAM_CHIEU":     0.85,
    "QUY_DINH_TAI":   0.8,
    "THEO_QUY_DINH":  0.8,
    "MO_TA_TAI":      0.45,
    "XEM":            0.4,
    "BO_SUNG":        0.4,
    "DINH_NGHIA_TAI": 0.35,
    "THAY_THE_BOI":   0.3,
    "SUA_DOI":        0.3,
    "THAY_THE":       0.3,
    "NHAC_TOI":       0.2,
    "AP_DUNG":        0.2,
    "SU_DUNG_THUAT_NGU": 0.3,
}

# Quan hệ phân cấp cây (dùng để traverse lên cha/ông)
HIERARCHY_TYPES = {
    "THUOC_SECTION", "THUOC_DIEU", "THUOC_MUC", "THUOC_KHOAN",
    "THUOC_DIEU_NHO", "THUOC_PHU_LUC", "THUOC_MUC_PHU_LUC",
    "THUOC_KHOAN_PHU_LUC", "THUOC_DIEU_NHO_PHU_LUC", "THUOC_MUC_NHO",
    "THUOC_MUC_NHO_PHU_LUC", "THUOC_KHOAN_NHO_PHU_LUC",
}

# Quan hệ logic (dùng trong Graph Expansion)
LOGIC_EDGE_TYPES = {
    "NGOAI_LE", "BAT_CHAP", "PHU_THUOC", "THAM_CHIEU",
    "THEO_QUY_DINH", "QUY_DINH_TAI", "TUAN_THU", "CHO_PHEP_BOI",
    "YEU_CAU_BOI", "VI_PHAM", "BO_SUNG", "XEM", "MO_TA_TAI",
    "DINH_NGHIA_TAI", "THAY_THE_BOI", "SUA_DOI", "THAY_THE",
    "NHAC_TOI", "AP_DUNG",
}
