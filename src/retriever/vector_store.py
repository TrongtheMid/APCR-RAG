"""
NHÁNH NGUYỄN HỮU HẢI LONG — Module Vector Store (ChromaDB & Embeddings):
- Cung cấp hàm nhúng LightweightLegalEmbeddingFunction (384 chiều) tốc độ cao.
- Hỗ trợ chuyển sang SentenceTransformer (BAAI/bge-m3) khi USE_LIGHTWEIGHT_EMBEDDING=false.
- Khởi tạo và truy vấn ChromaDB PersistentClient (bền vững qua các lần khởi động).
  Tách tên collection theo chế độ embedding để tránh lỗi lệch số chiều (384 vs 1024).
"""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any, Dict, List, Tuple

from src.core.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    USE_LIGHTWEIGHT_EMBEDDING,
)
from src.retriever.tokenizer import tokenize_vietnamese

logger = logging.getLogger(__name__)

try:
    from chromadb.api.types import EmbeddingFunction  # type: ignore
except ImportError:
    class EmbeddingFunction:  # type: ignore
        def embed_query(self, input: Any) -> Any:
            return self(input)

        @staticmethod
        def name() -> str:
            return "embedding_function"


class LightweightLegalEmbeddingFunction(EmbeddingFunction):
    """
    Hàm nhúng Vector nội bộ tốc độ cao (Hashing + Subword N-gram 384 chiều) tương thích ChromaDB.
    Được sử dụng mặc định khi USE_LIGHTWEIGHT_EMBEDDING=true hoặc chưa tải mô hình BAAI/bge-m3.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "lightweight_legal_384"

    def get_config(self) -> Dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "LightweightLegalEmbeddingFunction":
        return LightweightLegalEmbeddingFunction(dim=config.get("dim", 384))

    def embed_query(self, input: List[str]) -> List[List[float]]:
        return self(input)

    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings: List[List[float]] = []
        for text in input:
            vec = [0.0] * self.dim
            tokens = tokenize_vietnamese(text)
            for token in tokens:
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                weight = 2.0 if "_" in token else 1.0
                vec[idx] += sign * weight
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings


def _get_embedding_function() -> Tuple[Any, str]:
    """
    Lấy hàm nhúng phù hợp theo cấu hình (BGE-M3 → SentenceTransformer → Lightweight).
    Trả về (embedding_fn, collection_suffix) để tránh xung đột số chiều trong PersistentClient.
    """
    if not USE_LIGHTWEIGHT_EMBEDDING:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            _model = SentenceTransformer(EMBEDDING_MODEL_NAME)

            class _STEmbFn(EmbeddingFunction):
                def __init__(self) -> None:
                    pass

                @staticmethod
                def name() -> str:
                    return "sentence_transformer"

                def get_config(self) -> Dict[str, Any]:
                    return {}

                @staticmethod
                def build_from_config(config: Dict[str, Any]) -> "_STEmbFn":
                    return _STEmbFn()

                def embed_query(self, input: List[str]) -> List[List[float]]:
                    return self(input)

                def __call__(self, input: List[str]) -> List[List[float]]:
                    return _model.encode(input, normalize_embeddings=True).tolist()  # type: ignore

            return _STEmbFn(), "dense"
        except Exception as exc:
            logger.warning("Không tải được SentenceTransformer (%s), thử wrapper ChromaDB.", exc)

        try:
            from chromadb.utils.embedding_functions import (  # type: ignore
                SentenceTransformerEmbeddingFunction,
            )

            return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL_NAME), "dense"
        except Exception as exc:
            logger.warning("Fallback sang LightweightLegalEmbeddingFunction (384d): %s", exc)

    return LightweightLegalEmbeddingFunction(dim=384), "light384"


def init_chroma_collection(
    raw_procedures: List[Dict[str, Any]],
    corpus_texts: List[str],
) -> Any:
    """
    Khởi tạo ChromaDB Vector Store bền vững (PersistentClient → EphemeralClient).
    Nạp toàn bộ thủ tục vào collection dùng upsert (idempotent).
    """
    try:
        import chromadb

        embedding_fn, suffix = _get_embedding_function()
        collection_name = f"{CHROMA_COLLECTION_NAME}_{suffix}"

        try:
            client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        except Exception as exc:
            logger.warning("Không mở được PersistentClient tại %s (%s), dùng EphemeralClient.", CHROMA_PERSIST_DIR, exc)
            client = chromadb.EphemeralClient()

        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        ids = [p["ma_va_ten_thu_tuc"]["ma_thu_tuc"] for p in raw_procedures]
        metadatas = []
        for p in raw_procedures:
            info = p["ma_va_ten_thu_tuc"]
            primary_law = p["can_cu_phap_ly"][0]
            metadatas.append(
                {
                    "ma_thu_tuc": info["ma_thu_tuc"],
                    "ten_thu_tuc": info["ten_thu_tuc"],
                    "phan_nhom": info["phan_nhom"],
                    "linh_vuc": info["linh_vuc"],
                    "trang_thai_hieu_luc": primary_law["trang_thai_hieu_luc"],
                    "ngay_hieu_luc": primary_law["ngay_hieu_luc"],
                    "muc_phi_vnd": int(p["le_phi"]["muc_phi_vnd"]),
                    "so_ngay_toi_da": int(p["thoi_han_giai_quyet"]["so_ngay_toi_da"]),
                }
            )

        collection.upsert(ids=ids, documents=corpus_texts, metadatas=metadatas)
        return collection
    except Exception as exc:
        logger.warning("Không khởi tạo được ChromaDB (%s); sử dụng BM25 thuần.", exc)
        return None


def query_chroma_scores(
    collection: Any,
    query_text: str,
    n_results: int,
) -> Dict[str, float]:
    """Truy vấn độ tương đồng Cosine từ ChromaDB; trả về dict {ma_thu_tuc: score}."""
    vector_scores_map: Dict[str, float] = {}
    if collection is None:
        return vector_scores_map
    try:
        chroma_res = collection.query(query_texts=[query_text], n_results=n_results)
        ids_list = chroma_res.get("ids", [[]])[0]
        distances_list = chroma_res.get("distances", [[]])[0]
        for doc_id, dist in zip(ids_list, distances_list):
            vector_scores_map[doc_id] = max(0.0, 1.0 - float(dist))
    except Exception as exc:
        logger.warning("Lỗi truy vấn ChromaDB (%s).", exc)
    return vector_scores_map
