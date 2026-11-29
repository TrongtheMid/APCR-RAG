"""
NHÁNH NGUYỄN HỮU HẢI LONG — Lớp Điều phối RetrieverAgent:
Kết hợp Query Rewriting, Metadata Filtering, Rank-BM25 và ChromaDB Vector Search
thông qua thuật toán Reciprocal Rank Fusion (RRF) chuẩn hóa thang [0, 1]
và phát hiện văn bản hết hiệu lực động.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.core.config import BM25_WEIGHT, DEFAULT_DATA_PATH, VECTOR_WEIGHT
from src.retriever.bm25_engine import BM25Okapi
from src.retriever.metadata_filter import passes_metadata_filter
from src.retriever.query_rewriter import rewrite_query_and_route
from src.retriever.reranker import rerank_candidates
from src.retriever.tokenizer import (
    normalize_text,
    procedure_to_searchable_text,
    tokenize_vietnamese,
)
from src.retriever.vector_store import init_chroma_collection, query_chroma_scores
from src.schemas import ProcedureRecord


# ──────────────────────────────────────────────────────────────────────────────
# Reciprocal Rank Fusion (RRF)
# ──────────────────────────────────────────────────────────────────────────────
_RRF_K = 60  # Hằng số giảm phạt vị trí (tiêu chuẩn: 60)

# Từ dừng hành chính chung cần loại bỏ khi đối chiếu cảnh báo hết hiệu lực động
_EXPIRED_GENERIC_WORDS = {
    "thủ", "tục", "cấp", "đăng", "ký", "làm", "xin", "nộp", "cho", "khi",
    "của", "với", "theo", "tại", "quy", "định", "mới", "cũ", "giấy", "tờ",
    "bản", "sử", "dụng", "hồ", "sơ", "cơ", "quan", "nhà", "nước", "hành",
    "chính", "công", "dân", "ngày", "năm", "tháng", "hiệu", "lực", "bãi",
    "bỏ", "thay", "thế", "hết", "giá", "trị", "tôi", "muốn", "hỏi", "nào",
    "đâu", "bao", "nhiêu", "được", "không", "còn", "dùng", "cần", "phải",
    "trong", "ngoài", "về", "và", "hoặc", "các", "những", "một", "hai",
}

# Các mã/từ viết tắt đặc trưng ngắn (được phép khớp đơn từ không cần bigram)
_DISTINCTIVE_ACRONYMS = {"cmnd", "cccd", "hk07", "bhxh", "bhyt", "vneid", "gplx"}


def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    """Điểm RRF cho vị trí rank (1-indexed): 1 / (k + rank)."""
    return 1.0 / (k + rank)


def _reciprocal_rank_fusion(
    bm25_ranked: List[Tuple[str, float]],
    vec_ranked: List[Tuple[str, float]],
    bm25_weight: float = BM25_WEIGHT,
    vector_weight: float = VECTOR_WEIGHT,
) -> Dict[str, float]:
    """
    Kết hợp hai danh sách xếp hạng bằng RRF có trọng số.
    Chỉ xếp hạng các ứng viên có điểm dương (> 0) để tránh nhiễu đồng hạng 0.0.
    Trả về {ma_thu_tuc: rrf_score}.
    """
    rrf_scores: Dict[str, float] = {}

    bm25_pos_rank = 0
    for ma_tt, score in bm25_ranked:
        if score <= 0.0:
            continue
        bm25_pos_rank += 1
        rrf_scores[ma_tt] = rrf_scores.get(ma_tt, 0.0) + bm25_weight * _rrf_score(bm25_pos_rank)

    vec_pos_rank = 0
    if vec_ranked and vector_weight > 0.0:
        for ma_tt, score in vec_ranked:
            if score <= 0.0:
                continue
            vec_pos_rank += 1
            rrf_scores[ma_tt] = rrf_scores.get(ma_tt, 0.0) + vector_weight * _rrf_score(vec_pos_rank)

    return rrf_scores


class RetrieverAgent:
    """
    AGENT 01 — RETRIEVER AGENT (Tác tử Tra cứu Hồ sơ Đa tầng):
    - Query Rewriting & Domain Routing (kết hợp COLLOQUIAL_TO_LEGAL_MAP + LLM fallback)
    - Metadata Filtering (Phân nhóm, Lĩnh vực, Cấp thẩm quyền, Giai đoạn tố tụng, Hiệu lực thời gian)
    - Hybrid Search: Rank-BM25 + ChromaDB Vector Store kết hợp qua Reciprocal Rank Fusion (RRF)
    - Phát hiện văn bản hết hiệu lực động (không hardcode mã thủ tục)
    """

    def __init__(
        self,
        data_path: Optional[Path | str] = None,
        bm25_weight: float = BM25_WEIGHT,
        vector_weight: float = VECTOR_WEIGHT,
    ) -> None:
        self.data_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

        self.raw_procedures: List[Dict[str, Any]] = []
        self.validated_records: List[ProcedureRecord] = []
        self.procedures_by_id: Dict[str, Dict[str, Any]] = {}
        self.corpus_texts: List[str] = []
        self.tokenized_corpus: List[List[str]] = []

        # Chỉ mục phụ: thủ tục đã hết hiệu lực (phục vụ cảnh báo động)
        self.expired_procedures: List[Dict[str, Any]] = []
        self._expired_signature_tokens: List[set] = []

        self.reload()

    def reload(self) -> None:
        """Tải lại kho thủ tục từ đĩa và dựng lại toàn bộ chỉ mục BM25 + ChromaDB."""
        self.raw_procedures = []
        self.validated_records = []
        self.procedures_by_id = {}
        self.corpus_texts = []
        self.tokenized_corpus = []
        self.expired_procedures = []

        self._load_and_validate_data()
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.chroma_collection = init_chroma_collection(self.raw_procedures, self.corpus_texts)

    def _load_and_validate_data(self) -> None:
        """Đọc dữ liệu từ data_procedures.json và kiểm tra tính hợp lệ qua Pydantic Schema."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Không tìm thấy kho dữ liệu chuẩn hóa tại: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)

        for item in raw_list:
            record = ProcedureRecord.model_validate(item)
            self.validated_records.append(record)
            proc_dict = record.model_dump()
            ma_tt = proc_dict["ma_va_ten_thu_tuc"]["ma_thu_tuc"]
            self.raw_procedures.append(proc_dict)
            self.procedures_by_id[ma_tt] = proc_dict

            # Phân loại chỉ mục hết hiệu lực (động: thủ tục có toàn bộ căn cứ hết hiệu lực)
            is_expired_procedure = all(
                l["trang_thai_hieu_luc"] == "HẾT HIỆU LỰC"
                for l in proc_dict["can_cu_phap_ly"]
            )
            if is_expired_procedure:
                self.expired_procedures.append(proc_dict)
                self._expired_signature_tokens.append(
                    self._extract_expired_signature(proc_dict)
                )

            full_text = procedure_to_searchable_text(proc_dict)
            self.corpus_texts.append(full_text)
            self.tokenized_corpus.append(tokenize_vietnamese(full_text))

    @staticmethod
    def _extract_expired_signature(proc_dict: Dict[str, Any]) -> set:
        """Trích xuất tập bigram + từ viết tắt đặc trưng từ tên thủ tục và biểu mẫu cũ."""
        info = proc_dict["ma_va_ten_thu_tuc"]
        forms = " ".join(
            g.get("ten_giay_to", "")
            for g in proc_dict["thanh_phan_ho_so"].get("giay_to_bat_buoc", [])
        )
        raw_title = re.sub(r"\[.*?\]", " ", f"{info['ten_thu_tuc']} {forms}")
        norm = normalize_text(raw_title)
        words = [w for w in norm.split() if len(w) > 1 or w.isdigit()]
        sig = set()
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i + 1]
            if w1 in _EXPIRED_GENERIC_WORDS and w2 in _EXPIRED_GENERIC_WORDS:
                continue
            sig.add(f"{w1}_{w2}")
        for w in words:
            if w in _DISTINCTIVE_ACRONYMS:
                sig.add(w)
        return sig

    # ── Delegate methods ────────────────────────────────────────────────────────

    def rewrite_query_and_route(
        self, query: str, preferred_domain: Optional[str] = None
    ) -> Dict[str, Any]:
        return rewrite_query_and_route(query, preferred_domain=preferred_domain)

    def _passes_metadata_filter(
        self,
        proc: Dict[str, Any],
        phan_nhom: Optional[str] = None,
        linh_vuc: Optional[str] = None,
        cap_tham_quyen: Optional[str] = None,
        giai_doan_to_tung: Optional[str] = None,
        only_active: bool = True,
        effective_date: Optional[str] = None,
    ) -> bool:
        return passes_metadata_filter(
            proc,
            phan_nhom=phan_nhom,
            linh_vuc=linh_vuc,
            cap_tham_quyen=cap_tham_quyen,
            giai_doan_to_tung=giai_doan_to_tung,
            only_active=only_active,
            effective_date=effective_date,
        )

    # ── Expired Alert Detection (Dynamic) ──────────────────────────────────────

    def _get_relevant_expired_alerts(
        self, query: str, detected_domain: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Phát hiện văn bản hết hiệu lực có liên quan đến câu hỏi theo cách động.
        Không hardcode mã thủ tục — đối chiếu bigram/từ viết tắt đặc trưng của thủ tục cũ.
        """
        if not self.expired_procedures:
            return []

        norm_q = normalize_text(query)
        q_words = [w for w in norm_q.split() if len(w) > 1 or w.isdigit()]
        q_features = {f"{q_words[i]}_{q_words[i + 1]}" for i in range(len(q_words) - 1)}
        q_features.update(w for w in q_words if w in _DISTINCTIVE_ACRONYMS)

        if not q_features:
            return []

        relevant: List[Dict[str, Any]] = []
        for proc, sig_tokens in zip(self.expired_procedures, self._expired_signature_tokens):
            info = proc["ma_va_ten_thu_tuc"]
            if detected_domain and detected_domain != info["phan_nhom"]:
                continue
            if q_features & sig_tokens:
                relevant.append(proc)

        return relevant

    # ── Core Retrieval ──────────────────────────────────────────────────────────

    def retrieve_hybrid(
        self,
        query: str,
        top_k: int = 3,
        phan_nhom: Optional[str] = None,
        linh_vuc: Optional[str] = None,
        cap_tham_quyen: Optional[str] = None,
        giai_doan_to_tung: Optional[str] = None,
        only_active: bool = True,
        effective_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Thực hiện Hybrid Search kết hợp Rank-BM25 và ChromaDB Vector Store
        thông qua thuật toán Reciprocal Rank Fusion (RRF), hiệu chuẩn thang điểm [0.0, 1.0].
        """
        start_time = time.perf_counter()
        routing_info = rewrite_query_and_route(query, preferred_domain=phan_nhom)
        rewritten_query = routing_info["rewritten_query"]
        detected_domain = routing_info["detected_domain"]

        # ── BM25 Scoring ───────────────────────────────────────────────────────
        query_tokens = tokenize_vietnamese(rewritten_query)
        bm25_raw_scores = self.bm25.get_scores(query_tokens)

        # Normalize BM25
        raw_max = (
            float(max(bm25_raw_scores))
            if len(bm25_raw_scores) > 0 and float(max(bm25_raw_scores)) > 0
            else 1.0
        )
        has_legal_expansion = bool(routing_info.get("matched_expansions"))
        idf_scale_floor = 16.0 * (1.0 + 0.55 * math.log(max(1.0, len(self.raw_procedures) / 40.0)))
        norm_denom = raw_max if has_legal_expansion else max(raw_max, idf_scale_floor)
        bm25_norm_scores = [float(min(1.0, s / norm_denom)) for s in bm25_raw_scores]

        # ── Vector Scoring ─────────────────────────────────────────────────────
        vector_scores_map = query_chroma_scores(
            self.chroma_collection,
            rewritten_query,
            n_results=len(self.raw_procedures),
        )
        has_vector = bool(vector_scores_map)

        # ── Metadata Filter + Build Ranked Lists ───────────────────────────────
        bm25_candidates: List[Tuple[str, float]] = []
        vec_candidates: List[Tuple[str, float]] = []
        bm25_by_id: Dict[str, float] = {}

        for idx, proc in enumerate(self.raw_procedures):
            if not passes_metadata_filter(
                proc,
                phan_nhom=phan_nhom,
                linh_vuc=linh_vuc,
                cap_tham_quyen=cap_tham_quyen,
                giai_doan_to_tung=giai_doan_to_tung,
                only_active=only_active,
                effective_date=effective_date,
            ):
                continue

            ma_tt = proc["ma_va_ten_thu_tuc"]["ma_thu_tuc"]
            bm25_s = bm25_norm_scores[idx]
            bm25_by_id[ma_tt] = bm25_s
            bm25_candidates.append((ma_tt, bm25_s))
            if has_vector:
                vec_candidates.append((ma_tt, vector_scores_map.get(ma_tt, 0.0)))

        bm25_ranked = sorted(bm25_candidates, key=lambda x: x[1], reverse=True)
        vec_ranked = (
            sorted(vec_candidates, key=lambda x: x[1], reverse=True)
            if has_vector
            else []
        )

        eff_bm25_w = self.bm25_weight if has_vector else 1.0
        eff_vec_w = self.vector_weight if has_vector else 0.0

        # ── Reciprocal Rank Fusion (RRF) chuẩn hóa về thang [0.0, 1.0] ─────────
        rrf_scores = _reciprocal_rank_fusion(
            bm25_ranked,
            vec_ranked,
            bm25_weight=eff_bm25_w,
            vector_weight=eff_vec_w,
        )
        max_rrf_theoretical = (eff_bm25_w + eff_vec_w) / (_RRF_K + 1.0) or 1.0

        # Dựng danh sách kết quả kết hợp RRF rank + cường độ tín hiệu thực tế
        q_lower = rewritten_query.lower()
        bm25_score_map = dict(bm25_candidates)
        all_scored: List[Dict[str, Any]] = []
        for ma_tt, _ in bm25_candidates:
            proc = self.procedures_by_id.get(ma_tt)
            if proc is None:
                continue
            bm25_s = bm25_score_map.get(ma_tt, 0.0)
            vec_s = vector_scores_map.get(ma_tt, 0.0) if has_vector else 0.0
            rrf_raw = rrf_scores.get(ma_tt, 0.0)
            rrf_scaled = min(1.0, rrf_raw / max_rrf_theoretical)
            evidence = max(bm25_s, vec_s)
            raw_weighted = eff_bm25_w * bm25_s + eff_vec_w * vec_s
            hybrid_s = 0.5 * (rrf_scaled * evidence) + 0.5 * raw_weighted

            # Điểm thưởng khớp mã thủ tục / số hiệu điều luật trong câu hỏi
            if ma_tt.lower() in q_lower:
                hybrid_s = min(1.0, hybrid_s + 0.25)

            all_scored.append(
                {
                    "procedure": proc,
                    "ma_thu_tuc": ma_tt,
                    "ten_thu_tuc": proc["ma_va_ten_thu_tuc"]["ten_thu_tuc"],
                    "hybrid_score": round(hybrid_s, 4),
                    "rrf_score": round(rrf_raw, 6),
                    "bm25_score": round(bm25_s, 4),
                    "vector_score": round(vec_s, 4),
                }
            )

        all_scored.sort(key=lambda x: (x["hybrid_score"], x["rrf_score"]), reverse=True)
        top_results = rerank_candidates(rewritten_query, all_scored, top_k=top_k)

        # ── Phát hiện văn bản hết hiệu lực (Động) ─────────────────────────────
        expired_alerts = self._get_relevant_expired_alerts(query, detected_domain)

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "routing_info": routing_info,
            "results": top_results,
            "expired_alerts": expired_alerts,
            "latency_ms": latency_ms,
        }


_DEFAULT_RETRIEVER: Optional[RetrieverAgent] = None


def get_retriever_agent() -> RetrieverAgent:
    """Lấy thực thể RetrieverAgent dùng chung (Singleton)."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = RetrieverAgent()
    return _DEFAULT_RETRIEVER


def reset_retriever_agent() -> RetrieverAgent:
    """Làm mới nóng RetrieverAgent dùng chung sau khi đồng bộ/nạp thủ tục mới."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = RetrieverAgent()
    else:
        _DEFAULT_RETRIEVER.reload()
    return _DEFAULT_RETRIEVER
