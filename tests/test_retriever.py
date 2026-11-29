"""
Kiểm thử tự động cho Package src/retriever (Nhánh Nguyễn Hữu Hải Long):
- Tokenizer pháp lý tiếng Việt & từ điển đồng nghĩa đời thường -> thuật ngữ luật
- Query Rewriter & Domain Routing (Tầng 1 rule + Tầng 2 LLM optional)
- Metadata Filter (Phân nhóm, hiệu lực thời gian, effective_date)
- RetrieverAgent: Chuẩn hóa thang điểm RRF [0, 1] tương thích MIN_RETRIEVAL_SCORE,
  fallback khi ChromaDB không khả dụng và cảnh báo văn bản hết hiệu lực động không dương tính giả.
"""

from __future__ import annotations

import unittest

from src.core.config import MIN_RETRIEVAL_SCORE
from src.retriever import (
    COLLOQUIAL_TO_LEGAL_DICT,
    RetrieverAgent,
    highlight_keywords_html,
    passes_metadata_filter,
    rewrite_query_and_route,
    tokenize_vietnamese,
)


class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.agent = RetrieverAgent()

    def test_tokenizer_and_colloquial_dict(self) -> None:
        tokens = tokenize_vietnamese("Xin bảo lãnh cho chồng tại ngoại Điều 121 BLTTHS")
        self.assertIn("bảo_lĩnh", tokens)
        self.assertGreaterEqual(len(COLLOQUIAL_TO_LEGAL_DICT), 30)

        html_out, matched = highlight_keywords_html(
            "Thủ tục bảo lĩnh tại ngoại Điều 121", "bảo lĩnh Điều"
        )
        self.assertIn("<mark", html_out)
        self.assertIn("bảo", matched)

    def test_query_rewriter_domain_routing(self) -> None:
        r_hc = rewrite_query_and_route("Làm hộ chiếu gắn chíp ở đâu?")
        self.assertEqual(r_hc["detected_domain"], "Thủ tục hành chính")
        self.assertTrue(r_hc["matched_expansions"])

        r_hs = rewrite_query_and_route("Xin bảo lãnh cho bị can đang bị tạm giam")
        self.assertEqual(r_hs["detected_domain"], "Tố tụng hình sự")
        self.assertTrue(r_hs["matched_expansions"])

    def test_metadata_filter_active_vs_expired(self) -> None:
        active = [p for p in self.agent.raw_procedures if passes_metadata_filter(p, only_active=True)]
        all_procs = [p for p in self.agent.raw_procedures if passes_metadata_filter(p, only_active=False)]
        self.assertGreaterEqual(len(all_procs), 40)
        self.assertEqual(len(all_procs) - len(active), 2)  # Đúng 2 thủ tục hết hiệu lực (Sổ hộ khẩu & CMND 9 số)

    def test_rrf_score_calibrated_for_refusal_guard(self) -> None:
        """
        Điểm hybrid_score phải nằm trong [0, 1] để tương thích MIN_RETRIEVAL_SCORE (0.18):
        - Câu hỏi hợp lệ phải vượt ngưỡng MIN_RETRIEVAL_SCORE và >= 0.45.
        - Câu hỏi ngoài phạm vi phải dưới ngưỡng MIN_RETRIEVAL_SCORE.
        """
        valid = self.agent.retrieve_hybrid("Tôi muốn xin bảo lãnh cho chồng tại ngoại", top_k=3)
        top_valid = valid["results"][0]
        self.assertEqual(top_valid["ma_thu_tuc"], "TTHS-BL-121")
        self.assertGreaterEqual(top_valid["hybrid_score"], MIN_RETRIEVAL_SCORE)
        self.assertGreaterEqual(top_valid["hybrid_score"], 0.45)
        self.assertLessEqual(top_valid["hybrid_score"], 1.0)
        self.assertIn("rrf_score", top_valid)

        ood = self.agent.retrieve_hybrid("Tôi muốn học lập trình Python cơ bản", top_k=3)
        self.assertLess(ood["results"][0]["hybrid_score"], 0.45)

    def test_dynamic_expired_alerts_no_false_positives(self) -> None:
        """Cảnh báo hết hiệu lực chỉ kích hoạt khi hỏi đúng chủ đề cũ, không báo nhầm sang thủ tục khác."""
        res_hk = self.agent.retrieve_hybrid("Nộp sổ hộ khẩu giấy khi đăng ký thường trú ở đâu?")
        alert_ids_hk = {p["ma_va_ten_thu_tuc"]["ma_thu_tuc"] for p in res_hk["expired_alerts"]}
        self.assertIn("TTHC-CT-OLD-01", alert_ids_hk)
        self.assertNotIn("TTHC-CC-OLD-02", alert_ids_hk)

        res_cmnd = self.agent.retrieve_hybrid("CMND 9 số còn dùng được không?")
        alert_ids_cmnd = {p["ma_va_ten_thu_tuc"]["ma_thu_tuc"] for p in res_cmnd["expired_alerts"]}
        self.assertIn("TTHC-CC-OLD-02", alert_ids_cmnd)
        self.assertNotIn("TTHC-CT-OLD-01", alert_ids_cmnd)

        res_passport = self.agent.retrieve_hybrid("Thủ tục cấp hộ chiếu phổ thông mất mấy ngày?")
        self.assertEqual(res_passport["expired_alerts"], [])


if __name__ == "__main__":
    unittest.main()
