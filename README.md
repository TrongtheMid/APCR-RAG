# APCR-RAG — Administrative & Penal Criminal RAG

> **Hệ thống Multi-Agent RAG Tư vấn Thủ tục Hành chính Công và Tố tụng Hình sự**  
> **Học phần:** INT 3507 2 — Các vấn đề hiện đại của Công nghệ Thông tin  
> **Giảng viên hướng dẫn:** TS. Nghiêm Nguyễn Việt Dũng  
> **Nhóm 9:** Phạm Đức Trọng (24020334) · Vũ Gia Anh Đức (24020082) · Nguyễn Hữu Hải Long (24020208)

---

## 1. Tổng quan & Giá trị cốt lõi

**APCR-RAG** giải quyết 4 điểm nghẽn kinh điển của Single-Agent RAG truyền thống trong bài toán pháp lý (ảo giác mức lệ phí/thời hạn, đứt gãy thành phần hồ sơ do fixed-size chunking, nhầm lẫn cấp thẩm quyền và thiếu cơ chế tự kiểm chứng) bằng:

1. **Lược đồ Hồ sơ 6 Trường JSON Chuẩn hóa (`ProcedureRecord`)** kết hợp **Siêu dữ liệu Thời gian (Temporal Metadata)** (`ĐANG HIỆU LỰC` / `HẾT HIỆU LỰC`, `ngay_hieu_luc`, `van_ban_thay_the`) trên **100 thủ tục chuẩn hóa từ Cổng Dịch vụ công Quốc gia & BLTTHS** (`80` Thủ tục hành chính công, `20` Tố tụng hình sự; `98` đang hiệu lực, `2` hết hiệu lực; `115` căn cứ pháp lý qua `18` lĩnh vực).
2. **Kiến trúc Đa tác tử (Multi-Agent RAG)** điều phối trên **LangGraph `StateGraph`** kèm **Intent Router** (`greeting`, `services`, `followup_freeform`, `legal_qa`), chế độ **Streaming tiến trình từng Agent** và **Hội thoại đa lượt (`chat_history`)**:
   - **Agent 1 — Retriever Agent (`src/retriever/`):** Tách từ tiếng Việt (`pyvi`), viết lại câu hỏi & định tuyến miền (Hành chính vs Tố tụng Hình sự), lọc metadata thời gian, Hybrid Search (`Rank-BM25 + ChromaDB Vector Store`) kết hợp **RRF có trọng số** (`BM25_WEIGHT` / `VECTOR_WEIGHT`) và **Reranker (`LightweightLegalReranker` / `BAAI/bge-reranker-v2-m3`)**.
   - **Agent 2 — Consultant Agent (`src/consultant/`):** Hàng rào từ chối chủ động (`Deterministic Refusal`), hỏi ngược làm rõ (`Clarifier`), lập luận 4 bước chuẩn **IRAC** (*Issue – Rule – Application – Conclusion*), tự hiệu chỉnh (`Self-Revision Loop`, tối đa 2 vòng), đồ thị liên thủ tục `NetworkX` và xuất biểu mẫu `.docx` điền sẵn (`ProcedureFormGenerator`).
   - **Agent 3 — Judge / Critic Agent (`src/judge/` — 2 Lớp nâng cấp):**
     - **Lớp 1 (Deterministic Code + Anti-Contradiction Regex):** Đối soát tuyệt đối mã thủ tục, điều luật, biểu mẫu, lệ phí, thời hạn trên cả `CitationMetadata` **lẫn bóc tách Regex trực tiếp từ phần văn xuôi IRAC** để chặn mâu thuẫn giữa metadata và nội dung tư vấn.
     - **Lớp 2 (General Claim-Level Semantic Critic):** Tách `dieu_kien_bat_buoc` thành các mệnh đề nguyên tử (atomic claims), đối soát độ phủ mệnh đề, cực tính mệnh đề cấm/miễn phí/hết hiệu lực, phân cấp thẩm quyền và giai đoạn tố tụng trên mọi thủ tục.
3. **Pipeline Tự động hóa Nguồn Chính thống (`src/ingestion/`):**
   - Thu thập công khai từ **Cổng Văn bản Chính phủ** (`vanban.chinhphu.vn` + PDF ký số `datafiles.chinhphu.vn`) và **Công báo Chính phủ** (`congbao.chinhphu.vn`) qua cả giao diện Web và CLI (`src/ingestion/sync_cli.py`).
   - Trích xuất PDF qua `pypdf` kèm fallback OCR cho PDF scan bằng **Gemini Multimodal**, phát hiện văn bản mới thay thế/bãi bỏ quy định cũ (`UPDATE_EXPIRY`), kiểm duyệt qua **Staging Queue** có sao lưu tự động và làm mới nóng `RetrieverAgent`.
4. **Giao diện Web Chatbot (Streamlit — Tông Đỏ & Trắng, 4 Phân hệ):**
   - **Trò chuyện Pháp lý:** Hội thoại tự nhiên có thanh lịch sử trò chuyện lưu bền vững (`data/.apcr_chat_sessions.json`), chip chọn nhanh khi `Clarifier` hỏi ngược làm rõ, ngăn chi tiết IRAC / Judge / Đồ thị liên thông `NetworkX` (`streamlit-agraph`) và hộp thoại điền xuất đơn `.docx` ngay trong chat.
   - **Tra cứu Văn bản (BM25):** Tìm kiếm tức thì Zero-LLM kèm tô sáng từ khóa và tạo biểu mẫu `.docx`.
   - **Cảnh báo & Benchmark:** 10 Cảnh báo Hiểu nhầm Pháp lý phổ biến và Dashboard thực nghiệm 3 bộ kiểm thử (**Blind Test Mù 300 câu**, **Hồi quy 300 câu** và **Bộ lõi 50 câu**) / Ablation Study.
   - **Đồng bộ Nguồn Chính thống:** Gồm 3 tab (*Thu thập từ Cổng Chính phủ*, *Nạp từ URL / Tải tệp PDF*, *Hàng đợi Kiểm duyệt Staging*).

---

## 2. Sơ đồ Kiến trúc Multi-Agent

```mermaid
flowchart LR
    Q(["Câu hỏi người dân + Lịch sử"]) --> IR["Intent Router"]
    IR -->|"greeting / services / followup_freeform"| CONV(["Phản hồi hội thoại tự nhiên"])
    IR -->|"legal_qa"| R["1. Retriever Agent<br/>Query Rewriting · Metadata Filter · Hybrid RRF + Reranker"]
    R --> C["2. Consultant Agent<br/>Refusal Guard · Clarifier · Lập luận IRAC"]
    C -->|"Ngoài phạm vi / Không đủ điểm"| REF(["Từ chối an toàn"])
    C -->|"Thiếu dữ kiện"| CL(["Hỏi ngược làm rõ + Chip gợi ý"])
    C -->|"Đủ dữ kiện"| J["3. Judge Agent 2 Lớp<br/>L1: Exact Match + Anti-Contradiction Regex<br/>L2: Claim-Level Semantic Critic"]
    J -->|"PASS"| OUT(["Trả kết quả IRAC + Đồ thị + DOCX"])
    J -->|"FAIL & vòng <= 2"| C
    J -->|"Quá 2 vòng"| FB(["Fallback Cảnh báo An toàn"])
```

---

## 3. Cấu trúc Mã nguồn (Clean & Modular Architecture)

```text
├── .streamlit/
│   └── config.toml               # Cấu hình theme Đỏ - Trắng cho Streamlit
├── app_streamlit.py              # Giao diện Chatbot 4 phân hệ (Chat, BM25, Cảnh báo & Benchmark, Đồng bộ)
├── data/
│   ├── data_procedures.json         # 100 thủ tục chuẩn hóa 6 trường (80 HC DVCQG, 20 HS BLTTHS; 98 hiệu lực, 2 hết hiệu lực)
│   ├── blind_test_300_questions.json # 300 câu Kiểm thử Mù Khó (phủ 98/98 thủ tục hiệu lực · 90% nhiều điều kiện & gài bẫy · 0% trùng lặp)
│   ├── benchmark_300_questions.json # 300 câu hỏi Kiểm thử Hồi quy chuẩn luật (150 Hành chính, 150 Hình sự)
│   ├── benchmark_50_questions.json  # Tập con 50 câu kiểm thử nhanh (25 Hành chính, 25 Hình sự)
│   └── chroma_db/                   # Vector store bền vững (ChromaDB)
├── src/
│   ├── core/                     # Cấu hình trung tâm (config.py) & LLM Factory (Gemini + Ollama + Fallback)
│   ├── schemas/                  # Pydantic Schemas (ProcedureRecord, IRACOutput, JudgeVerificationResult, Benchmark)
│   ├── retriever/                # [Nguyễn Hữu Hải Long] Tokenizer (pyvi), Query Rewriter, Filter, BM25, Vector, RRF, Reranker
│   ├── consultant/               # [Vũ Gia Anh Đức] Prompts, Refusal, Clarifier, Conversational Advisor, IRAC, Graph (NetworkX), Form DOCX
│   ├── baseline/                 # [Vũ Gia Anh Đức] Fixed-size Chunker & Single-Agent Baseline đối chứng
│   ├── judge/                    # [Phạm Đức Trọng] Layer 1 Regex Cross-check, Layer 2 Claim-level Critic, 10 Misconceptions
│   ├── workflow/                 # [Phạm Đức Trọng] Intent Router, LangGraph StateGraph, Edges, Streaming Orchestrator
│   ├── evaluation/               # [Phạm Đức Trọng] Benchmark 300 câu chuẩn luật, Ablation Study 4 cấu hình, Confusion Matrix, RAGAS
│   ├── ingestion/                # Pipeline thu thập nguồn chính thống (vanban/congbao.chinhphu.vn), PDF/OCR, Staging, sync_cli.py
│   └── *_agent.py / langgraph_workflow.py / schema.py # Lớp facade tương thích ngược cho các module trong src/
├── tests/                        # 51 unit test tự động (Judge, Consultant, Clarifier, Chatbot, Ingestion, Reranker, 100 TT & 600-Q Audit)
├── requirements.txt
└── .env.example
```

---

## 4. Hướng dẫn Cài đặt & Chạy Hệ thống

### 4.1. Cài đặt môi trường
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4.2. Cấu hình biến môi trường (`.env`)
Sao chép `.env.example` thành `.env` và tùy chỉnh theo chế độ mong muốn:

- **Chế độ Google Gemini (mặc định `LLM_PROVIDER=auto`):** Điền `GOOGLE_API_KEY` (Google AI Studio) và `GEMINI_MODEL=gemini-3.5-flash-lite`. Nếu bỏ trống API key, hệ thống tự động vận hành ở chế độ **Deterministic Fallback Offline** mượt mà để demo không cần mạng.
- **Chế độ Local LLM qua Ollama (`LLM_PROVIDER=ollama` hoặc `OLLAMA_ENABLED=true`):** Cấu hình `OLLAMA_BASE_URL=http://localhost:11434` và `OLLAMA_MODEL=qwen2.5:7b` (hoặc `vistral`).
- **Chế độ Tất định hoàn toàn (`LLM_PROVIDER=none`):** Ép tắt LLM ngoài để tái lập benchmark tất định hoặc chạy offline tốc độ cao.
- **Tùy chọn Embedding & Reranker nặng:** Mặc định `USE_LIGHTWEIGHT_EMBEDDING=true` và `USE_CROSS_ENCODER_RERANKER=false` để khởi động nhanh; có thể chuyển sang `BAAI/bge-m3` và `BAAI/bge-reranker-v2-m3` khi có GPU/tài nguyên phù hợp.

### 4.3. Khởi chạy Giao diện Web & CLI Đồng bộ Nguồn
```bash
# 1. Khởi chạy giao diện Streamlit (http://localhost:8501)
streamlit run app_streamlit.py

# 2. (Tùy chọn) Đồng bộ văn bản từ Cổng Chính phủ vào Staging Queue qua CLI
python -m src.ingestion.sync_cli --keyword "thủ tục hành chính" --limit 3
# Thêm --no-llm nếu muốn chạy bóc tách Regex ngoại tuyến
```

### 4.4. Chạy Kiểm thử Tự động & Thực nghiệm Benchmark
```bash
# Chạy bộ kiểm thử tự động (51 unit tests: kiểm định 100 thủ tục DVCQG/BLTTHS + 300 câu hồi quy + 300 câu mù độc lập)
python -m unittest discover -s tests -v

# Chạy đánh giá trên Tập Kiểm thử Mù độc lập 300 câu (Blind Test trên kho 100 thủ tục):
# Windows PowerShell:
$env:LLM_PROVIDER="none"; python -c "import json; from src.evaluation import run_full_benchmark_evaluation; print(json.dumps(run_full_benchmark_evaluation('data/blind_test_300_questions.json'), indent=2, ensure_ascii=False))"

# Linux / macOS (bash):
LLM_PROVIDER=none python -c "import json; from src.evaluation import run_full_benchmark_evaluation; print(json.dumps(run_full_benchmark_evaluation('data/blind_test_300_questions.json'), indent=2, ensure_ascii=False))"
```

*(Lưu ý: Kho tri thức [data/data_procedures.json](data/data_procedures.json) hiện chứa **100 thủ tục chuẩn hóa 6 trường** — gồm **80 Thủ tục Hành chính công** đối chiếu từ Cổng Dịch vụ công Quốc gia `dichvucong.gov.vn` và **20 Thủ tục Tố tụng hình sự** theo BLTTHS 2015 / BLHS 2015, phủ 18 lĩnh vực với **115 căn cứ pháp lý**, trong đó 98 thủ tục đang hiệu lực và 2 quy định hết hiệu lực làm bẫy kiểm chứng.)*

---

## 5. Kết quả Thực nghiệm Định lượng (Kho 100 Thủ tục · Hard Blind Test 300 câu · Live Gemini)

Để tránh hiện tượng đánh giá quá khớp (*overfitting*) và tránh các chỉ số `100%` thiếu thực tế, dự án thiết kế **kiểm thử 2 tầng tách biệt hoàn toàn (tổng 600 câu chuẩn luật, 0% trùng lặp)** chạy trên kho **100 thủ tục**:
1. **Tập Kiểm thử Mù Khó độc lập 300 câu (`data/blind_test_300_questions.json`) — Đánh giá tổng quát hóa khắc nghiệt:** Gồm **150 câu Hành chính + 150 câu Tố tụng hình sự**, **phủ toàn diện 98/98 thủ tục đang hiệu lực (100% kho hiệu lực)**, trong đó nén **90% là ca khó & gài bẫy** (`30` Tra cứu đơn · `139` Tình huống nhiều điều kiện · `131` Câu hỏi gài bẫy) viết bằng khẩu ngữ đời thường, từ lóng, giao thoa miền HC↔HS và mã chuyển tiếng Anh. Hệ thống được **đóng băng hoàn toàn** (không tinh chỉnh mã nguồn theo tập mù).
2. **Tập Kiểm thử Hồi quy 300 câu (`data/benchmark_300_questions.json`) — Đánh giá độ ổn định:** Gồm **150 câu Hành chính + 150 câu Tố tụng hình sự** đối soát tự động 1-1 với văn bản luật.
3. **Kiểm định truy hồi 60 thủ tục DVCQG/BLTTHS mở rộng:** Đạt `Title Precision@1 = 60/60 (100.0%)` và `Recall@3 = 60/60 (100.0%)`.

### 5.1. Ablation Study 4 cấu hình trên Tập Kiểm thử Mù Khó 300 câu (98/98 thủ tục hiệu lực — Hệ thống đóng băng)

| Cấu hình hệ thống | Precision@1 | Recall@3 | Faithfulness (Phí + Hạn) | Hallucination Rate | Claim Coverage | Latency TB (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Single-Agent Baseline (Fixed Chunking) | 11.00% | 11.00% | 34.00% | 66.00% | 22.10% | 5.25 |
| 2. BM25-Only (Không Rewriter, Không Judge) | 88.00% | 96.67% | 88.00% | 12.00% | 88.00% | 28.83 |
| 3. Hybrid + IRAC (Không có Judge 2 Lớp) | 85.00% | 95.67% | 50.67% | 49.33% | 45.60% | 24.72 |
| **4. Full APCR-RAG (Hybrid + IRAC + Judge 2 Lớp — 100 TT)** | **84.00%** | **95.67%** | **89.33%** | **10.67%** | **84.00%** | **26.22** |

- **Domain Routing Confusion Matrix (Hard Blind Test 300 câu · Tự động định tuyến không gợi ý miền):** Định tuyến đúng **146/150** Hành chính (nhầm sang Hình sự: `4`) và **133/150** Tố tụng hình sự (nhầm sang Hành chính: `17`) → **Accuracy = 93.00% (`279/300`)**, **Precision(HC) = 89.57%**, **Recall(HC) = 97.33%**, **F1(HC) = 93.29%**. 21 ca nhầm miền xuất phát từ giao thoa từ khóa thực tế (*"trình báo mất hộ chiếu"*, *"bảo lãnh thẻ tạm trú"*, *"cấm đi khỏi nơi cư trú"* trùng cụm *"cư trú/tạm trú"*).
- **Phân tích lỗi thực tế (Error Analysis trên 48/300 ca chưa đạt Top-1 của Full APCR-RAG — 10.67% ảo giác thật):**
  1. *Đổi thứ hạng giữa các thủ tục anh em trong Top-3 — `SIBLING_RANK_SWAP_R3_HIT` (`32/48` ca = `66.7%`, đều đã nằm trong Top-3 nên `R@3 = 95.67%`):* Bộ Query Rewriter dựa trên luật mở rộng từ khóa có thiên lệch nhẹ (*over-expansion bias*) ưu tiên các thủ tục cha trong nhóm 38 thủ tục gốc khi câu khẩu ngữ hỏi vào các nhánh con chuyên biệt mới bổ sung (vd: `BLIND-HC-001` nhận cha con `TTHC-HT-08` bị `TTHC-HT-01` đẩy xuống hạng 2; `BLIND-HC-007` đăng ký lại khai sinh `TTHC-HT-11` xếp sau `TTHC-HT-01`; `BLIND-HS-155..157` đăng ký bào chữa `TTHS-BC-078` xếp sau `TTHS-TGPL-007`). Phát hiện này lý giải khoa học vì sao `BM25-Only` nhỉnh nhẹ về `P@1` (`88.0%`) so với `Hybrid + Rewriter` (`85.0%`), trong khi **Judge 2 Lớp** vẫn kéo **Faithfulness của Full APCR-RAG lên dẫn đầu tuyệt đối (`89.33%`, giảm `-38.66 điểm %` ảo giác so với tắt Judge chỉ với `+1.50 ms` độ trễ)**.
  2. *Lọt ngoài Top-3 do khẩu ngữ, thực thể quốc gia mở & pha trộn tiếng Anh — `RETRIEVAL_MISS_OUT_OF_TOP3` (`12/48` ca = `25.0%`):* Các cách hỏi hoàn toàn không mang từ khóa văn bản luật như *"đổi tên không hợp phong thủy"* (`BLIND-HC-004`), *"giấy độc thân mua nhà"* (`BLIND-HC-109`), *"lấy chồng người Úc / vợ Singapore"* (`BLIND-HC-112`, `113`), *"tạm đình chỉ án tù bỏ trốn sang tỉnh khác"* (`BLIND-HS-202`).
  3. *Clarifier hỏi ngược bảo thủ để đảm bảo an toàn — `CLARIFIER_CONSERVATIVE` (`4/48` ca = `8.3%`, vd: `BLIND-HC-110`, `BLIND-HS-240`):* Hệ thống chủ động dừng hỏi lại thông tin nhân thân/thẩm quyền thay vì đoán liều, giải thích độ chênh `1.0 điểm %` giữa Cấu hình 3 (`85.0%`) và Cấu hình 4 (`84.0%`).

### 5.2. Kiểm thử Hồi quy 300 câu, Live Gemini (`gemini-3.5-flash-lite`) & Unit Tests
- **Tập Hồi quy 300 câu trên kho 100 thủ tục (`LLM_PROVIDER=none`):** Full APCR-RAG đạt `P@1 = 99.67%` (`299/300`), `R@3 = 100.0%`, `Faithfulness = 99.83%`, `Claim Coverage = 99.67%` (1 ca mất hộ chiếu chuyển sang thủ tục chuyên biệt mới `TTHC-HC-02`).
- **Đánh giá trên LLM thật (`gemini-3.5-flash-lite`, 50 câu đại diện):** Trong **Self-Revision Stress Test** gài lỗi cưỡng bức vòng 1 (50/50 ca), Judge bắt lỗi **100.0% (50/50)**, LLM thật tự sửa thành công **94.0% (47/50)** và `Fallback Warning` chặn an toàn **6.0% (3/50)** còn lại (`0%` ảo giác lọt ra ngoài); trên Hard Blind 300 tất định đạt `300/300` phát hiện & phục hồi (`32.85 ms`).
- **Bộ kiểm thử tự động (`python -m unittest discover -s tests -v`):** **51/51 tests passed (`OK`)**.

---

## 6. Mở rộng Tích hợp Chatbot đa kênh (Zalo OA / Telegram / API)

Toàn bộ lõi Multi-Agent của APCR-RAG được tách độc lập khỏi Streamlit, có thể bọc thành REST API hoặc Bot trên **Zalo OA / Telegram / Messenger** thông qua các điểm vào chính:

- `run_legal_multi_agent_workflow(query=..., chat_history=...)` hoặc `stream_legal_multi_agent_workflow(...)` trong `src/workflow/orchestrator.py`: nhận tin nhắn và lịch sử hội thoại theo `user_id`, trả về `LegalWorkflowState` (gồm `needs_clarification`, `clarification_candidates`, `irac_draft.direct_advice`, `primary_procedure`, `final_status`).
- `generate_procedure_docx_bytes(primary_procedure, user_data=...)` trong `src/consultant/form_generator.py`: tạo trực tiếp file `.docx` dạng bytes để gửi tệp đính kèm qua API của nền tảng nhắn tin.

---

## 7. Ảnh minh họa Giao diện Hệ thống

### 7.1. Trò chuyện Pháp lý (Multi-Agent RAG)
![Giao diện Trò chuyện Pháp lý APCR-RAG](docs/images/ui-chat.png)

### 7.2. Tra cứu Văn bản & Thủ tục (Zero-LLM BM25)
![Giao diện Tra cứu Văn bản BM25](docs/images/ui-search-bm25.jpg)

### 7.3. Cảnh báo Hiểu nhầm Pháp lý & Benchmark
![Giao diện Cảnh báo Hiểu nhầm và Benchmark](docs/images/ui-warnings-benchmark.png)
