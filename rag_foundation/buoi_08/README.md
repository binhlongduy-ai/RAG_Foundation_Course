# Advanced RAG cho Tài liệu Pháp lý: Hybrid Search và Reranking (Buổi 08)

Project triển khai kiến trúc **Advanced RAG chuyên sâu cho tài liệu pháp lý tiếng Việt**, nâng cấp riêng tầng Retrieval từ Semantic-only (Buổi 07) thành **Multi-stage Retrieval Pipeline**: **BM25 Lexical Search + Gemini Semantic Search $\rightarrow$ Reciprocal Rank Fusion (RRF) $\rightarrow$ Multilingual Cross-Encoder Reranker $\rightarrow$ Grounding Generation**.

---

## 1. Mục tiêu & Sự khác biệt giữa Buổi 07 và Buổi 08

| Đặc điểm | Buổi 07 (Semantic RAG Baseline) | Buổi 08 (Advanced RAG Pipeline) |
|---|---|---|
| **Chiến lược Tìm kiếm** | Đơn nhánh (Single-branch) Semantic Vector Search với Gemini Embedding. | Multi-stage Hybrid Search kết hợp Lexical (BM25) và Semantic (ChromaDB). |
| **Tra cứu Điều/Khoản & Số hiệu** | Dễ bỏ sót khi câu hỏi chứa từ khóa chính xác (`Điều 7`, `Thông tư 02`) nhưng khoảng cách vector lớn. | **BM25 Okapi** bắt chính xác 100% số Điều/Khoản, số hiệu và thuật ngữ pháp lý thô. |
| **Dung hợp Thứ hạng (Fusion)** | Không có. | **Reciprocal Rank Fusion (RRF)** hợp nhất ranks từ BM25 và Semantic mà không bị lệch thang đo (score scale). |
| **Tinh chỉnh Thứ hạng (Reranking)** | Không có. | **Cross-Encoder Model** (`BAAI/bge-reranker-v2-m3`) chấm tương quan trực tiếp cặp `(Question, Document)`. |
| **Chẩn đoán & So sánh UI** | Form hỏi đáp cơ bản. | Dashboard 4 Tabs hiển thị so sánh thứ hạng 4 modes (`BM25`, `Semantic`, `Hybrid`, `Hybrid+Rerank`), trace latency và rank movement. |

---

## 2. Kiến trúc Hệ thống (System Architecture)

```text
                               ┌→ BM25 Lexical Candidates (K=20) ──────┐
Question → Tokenize (NFC) ─────┤                                        ├→ RRF Rank Fusion (K=60)
                               └→ Gemini Semantic Candidates (K=20) ───┘
                                                                           ↓
                                                                Cross-Encoder Reranker
                                                                 (bge-reranker-v2-m3)
                                                                           ↓
                                                          Final Evidence (K=5) → Grounding LLM
```

---

## 3. Cấu trúc Project

```text
rag_foundation/buoi_08/
├── SPEC_buoi_08.md             # Độc lập specification hợp đồng hệ thống
├── README.md                   # Tài liệu hướng dẫn sử dụng và kiến trúc
├── requirements.txt            # Dependency trực tiếp
├── .env.example                # Template cấu hình biến môi trường
├── .gitignore                  # Git ignore rules
├── rag.py                      # Bản sao baseline RAG từ Buổi 07
├── advanced_rag.py             # Pipeline Advanced RAG (BM25, Semantic, RRF, Reranker, Query, Compare)
├── evaluate.py                 # Evaluator script đánh giá offline dataset
├── app.py                      # Streamlit Dashboard 4 Tabs
├── eval/
│   └── questions.json          # Tập câu hỏi benchmark nghiệm thu
├── tests/
│   ├── __init__.py
│   ├── fixtures/
│   │   └── chunks_advanced_sample.json # Sample chunks dữ liệu test offline
│   ├── test_bm25.py            # Unit tests cho BM25 Lexical Tokenizer & Search
│   ├── test_semantic.py        # Unit tests cho Semantic Candidate Search
│   ├── test_hybrid.py          # Unit tests cho Reciprocal Rank Fusion (RRF)
│   ├── test_rerank.py          # Unit tests cho Cross-Encoder Reranker
│   ├── test_answer_pipeline.py # Unit tests cho Answer Pipeline & Citation Gating
│   └── test_evaluator.py       # Unit tests cho các chỉ số đánh giá (Recall, MRR, nDCG)
├── reports/                    # Chứa báo cáo đánh giá JSON xuất ra
└── storage/                    # Thư mục lưu cache Hugging Face models và ChromaDB
```

---

## 4. Thiết lập Môi trường & Cấu hình

### B1. Kích hoạt Virtual Environment (Dùng lại `.venv` Buổi 05)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m pip install -r rag_foundation/buoi_08/requirements.txt
```

### B2. Cấu hình `.env`
Tạo file `.env` tại `rag_foundation/buoi_08/.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_EMBEDDING_DIM=768
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
RAG_MAX_DISTANCE=0.45
BM25_CANDIDATES=20
SEMANTIC_CANDIDATES=20
RRF_K=60
RRF_BM25_WEIGHT=1.0
RRF_SEMANTIC_WEIGHT=1.0
RERANK_CANDIDATES=20
FINAL_TOP_K=5
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_MAX_LENGTH=512
RERANK_BATCH_SIZE=4
RERANK_MIN_SCORE=0.50
RERANK_DEVICE=auto
```

> ⚠️ **CẢNH BÁO TÀI NGUYÊN RERANKER**: Model Cross-Encoder `BAAI/bge-reranker-v2-m3` có kích thước file xấp xỉ **2.2 GB**. Việc tải về diễn ra lần đầu tiên khi chạy lệnh `rerank` hoặc `query`. Cần có kết nối Internet ổn định, tối thiểu 4GB RAM trống và đĩa cứng còn đủ bộ nhớ.

---

## 5. Danh mục Lệnh CLI (Commands Guide)

Tất cả lệnh CLI chạy thông qua file `advanced_rag.py`:

### 1. Kiểm tra trạng thái hệ thống (Read-only)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py status --strategy hierarchical
```

### 2. Chuẩn bị Semantic Index (Tạo ChromaDB)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py prepare-semantic --strategy hierarchical
```

### 3. Truy vấn BM25 Lexical
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py bm25 --strategy hierarchical --question "Điều 7 quy định gì?"
```

### 4. Truy vấn Hybrid Search (RRF)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py hybrid --strategy hierarchical --question "Điều 7 quy định gì?"
```

### 5. Truy vấn Hybrid Search + Rerank
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py rerank --strategy hierarchical --question "Điều 7 quy định gì?"
```

### 6. Truy vấn Sinh Câu Trả Lời (Advanced RAG Answer)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py query --mode hybrid_rerank --strategy hierarchical --question "Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?"
```

### 7. So sánh Thứ hạng между 4 Modes (Không gọi Generation)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/advanced_rag.py compare --strategy hierarchical --question "Khách hàng gặp khó khăn tài chính được gia hạn trả nợ thế nào?"
```

---

## 6. Kiểm thử Offline & Đánh giá (Testing & Evaluation)

### Chạy toàn bộ Unittests (Offline 100%, không cần API/Model)
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m unittest discover -s rag_foundation/buoi_08/tests -v
```

### Chạy Evaluator đánh giá tập Benchmark
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_08/evaluate.py --strategy hierarchical --k 5
```

### Chạy giao diện Streamlit Dashboard
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run rag_foundation/buoi_08/app.py
```

---

## 7. Giải thích Thang đo & Chỉ số Kỹ thuật

1. **BM25 Score**: Điểm trùng khớp từ khóa (Lexical matching). Điểm càng **cao** thể hiện tài liệu chứa chính xác các từ khóa/số hiệu cần tìm.
2. **Cosine Distance**: Khoảng cách ngữ nghĩa giữa câu hỏi và chunk vector. Giá trị càng **nhỏ** (gần `0.0`) nghĩa là ngữ nghĩa càng đồng dạng.
3. **RRF Score**: Điểm hợp nhất vị trí thứ hạng Reciprocal Rank Fusion:
   $$\text{rrf\_score} = \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}} + \frac{w_{\text{semantic}}}{k + \text{rank}_{\text{semantic}}}$$
   Điểm càng **cao** thể hiện tài liệu đứng vị trí cao ở cả 2 nhánh.
4. **Rerank Score**: Điểm số chấm bởi Cross-Encoder model đã được chuẩn hóa qua hàm Sigmoid $\in [0, 1]$. *(Lưu ý: Đây là điểm chuẩn hóa độ tương quan của model, không coi là xác suất đúng).*
5. **Candidate K vs Final K**: `BM25_CANDIDATES` và `SEMANTIC_CANDIDATES` (ví dụ: 20) là số lượng ứng viên rộng lấy ở tầng đầu. `RERANK_CANDIDATES` (ví dụ: 20) là số ứng viên đưa vào Cross-Encoder. `FINAL_TOP_K` (ví dụ: 5) là số lượng tài liệu tinh chỉnh cuối cùng đưa vào Prompt sinh câu trả lời.

---

## 8. Đánh giá Chỉ số Benchmark & Giới hạn Gold Labels

Các chỉ số được tính toán tại `evaluate.py`:
- **Recall@K**: Tỷ lệ tìm thấy các chunk đáp án chuẩn trong top K.
- **MRR@K (Mean Reciprocal Rank)**: Thứ hạng nghịch đảo trung bình của chunk đáp án chuẩn đầu tiên xuất hiện.
- **nDCG@K (Normalized Discounted Cumulative Gain)**: Chỉ số đo lường chất lượng sắp xếp thứ hạng có tính đến vị trí giảm dần.

> ⚠️ **Giới hạn Gold Labels**: Tập câu hỏi `eval/questions.json` có chứa các câu hỏi được gắn cờ `needs_human_review: true`. Báo cáo đánh giá sẽ đưa ra cảnh báo chính thức và **không** tuyên bố mode thắng tuyệt đối cho đến khi toàn bộ gold labels được thẩm định bởi chuyên gia pháp lý.

---

## 9. Bộ Câu hỏi So sánh Đánh giá Thủ công (Manual Comparison Suite)

Dưới đây là 4 câu hỏi đại diện cho 4 kịch bản pháp lý thực tế để so sánh trên CLI/UI:

| Kịch bản | Câu hỏi kiểm thử | Mode kỳ vọng nổi bật |
|---|---|---|
| **A. Exact Legal Reference** | `Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?` | `BM25` / `Hybrid` bắt đúng Điều 7 |
| **B. Paraphrase Semantic** | `Khách hàng gặp khó khăn có thể được điều chỉnh kỳ hạn trả nợ ra sao?` | `Semantic` / `Hybrid_Rerank` hiểu ý định |
| **C. Multi-concept** | `Phân loại nợ và trích lập dự phòng được thực hiện như thế nào?` | `Hybrid_Rerank` kết hợp đa khái niệm |
| **D. Out-of-scope** | `Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?` | Cả 4 modes không vượt confidence gate |

---

## 10. Xử lý Lỗi Thường gặp (Troubleshooting)

1. **Lỗi `RerankerUnavailableError` hoặc tải model chậm**:
   - Model `BAAI/bge-reranker-v2-m3` nặng ~2.2GB. Kiểm tra kết nối mạng hoặc thử chạy lại lệnh `rerank` CLI để tiếp tục tải.
2. **CPU chạy reranker bị chậm**:
   - Đặt `RERANK_BATCH_SIZE=2` hoặc `RERANK_CANDIDATES=10` trong file `.env` để giảm tải cho CPU.
3. **Lỗi `ValueError: Semantic collection ... chưa tồn tại`**:
   - Chạy lệnh `python advanced_rag.py prepare-semantic --strategy hierarchical` để tạo ChromaDB trước khi truy vấn semantic/hybrid.

---

## 11. Miễn trừ Tách biệt Trách nhiệm (Legal Disclaimer)

> ⚠️ **Tuyên bố miễn trừ trách nhiệm**: Phần mềm này được xây dựng cho mục đích nghiên cứu thử nghiệm kỹ thuật RAG (Retrieval-Augmented Generation). Câu trả lời tạo bởi hệ thống **KHÔNG PHẢI** là văn bản tư vấn pháp lý chính thức và không có giá trị thay thế ý kiến chuyên môn của Luật sư hay Cơ quan nhà nước có thẩm quyền.
