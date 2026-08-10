# SPECIFICATION — BUỔI 08: ADVANCED RAG (HYBRID SEARCH & RERANKING)

## 1. Workspace và Security
- **Workspace Scope**: Mọi mã nguồn, cấu hình, dữ liệu kiểm thử và kết quả đánh giá mới của Buổi 08 CHỈ được lưu giữ trong thư mục `rag_foundation/buoi_08/`.
- **Security & Privacy**:
  - Không hard-code hoặc in ra console/log bất kỳ secret key nào (ví dụ `GEMINI_API_KEY`).
  - `.env` và Chroma/HuggingFace storage được đưa vào `.gitignore` để tránh leak thông tin nhạy cảm.
  - Không gửi dữ liệu nhạy cảm hoặc prompt injection không kiểm soát tới dịch vụ bên ngoài.

## 2. Quan hệ với Buổi 05 và Buổi 07
- **Kế thừa Buổi 05**: Đọc trực tiếp dữ liệu chunk JSON đã được phân đoạn từ `rag_foundation/buoi_05/output/chunks/`. Tuyệt đối không thay đổi mã nguồn hay file output của Buổi 05.
- **Kế thừa Buổi 07**: Sao chép `rag.py` từ Buổi 07 sang `rag_foundation/buoi_08/rag.py` làm `Semantic Candidate Retriever` baseline. Độc lập hoàn toàn về runtime, `.env` và Chroma storage với Buổi 07. Không sửa bất kỳ file nào thuộc Buổi 07.

## 3. Data Contract
- Dữ liệu đầu vào phải tuân thủ chuẩn schema chunk của Buổi 07:
  - `chunk_id`: `str` không rỗng, duy nhất trong tập corpus.
  - `strategy`: `str`, thuộc `{"fixed-size", "semantic", "hierarchical"}`.
  - `source`: `str`, tên file văn bản gốc.
  - `page_start`, `page_end`: `int` >= 1, `page_start <= page_end`.
  - `text`: `str` đã loại bỏ khoảng trắng dư thừa, không rỗng.

## 4. BM25 Tokenizer & Retrieval Contract
- **Tokenizer (`tokenize_vi_legal`)**:
  - Chuẩn hóa Unicode NFC, chuyển chữ thường bằng `casefold()`.
  - Giữ lại đầy đủ chữ tiếng Việt và chữ số (ví dụ: `Điều 7, Khoản 2` -> `["điều", "7", "khoản", "2"]`).
  - Loại bỏ dấu câu và khoảng trắng rỗng. Cùng tokenizer được dùng chung cho cả corpus và query.
- **BM25 Retrieval**:
  - Sử dụng `rank_bm25.BM25Okapi`. Corpus BM25 lưu giữ hoàn toàn trong bộ nhớ RAM.
  - Đăng ký candidates theo rank giảm dần của BM25 score. Tie-break theo `chunk_id`.

## 5. Semantic Candidate Contract
- Sử dụng Gemini Embedding API (`gemini-embedding-2`, dim 768) và ChromaDB PersistentClient của Buổi 08.
- Lấy `SEMANTIC_CANDIDATES` candidates có cosine distance nhỏ nhất.
- Đảm bảo kiểm tra metadata collection identity (strategy, embedding model, dimension) trước khi truy vấn.

## 6. RRF Fusion Contract (Reciprocal Rank Fusion)
- Hợp nhất 2 danh sách candidates từ BM25 (`BM25_CANDIDATES`) và Semantic (`SEMANTIC_CANDIDATES`).
- Công thức RRF:
  $$\text{rrf\_score} = \frac{\text{w\_bm25}}{\text{rrf\_k} + \text{rank\_bm25}} + \frac{\text{w\_semantic}}{\text{rrf\_k} + \text{rank\_semantic}}$$
- Loại bỏ duplicate theo `chunk_id`, bảo toàn metadata. Không cộng trực tiếp raw scores khác thang đo.
- Sắp xếp giảm dần theo `rrf_score`. Tie-break: rank tốt nhất -> semantic rank -> bm25 rank -> `chunk_id`.

## 7. Cross-Encoder Reranker Contract
- Model mặc định: `BAAI/bge-reranker-v2-m3` (chạy qua `transformers` và `torch`).
- Lazy-loading: Chỉ nạp model khi truy vấn mode `hybrid_rerank` thực sự diễn ra.
- Đầu vào: Batch câu lệnh cặp `(question, candidate_text)` tối đa `RERANK_CANDIDATES` từ RRF candidate pool.
- Điểm rerank đã chuẩn hóa: `rerank_score = sigmoid(logit)`.
- Tính `rank_change = fused_rank - rerank_rank`. Sắp xếp giảm dần theo `rerank_score`.

## 8. Final Evidence & Citation Contract
- Trả về top `FINAL_TOP_K` candidates tốt nhất sau rerank.
- Gate lọc evidence: Đánh dấu `accepted = True` nếu `rerank_score >= RERANK_MIN_SCORE` (hoặc `distance <= RAG_MAX_DISTANCE` ở semantic baseline).
- Chỉ đưa evidence accepted vào Grounding Prompt.
- Citation Mapping: Chuyển đổi mã trích dẫn `[E1]`, `[E2]` sang nhãn nguồn thật `[Nguồn: ..., tr. ..., chunk: ...]`. Loại bỏ các label giả/không hợp lệ.

## 9. Pipeline Trace Contract
- Lưu vết chi tiết qua từng tầng retrieval:
  - `bm25_candidates`, `semantic_candidates`, `union_count`, `overlap_count`, `reranked_count`, `accepted_count`.
  - Latency ghi nhận theo thời gian thực (ms): tokenize/BM25, semantic, fusion, rerank, generation, total.

## 10. Evaluation Metrics Contract
- Đánh giá offline tập câu hỏi benchmark (`eval/questions.json`) với các chỉ số:
  - **Recall@K**: Tỷ lệ tài liệu liên quan được tìm thấy trong top-K.
  - **MRR@K**: Mean Reciprocal Rank của tài liệu liên quan đầu tiên trong top-K.
  - **nDCG@K**: Normalized Discounted Cumulative Gain tính trên nhị phân liên quan.
  - **Latency**: Thời gian đáp ứng trung bình (mean) và trung vị (p50).

## 11. Offline Testing Contract
- Tất cả unit tests trong `tests/` phải chạy hoàn toàn offline:
  - Không kết nối Internet, không gọi Gemini API thật, không tải HuggingFace model thật.
  - Dùng mock embedding và fake reranker callable trong test logic.
  - Dùng Chroma storage tạm thời trong memory/temp directory.

## 12. UI Comparison Contract
- Dashboard Streamlit (`app.py`) giao diện 4 Tabs chuyên biệt:
  1. **Hỏi đáp Advanced RAG**: Form hỏi đáp chính với mode mặc định `hybrid_rerank`.
  2. **So sánh Retrieval**: Chạy 1 câu hỏi qua 4 modes (`bm25`, `semantic`, `hybrid`, `hybrid_rerank`) hiển thị bảng so sánh thay đổi thứ hạng (rank movement).
  3. **Pipeline Trace**: Trực quan hóa số lượng candidate & latency qua từng tầng.
  4. **Đánh giá**: Đọc kết quả đánh giá offline từ `reports/*.json` hiển thị bảng so sánh Recall/MRR/nDCG.
