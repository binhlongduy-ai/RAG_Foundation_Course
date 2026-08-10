# RAG Foundation — Buổi 09: Multi-Query Expansion & Parent–Child Retrieval

Hệ thống RAG Nâng cao cho Văn bản Pháp luật Ngân hàng Việt Nam (Thông tư 02/2023/TT-NHNN, 06/2023/TT-NHNN, 39/2016/TT-NHNN).

---

## 1. Mục tiêu & Khác biệt giữa Buổi 08 và Buổi 09

### Hạn chế của Buổi 08 (Baseline):
1. **Một cách diễn đạt duy nhất**: Người dùng chỉ hỏi 1 câu duy nhất ($Q_0$). Nếu câu hỏi dùng từ không khớp hoặc phức tạp có nhiều vế, tìm kiếm đơn dễ bị bỏ sót chứng cứ.
2. **Chunk nhỏ thiếu ngữ cảnh**: Retrieval tìm các chunk nhỏ (100–300 từ). Chunk nhỏ tìm kiếm chính xác nhưng câu trả lời lại thiếu các câu/điều khoản xung quanh để giải thích đầy đủ.

### Giải pháp Kiến trúc Buổi 09:
1. **Multi-Query Expansion (Query Fan-out)**: Mở rộng $Q_0$ thành $Q_0..Q_n$ qua Gemini API, bao phủ thuật ngữ chính xác, cách diễn đạt tương đương và các khía cạnh phụ.
2. **Retrieve Child, Return Parent**: Vẫn dùng vector/BM25 index trên **Child Chunks nhỏ** để đạt độ phủ cao, nhưng gom nhóm và trả về **Parent Document (Điều luật)** để cung cấp ngữ cảnh đầy đủ khi sinh câu trả lời.
3. **Cross-Query RRF Fusion**: Hợp nhất kết quả từ nhiều câu hỏi truy vấn qua công thức RRF tầng thứ hai.

---

## 2. Sơ đồ Kiến trúc Pipeline 5 Tầng

```text
                               ┌→ Q0: Câu hỏi gốc ───────────────┐
Question → Multi-query Generator┼→ Q1: Thuật ngữ chính xác ───────┤
                               ├→ Q2: Diễn đạt tương đương ──────┤
                               └→ Q3: Khía cạnh phụ ─────────────┘
                                              ↓
                              Hybrid Search cho từng truy vấn
                              (BM25 + Semantic → Inner RRF)
                                              ↓
                              Tầng 2: Cross-Query RRF Fusion
                              (Hợp nhất rank child hits)
                                              ↓
                              Child-to-Parent Aggregation
                              (Gom child thành Parent Document)
                                              ↓
                              Cross-Encoder Parent Reranker
                              (Chấm (Q0, Parent Text) bằng BGE)
                                              ↓
                              Evidence Gate & Answer Generation
                              (Tối đa 2 Gemini Gen Calls, citations [P1])
```

---

## 3. Bảng So sánh 4 Modes Hỗ trợ

| Mode | Query Input | Retrieval & Fusion | Rerank Target | Context Trả về |
|---|---|---|---|---|
| **`single_flat`** | $Q_0$ (Original) | Inner Hybrid (BM25 + Semantic) | Child Chunk (Q0) | Child Chunk |
| **`multi_flat`** | $Q_0 + Q_1..Q_n$ | Per-Query Hybrid + Cross-Query RRF | Child Chunk (Q0) | Child Chunk |
| **`single_parent`** | $Q_0$ (Original) | Hybrid $\rightarrow$ Child-to-Parent Aggregation | Parent Document (Q0) | Parent Document |
| **`multi_parent`** *(Mặc định)* | $Q_0 + Q_1..Q_n$ | Multi-Query Hybrid $\rightarrow$ Cross-Query RRF $\rightarrow$ Parent Aggregation | Parent Document (Q0) | Parent Document |

---

## 4. Cấu trúc Dự án & Cấu hình `.env`

### Cấu trúc Thư mục:
```text
rag_foundation/buoi_09/
├── .env.example
├── requirements.txt
├── rag.py
├── advanced_rag.py
├── hierarchical_rag.py   # Module cốt lõi Buổi 09
├── evaluate.py           # Benchmark evaluator
├── app.py                # Giao diện Streamlit 5 Tabs
├── README.md
├── SPEC_buoi_09.md
├── eval/
│   └── questions.json
├── reports/
│   └── .gitkeep
├── storage/
│   ├── chroma/
│   └── hierarchy/        # Store lưu children.json, parents.json, manifest.json
└── tests/
    ├── test_hierarchy.py
    ├── test_multi_query.py
    ├── test_cross_query_fusion.py
    ├── test_parent_retrieval.py
    ├── test_answer_pipeline.py
    └── test_ui_helpers.py
```

### Cấu hình `.env`:
Sao chép `.env.example` thành `.env` tại thư mục Buổi 09:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

MULTI_QUERY_COUNT=3
MULTI_QUERY_MAX_CHARS=300
MULTI_QUERY_TEMPERATURE=0.2
MULTI_QUERY_ORIGINAL_WEIGHT=1.5
MULTI_QUERY_VARIANT_WEIGHT=1.0
MULTI_QUERY_RRF_K=60

PER_QUERY_CANDIDATES=12
PARENT_MAX_CHARS=6000
PARENT_SCORE_CHILD_LIMIT=3
PARENT_RRF_K=60
PARENT_CANDIDATES=10
FINAL_PARENT_TOP_K=3
TOTAL_CONTEXT_MAX_CHARS=16000
RERANK_MIN_SCORE=0.35
```

---

## 5. Hướng dẫn Build Hierarchy Store & Cảnh báo

Lệnh xây dựng phân cấp dữ liệu:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py build-hierarchy --strategy hierarchical
```

### Giải thích Cảnh báo & Thuộc tính:
- **`metadata`**: Phân giải thành công từ `structure.article` trong file chunk.
- **`heading_inferred`**: Phân giải nhờ tiêu đề `Chương...` hoặc `Điều...` ở đầu đoạn văn.
- **`carried_forward`**: Kế thừa Điều luật từ child chunk phía trước trong cùng một file PDF.
- **`document_fallback`**: Child chunk không có metadata và không có heading ở đầu đoạn; gán vào khối Fallback của file.
- **`ambiguous = true`**: Đánh dấu khi có xung đột giữa Metadata và Text Heading, hoặc dùng Fallback.

---

## 6. Multi-Query Expansion Contract & API Call Budget

1. **Bảo tồn $Q_0$**: $Q_0$ luôn đứng đầu danh sách với `origin: original`, `focus: original_intent`, và `weight: MULTI_QUERY_ORIGINAL_WEIGHT` (1.5). Không bao giờ dùng Gemini để sửa $Q_0$.
2. **Single Expansion API Call**: Tạo $Q_1..Q_n$ qua đúng 1 lần gọi Gemini API với `response_mime_type: application/json`.
3. **Giới hạn 2 Generation Calls**: Trong 1 lượt hỏi đáp `multi_parent`:
   - Call 1: Sinh biến thể câu hỏi $Q_1..Q_n$.
   - Call 2: Sinh câu trả lời đính kèm trích dẫn `[P1]`.
4. **Không đưa $Q_1..Q_n$ vào Fact**: Các biến thể chỉ dùng để tra cứu vector, không đưa vào prompt trả lời như thông tin sự thật.

---

## 7. Các Công thức Toán học Fusion & Aggregation

### 1. Inner RRF (Tầng trong - Per Query):
$$\text{fused\_score}(d) = \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{sem}}}{k + \text{rank}_{\text{sem}}(d)}$$

### 2. Cross-Query RRF (Tầng ngoài - Across Queries):
$$\text{multi\_query\_rrf\_score}(d) = \sum_{q \in Q_{\text{hits}}(d)} \frac{w(q)}{k_{\text{multi}} + \text{rank}_q(d)}$$
*(Với $w(Q_0) = 1.5$, $w(Q_i) = 1.0$, $k_{\text{multi}} = 60$).*

### 3. Parent Aggregation Score:
$$\text{parent\_rrf\_score}(p) = \sum_{c \in \text{top\_children}(p)} \frac{1}{k_{\text{parent}} + \text{multi\_query\_rank}(c)}$$
*(Với $k_{\text{parent}} = 60$, lấy tối đa `PARENT_SCORE_CHILD_LIMIT` = 3 children tốt nhất).*

---

## 8. Quy trình "Retrieve Child, Return Parent" & Rerank

1. Tra cứu $Q_0..Q_n$ thu được danh sách **Fused Child Hits**.
2. Tra cứu `parent_id` trong `children.json` registry.
3. Load nguyên văn Parent Document từ `parents.json` (Source of truth).
4. Gom nhóm child hits theo `parent_id`, tính `parent_rrf_score`.
5. Rerank top `PARENT_CANDIDATES` bằng Cross-Encoder (BAAI/bge-reranker-v2-m3) với cặp `(Q0, parent_text)`.
6. Lọc cổng `parent_rerank_score >= RERANK_MIN_SCORE` và áp dụng `TOTAL_CONTEXT_MAX_CHARS`.

---

## 9. Danh sách Lệnh CLI Thực thi

Chạy từ thư mục gốc `RAG` bằng Python venv Buổi 05:

```powershell
# 1. Audit Phân cấp Dữ liệu
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py hierarchy-audit --strategy hierarchical

# 2. Xây dựng Hierarchy Store (children.json & parents.json)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py build-hierarchy --strategy hierarchical

# 3. Kiểm tra Trạng thái Store (Read-only)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py hierarchy-status

# 4. Kiểm tra Multi-Query Expansion
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py expand-query --question "Điều kiện vay vốn là gì?"

# 5. Kiểm tra Multi-Child Search & Cross-Query RRF
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py multi-child --question "Điều kiện vay vốn là gì?"

# 6. Kiểm tra Child-to-Parent Retrieval & Cây Phân cấp
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py parent-retrieve --mode multi_parent --question "Điều kiện vay vốn là gì?"

# 7. Chạy Full Pipeline Hỏi đáp (RAG Query)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py query --mode multi_parent --question "Điều kiện vay vốn và các trường hợp không được cho vay?"

# 8. So sánh Retrieval 4 Modes (Không gọi LLM Answer Generation)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/hierarchical_rag.py compare --question "Điều kiện vay vốn và các trường hợp không được cho vay?"

# 9. Chạy Evaluator Benchmark
.\rag_foundation\buoi_05\.venv\Scripts\python.exe rag_foundation/buoi_09/evaluate.py --strategy hierarchical

# 10. Chạy Giao diện Streamlit UI (5 Tabs)
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run rag_foundation/buoi_09/app.py
```

---

## 10. Hướng dẫn Tham số Cấu hình chính

- `PER_QUERY_CANDIDATES` (12): Số lượng child hits lấy từ mỗi truy vấn $Q_i$.
- `PARENT_CANDIDATES` (10): Số lượng Parent candidates giữ lại trước khi Rerank.
- `FINAL_PARENT_TOP_K` (3): Số lượng Parent tối đa sau Rerank đưa vào prompt.
- `TOTAL_CONTEXT_MAX_CHARS` (16000): Ngân sách tổng ký tự context tối đa.

---

## 11. Đánh giá Benchmark & Giới hạn Nhãn Gold

Hệ thống đánh giá trên bộ câu hỏi `eval/questions.json` qua 4 chỉ số:
- **Recall@K** (Child & Parent)
- **MRR@K** (Mean Reciprocal Rank)
- **nDCG@K** (Normalized Discounted Cumulative Gain - Binary)

⚠️ **Lưu ý**: Các câu hỏi benchmark được gắn cờ `needs_human_review: true` khi nhãn gold chưa được duyệt thủ công hoàn toàn bởi chuyên gia pháp lý.

---

## 12. Hướng dẫn Xử lý Sự cố (Troubleshooting)

1. **`hierarchy_not_ready`**: Thư mục `storage/hierarchy/` chưa tồn tại hoặc thiếu file. Hãy chạy lệnh `build-hierarchy`.
2. **`collection_not_ready`**: Chưa index vector vào Chroma DB. Hãy chạy nút "Prepare Semantic Index" trên giao diện hoặc `advanced_rag.py prepare-semantic`.
3. **`reranker_unavailable`**: Lỗi khi tải mô hình HuggingFace `BAAI/bge-reranker-v2-m3`. Kiểm tra bộ nhớ RAM/GPU hoặc cài đặt `torch` / `transformers`.
4. **`insufficient_evidence`**: Các tài liệu không đạt điểm RERANK_MIN_SCORE (0.35). Thử giảm RERANK_MIN_SCORE hoặc diễn đạt lại câu hỏi.

---

## 13. Tuyên bố Miễn trừ Trách nhiệm (Legal Disclaimer)

Hệ thống RAG này được xây dựng cho mục đích nghiên cứu, học thuật và hỗ trợ tra cứu thông tin văn bản pháp luật ngân hàng. Kết quả do AI sinh ra không cấu thành lời khuyên hay tư vấn pháp lý chính thức. Người dùng cần đối chiếu trực tiếp với Văn bản Quy phạm Pháp luật gốc do Ngân hàng Nhà nước Việt Nam ban hành.
