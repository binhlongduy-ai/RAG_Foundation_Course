# SPECIFICATION SYSTEM - BUỔI 09: MULTI-QUERY EXPANSION & PARENT-CHILD RETRIEVAL

---

## 1. Mục tiêu Hệ thống & Điểm Nâng cấp so với Buổi 08

Buổi 08 đã giải quyết bài toán Hybrid Search (BM25 + Semantic) và Cross-Encoder Reranking trên danh sách các chunk đơn phẳng (Flat Chunks).

**Buổi 09 giải quyết hai hạn chế cốt lõi còn lại**:
1. **Hạn chế 1 (Single Query Bias)**: Một cách diễn đạt duy nhất có thể bỏ sót các mảng ngữ nghĩa quan trọng hoặc thuật ngữ đồng nghĩa trong văn bản pháp lý.
   $\rightarrow$ **Giải pháp**: **Multi-Query Expansion** sinh các biến thể câu hỏi ($Q_0, Q_1, Q_2, Q_3$) và thực thi Cross-Query Reciprocal Rank Fusion.
2. **Hạn chế 2 (Chunk Fragmentation & Missing Context)**: Child chunks nhỏ (150-300 ký tự) tối ưu cho tra cứu chính xác nhưng hay bị ngắt đoạn, thiếu ngữ cảnh của toàn bộ Điều/Khoản xung quanh.
   $\rightarrow$ **Giải pháp**: **Parent-Child Retrieval & Expansion**, tra cứu ở child chunk nhỏ nhưng mở rộng và rerank **Parent Context** lớn hơn bằng câu hỏi gốc $Q_0$.

---

## 2. Kiến trúc Dataflow Tổng thể

```text
                               ┌→ Q0: Câu hỏi gốc ───────────────┐
Question → Multi-query Generator ┼→ Q1: Biến thể diễn đạt khác ──┤
                               ├→ Q2: Trọng tâm pháp lý khác ───┤
                               └→ Q3: Thuật ngữ tra cứu khác ───┘
                                              ↓
                              Hybrid Retrieval độc lập cho mỗi Query
                                              ↓
                             Cross-Query RRF Fusion trên Child Hits
                                              ↓
                    Child → Parent Mapping & Parent Candidate Aggregation
                                              ↓
                         Cross-Encoder Rerank Parent bằng Q0
                                              ↓
                        Parent Evidence → Gemini Answer Generation
```

---

## 3. Bốn Chế độ Retrieval Bắt buộc (Retrieval Modes)

| Mode Name | Query Tra cứu | Đơn vị Evidence | Quy tắc Rerank |
|---|---|---|---|
| `single_flat` | Chỉ $Q_0$ | Child Chunk đơn | Rerank Child bằng $Q_0$ (Buổi 08 Baseline) |
| `multi_flat` | $Q_0 + Q_1..Q_m$ | Child Chunk | Cross-query RRF Fusion $\rightarrow$ Rerank Child bằng $Q_0$ |
| `single_parent` | Chỉ $Q_0$ | Parent Context | Child Hit $\rightarrow$ Parent Expansion $\rightarrow$ Rerank Parent bằng $Q_0$ |
| **`multi_parent`** *(Mặc định)* | $Q_0 + Q_1..Q_m$ | Parent Context | Cross-query RRF $\rightarrow$ Parent Aggregation $\rightarrow$ Rerank Parent bằng $Q_0$ |

---

## 4. Schemas & Hợp đồng Kỹ thuật

### A. QueryVariant Schema
```json
{
  "query_id": "Q0",
  "text": "Điều 7 quy định gì về cơ cấu nợ?",
  "is_original": true,
  "weight": 1.5
}
```

### B. HierarchyRegistry Schema
```json
{
  "chunk_id": "TT_02_2023_NHNN:hierarchical:0004",
  "source": "TT_02_2023_NHNN.pdf",
  "sequence_index": 4,
  "chapter": "Chương I",
  "article": "Điều 7",
  "clause": "Khoản 1",
  "point": "Điểm a",
  "parent_id": "TT_02_2023_NHNN.pdf::Điều 7",
  "resolution_method": "structural_propagation | heading_regex | sequence_window | fallback_document"
}
```

### C. ParentDocument Schema
```json
{
  "parent_id": "TT_02_2023_NHNN.pdf::Điều 7",
  "source": "TT_02_2023_NHNN.pdf",
  "chapter": "Chương I",
  "article": "Điều 7",
  "title": "Điều 7. Cơ cấu lại thời hạn trả nợ",
  "full_text": "Điều 7. Cơ cấu lại thời hạn trả nợ...\n1. Tổ chức tín dụng...",
  "child_chunk_ids": [
    "TT_02_2023_NHNN:hierarchical:0004",
    "TT_02_2023_NHNN:hierarchical:0005"
  ],
  "char_length": 1850
}
```

### D. MultiQueryChildHit & ParentCandidate Schema
```json
{
  "parent_id": "TT_02_2023_NHNN.pdf::Điều 7",
  "source": "TT_02_2023_NHNN.pdf",
  "article": "Điều 7",
  "full_text": "...",
  "contributing_queries": ["Q0", "Q1"],
  "anchor_child_ids": ["TT_02_2023_NHNN:hierarchical:0004"],
  "aggregated_rrf_score": 0.04825,
  "parent_fused_rank": 1,
  "rerank_raw_score": 3.42,
  "rerank_score": 0.968,
  "rerank_rank": 1,
  "rank_change": 0,
  "accepted": true
}
```

---

## 5. Quy tắc Hierarchy Resolution & Warning Contract

- **Nguồn cấp 1**: Sử dụng `structure` metadata nếu có sẵn `chapter` và `article`.
- **Nguồn cấp 2**: Quét Regex tiêu đề `Chương <X>` và `Điều <N>` nằm ở đầu dòng văn bản.
- **Nguồn cấp 3 (Propagation)**: Lan truyền `current_chapter` và `current_article` cho các child chunk tiếp theo trong cùng 1 file document theo thứ tự `sequence_index`.
- **Nguồn cấp 4 (Fallback)**: Nếu một chunk độc lập không có tiêu đề và nằm ngoài khung Điều luật, gom theo cửa sổ trang (`page_start`) hoặc gom thành `fallback_document`. Mỗi trường hợp fallback bắt buộc phải lưu `resolution_method` và phát cảnh báo trong `warnings`.

---

## 6. Công thức Fusion & Aggregation

### Cross-Query RRF Fusion trên Child Chunks:
$$\text{child\_rrf\_score}(c) = \sum_{q \in Q} \frac{w(q)}{k_{\text{multi}} + \text{rank}(c, q)}$$

### Parent Aggregation Score:
$$\text{parent\_score}(P) = \sum_{c \in \text{top\_children}(P)} \text{child\_rrf\_score}(c)$$

---

## 7. Context Budget & Citations

- **`PARENT_MAX_CHARS`**: Max 6,000 ký tự cho một Parent Document.
- **`TOTAL_CONTEXT_MAX_CHARS`**: Max 16,000 ký tự tổng cộng đưa vào Prompt Grounding.
- **Citation Contract**: Mẫu trích dẫn cuối cùng `[Nguồn: ..., tr. ..., Điều/Khoản: ..., parent: ...]`.

---

## 8. Trạng thái Pipeline Status & Failures

Cấu trúc trạng thái trả về đồng nhất:
- `"answered"`: Có ít nhất 1 Parent evidence đạt gate và sinh câu trả lời thành công.
- `"insufficient_evidence"`: Không có Parent evidence nào đạt `RERANK_MIN_SCORE`.
- `"retrieval_only"`: Tìm thấy evidence nhưng LLM generation bị lỗi/rỗng.
- `"reranker_unavailable"`: Model Reranker chưa được nạp hoặc bị lỗi.

---

## 9. Phạm vi Độc lập & Quy định Workspace

- Tất cả mã nguồn mới và cấu trúc file Buổi 09 chỉ được đặt trong `rag_foundation/buoi_09/`.
- Tuyệt đối không thay đổi bất kỳ file nào trong `rag_foundation/buoi_05/`, `buoi_06/`, `buoi_07/`, hay `buoi_08/`.
