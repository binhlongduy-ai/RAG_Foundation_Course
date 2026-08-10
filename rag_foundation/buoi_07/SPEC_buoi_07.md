# AGENT SPECIFICATION — BUỔI 07

## 1. Workspace
- **Vùng được đọc**:
  - `rag_foundation/buoi_05/output/chunks/`
  - `rag_foundation/buoi_05/.venv/`
  - `rag_foundation/buoi_06/`
  - `rag_foundation/buoi_07/`
- **Vùng được ghi**:
  - `rag_foundation/buoi_07/`
- **Bảo vệ tài nguyên**: Tuyệt đối không chỉnh sửa code, dữ liệu output hoặc file cấu hình của Buổi 05 và Buổi 06.

## 2. Python Environment
- Sử dụng Python interpreter từ virtual environment Buổi 05: `rag_foundation/buoi_05/.venv/Scripts/python.exe` (Windows) hoặc `rag_foundation/buoi_05/.venv/bin/python` (Linux/macOS).
- Không tạo virtual environment mới cho Buổi 07.

## 3. Input Data
- Đọc các file JSON trong `rag_foundation/buoi_05/output/chunks/`.
- Không thực hiện OCR, parse PDF hay chunk lại dữ liệu.

## 4. Allowed Packages
- `streamlit>=1.61,<2`
- `google-genai>=2.16,<3`
- `chromadb>=1.5,<2`
- `python-dotenv>=1.2,<2`
- Thư viện chuẩn: `argparse`, `hashlib`, `json`, `math`, `os`, `pathlib`, `re`, `tempfile`, `unittest`, `unittest.mock`.
- Không dùng LangChain, LlamaIndex, Pytest, Reranker, Hybrid search hoặc database ngoài.

## 5. Pipeline Stages
1. **Validate**: Load và kiểm tra schema chunk JSON.
2. **Embedding**: Tạo vector biểu diễn văn bản qua Gemini API (`google-genai`).
3. **Chroma Persistent Index**: Lưu trữ vector và metadata vào ChromaDB persistent storage local.
4. **Retrieval**: Truy vấn semantic top-k theo cosine distance.
5. **Confidence Gate**: Lọc evidence dựa trên `RAG_MAX_DISTANCE`.
6. **Generation**: Tổng hợp câu trả lời grounding từ context hợp lệ qua Gemini.
7. **Citation Mapping**: Ghép mã trích dẫn với metadata thực tế bằng code.
8. **Streamlit UI**: Giao diện người dùng minh bạch, trực quan.
9. **Automated Testing**: Unit test offline với mock API và temporary storage.

## 6. Data Contract
Mỗi chunk JSON bắt buộc phải chứa các trường:
- `chunk_id`: String (không rỗng sau strip)
- `strategy`: String (`fixed-size`, `semantic`, hoặc `hierarchical`)
- `source`: String (tên file PDF gốc, không rỗng)
- `page_start`: Integer (>= 1, integer thuần, không nhận boolean)
- `page_end`: Integer (>= page_start)
- `text`: String (không rỗng sau strip)

## 7. Index Contract
- Mỗi `strategy` lưu trong một Chroma collection riêng biệt.
- Tên collection mã hóa `strategy`, `embedding_model`, `embedding_dim` và hash ngắn của model name.
- Model và dimension của index và query phải khớp tuyệt đối.
- Bắt buộc dùng `chromadb.PersistentClient`.
- Tạo collection với `configuration={"hnsw": {"space": "cosine"}}` và `embedding_function=None`.
- Dùng embedding thật từ Gemini, tuyệt đối không tạo/dùng vector giả (zero, hash, random).
- Chặn vector chứa NaN, Infinity, boolean hoặc zero vector.
- Thao tác `index` phải idempotent (chạy lại không tạo duplicate).
- Thao tác `status` là read-only, không khởi tạo collection rỗng hay sửa storage.
- Kiểm tra & validate toàn bộ embeddings hoàn tất trước khi xóa collection cũ nếu dùng `--reset`.

## 8. Retrieval Contract
- Trả về danh sách evidence thực tế chứa metadata, document và distance.
- Đánh dấu `accepted = distance <= RAG_MAX_DISTANCE`.
- Chỉ đưa evidence có `accepted = True` vào generation prompt.
- Nếu không có evidence nào đạt gate (`accepted = True`), trả trạng thái `insufficient_evidence` và không gọi Gemini generation.

## 9. Citation Contract
- Mã trích dẫn (`[E1]`, `[E2]`) trong câu trả lời do LLM sinh ra được code thay thế bằng thông tin trích dẫn từ metadata thật.
- Chuỗi citation format: `[Nguồn: <source>, tr. <N hoặc N-M>, chunk: <chunk_id>]`.
- Kết quả trả về gồm danh sách `citations` và `warnings`.
- Tuyệt đối không tin tưởng tên nguồn, số trang hay chunk_id do LLM tự bịa ra.

## 10. Security
- Không hard-code API key hoặc secret.
- Nạp `.env` từ đường dẫn tuyệt đối (`Path(__file__).resolve().parent / '.env'`).
- Bỏ qua `.env` trong `.gitignore`.
- Không in API key hoặc log secret ra console/giao diện.

## 11. Testing Requirements
- Sử dụng `unittest` và `unittest.mock`.
- Test chạy offline không cần Internet hay API key thật.
- Sử dụng deterministic fake embeddings và temporary storage (`tempfile`).
- Tất cả test bắt buộc pass.

## 12. Coding Style
- Cấu trúc gọn gàng, ít file, ít class và function.
- Sử dụng `Path(__file__).resolve()` cho mọi xử lý đường dẫn.
- Không xây dựng kiến trúc phức tạp nhiều tầng không cần thiết.
