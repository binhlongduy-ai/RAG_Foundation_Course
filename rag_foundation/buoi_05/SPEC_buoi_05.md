# SPECIFICATION — QUY TRÌNH TRÍCH XUẤT VÀ CHUNKING PDF TIẾNG VIỆT (BUỔI 05)

## 1. Mục Tiêu Dự Án
Xây dựng pipeline xử lý dữ liệu đầu vào cho hệ thống RAG: Đọc tệp PDF pháp lý tiếng Việt, thực hiện OCR khi cần, chuẩn hóa văn bản về Unicode NFC, gán metadata chi tiết và phân chia thành các đoạn văn bản (chunks) theo 3 chiến lược khác nhau để phục vụ so sánh đánh giá.

---

## 2. Đầu Vào (Input Specifications)
- **Vị trí tài liệu**: Các tệp PDF tiếng Việt công khai nằm trong thư mục `rag_foundation/buoi_05/datademo/`.
- **Tập văn bản mẫu**:
  - `TT_02_2023_NHNN.pdf` (Thông tư quy định về cơ cấu lại thời hạn trả nợ)
  - `TT_06_2023_NHNN.pdf` (Thông tư sửa đổi, bổ sung quy định cho vay)
  - `TT_39_2016_NHNN.pdf` (Thông tư quy định về hoạt động cho vay)
- **Yêu cầu xử lý**: Hỗ trợ trích xuất text trực tiếp hoặc OCR (qua LlamaParse / PyMuPDF) khi trang PDF chứa định dạng ảnh quét.

---

## 3. Đầu Ra & Chuẩn Hóa Dữ Liệu (Output & Data Contract)
Mỗi đoạn văn bản (chunk) sau khi trích xuất và phân đoạn phải là một JSON object với các trường sau:

```json
{
  "chunk_id": "TT_02_2023_NHNN:hierarchical:0001",
  "source": "TT_02_2023_NHNN.pdf",
  "strategy": "hierarchical",
  "page_start": 1,
  "page_end": 2,
  "ocr_used": false,
  "language": "vi",
  "structure": {
    "chapter": "Chương I",
    "article": "Điều 4"
  },
  "text": "Nội dung đoạn văn bản đã được chuẩn hóa Unicode NFC..."
}
```

### Quy tắc chuẩn hóa văn bản:
1. **Chuẩn hóa Unicode**: Toàn bộ chuỗi `text` phải đi qua `unicodedata.normalize('NFC', text)` để tránh lỗi lệch ký tự tiếng Việt.
2. **Khoảng trắng**: Loại bỏ ký tự thừa, chuẩn hóa dấu xuống dòng và dấu cách.
3. **Metadata bắt buộc**:
   - `source`: Tên tệp PDF gốc (ví dụ: `TT_02_2023_NHNN.pdf`).
   - `page_start` & `page_end`: Số trang bắt đầu và kết thúc của chunk (Integer >= 1).
   - `ocr_used`: `true` nếu trang sử dụng OCR, `false` nếu trích xuất text trực tiếp.
   - `language`: Luôn là `"vi"`.

---

## 4. Ba Chiến Lược Chunking So Sánh (3 Chunking Strategies)

### A. Fixed-size Chunking (`fixed-size`)
- **Nguyên lý**: Chia nhỏ văn bản theo độ dài ký tự/token cố định có khoảng chồng lấp (overlap).
- **Cấu hình tham số**:
  - `chunk_size`: 500 ký tự.
  - `chunk_overlap`: 50 ký tự.
- **Ưu/Nhược điểm**: Đơn giản, độ dài đồng đều nhưng có thể cắt ngang câu hoặc ý nghĩa.

### B. Semantic Chunking (`semantic`)
- **Nguyên lý**: Phân đoạn dựa trên ranh giới tự nhiên của ngôn ngữ (ngắt đoạn, kết đoạn, cách dòng, dấu chấm câu).
- **Cấu hình tham số**:
  - Phân tách theo cụm dòng trống (`\n\n`), ranh giới đoạn văn.
  - Giới hạn độ dài từ 200 - 800 ký tự cho mỗi semantic chunk.
- **Ưu/Nhược điểm**: Giữ trọn vẹn ngữ nghĩa của từng đoạn văn.

### C. Hierarchical Chunking (`hierarchical`)
- **Nguyên lý**: Chia theo cấu trúc văn bản pháp luật tiếng Việt (Chương → Mục → Điều/Khoản → Điểm).
- **Quy tắc nhận diện mốc (Landmarks)**:
  - **Chương**: Mẫu regex `r'^Chương\s+[IVXLCDM]+\b'`
  - **Mục**: Mẫu regex `r'^Mục\s+\d+\b'`
  - **Điều**: Mẫu regex `r'^Điều\s+\d+\b'`
  - **Khoản / Điểm**: Mẫu regex `r'^\d+\.\s+'` hoặc `r'^[a-z]\)\s+'`
- **Ưu/Nhược điểm**: Tối ưu nhất cho tra cứu RAG pháp lý vì giữ nguyên bối cảnh điều khoản.

---

## 5. Bảo Mật & Quản Lý Biến Môi Trường (Security & Environment Keys)
- **Tệp cấu hình**: Nạp API key từ `rag_foundation/buoi_05/src/.env`.
- **Tham số**: `LLAMA_CLOUD_API_KEY`.
- **Quy tắc bảo mật nghiêm ngặt**:
  - Code được phép đọc biến môi trường để kết nối dịch vụ.
  - **Tuyệt đối không in, log, hoặc hiển thị giá trị API Key** ra console, file log hay giao diện UI.
  - File `.env` phải được bảo vệ và không commit secret lên repository.

---

## 6. Giới Hạn Phạm Vi Buổi 05 (Out of Scope)
Để giữ mã nguồn ở mức demo rõ ràng, minh bạch và không phức tạp hóa:
- **KHÔNG tạo vector embedding** (Embedding được thực hiện ở Buổi 07).
- **KHÔNG lưu trữ vào Vector Database / ChromaDB** (Vector Storage được thực hiện ở Buổi 07).
- **KHÔNG gọi Gemini LLM sinh câu trả lời** (Retrieval & Generation được thực hiện ở Buổi 07).
- Code chỉ tập trung hoàn thành 100% nhiệm vụ: Trích xuất PDF → OCR (khi cần) → Chuẩn hóa NFC → 3 Chiến lược Chunking → Xuất kết quả JSON.