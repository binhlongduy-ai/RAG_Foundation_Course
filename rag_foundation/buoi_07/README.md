# HUỚNG DẪN VẬN HÀNH RAG PIPELINE VỚI AI AGENT — BUỔI 07

## 1. Mục tiêu
Dự án hoàn thiện một RAG (Retrieval-Augmented Generation) Pipeline chuẩn production-ready cho văn bản pháp lý ngân hàng tiếng Việt.
Hệ thống kết hợp kỹ thuật Semantic Retrieval qua ChromaDB Persistent, kiểm tra bằng chứng (Grounding Confidence Gate), tổng hợp câu trả lời qua Gemini AI (`google-genai`), và tự động bóc tách trích dẫn nguồn thực tế từ metadata (Citation Mapping).

## 2. Quan hệ với Buổi 05 và Buổi 06
- **Buổi 05**: Nguồn dữ liệu đầu vào. Dữ liệu văn bản PDF pháp lý (như Thông tư 02/2023/TT-NHNN, 06/2023/TT-NHNN, 39/2016/TT-NHNN) đã được đọc, OCR, chuẩn hóa và phân chunk dưới định dạng JSON trong thư mục `rag_foundation/buoi_05/output/chunks/`.
- **Buổi 06**: Bản demo nguyên mẫu (prototype) ban đầu.
- **Buổi 07**: Hoàn thiện toàn bộ pipeline theo kiến trúc chuẩn hóa, kiểm soát chặt chẽ hợp đồng dữ liệu (Data Contract), không sử dụng vector giả, bảo đảm khả năng kiểm chứng trích dẫn và kèm bộ test tự động offline.

## 3. Sơ đồ Pipeline
```text
[ Chunks JSON Buổi 05 ]
         │
         ▼
[ Loader & Schema Validator ] ──(Lọc Strategy & Kiểu dữ liệu)
         │
         ▼
[ Gemini Embedding API ] ──(Hợp lệ: Non-zero, Finite, Dim 768)
         │
         ▼
[ ChromaDB Persistent Index ] ──(HNSW Cosine Space, Idempotent Upsert)
         │
         ▼ (Query từ CLI / Streamlit)
[ Semantic Retrieval Top-K ]
         │
         ▼
[ Grounding Confidence Gate ] ──(So sánh Cosine Distance <= RAG_MAX_DISTANCE)
   ├── Yếu (Out of threshold) ──► Trả "insufficient_evidence" (Không gọi LLM)
   └── Đạt (In threshold)
         │
         ▼
[ Gemini Generation AI ] ──(Grounding Prompt + Untrusted Data Delimiters)
         │
         ▼
[ Code Citation Mapping ] ──(Thay [E1],[E2] bằng metadata thật từ ChromaDB)
         │
         ▼
[ Hiển thị Kết quả & Evidence ] (Streamlit UI / CLI Output)
```

## 4. Cấu trúc thư mục
```text
rag_foundation/buoi_07/
├── SPEC_buoi_07.md             # Agent Specification & Hợp đồng Kỹ thuật
├── buoi_07.md                  # Hướng dẫn quy trình các bước
├── rag.py                      # Core Module: Loader, Embedding, ChromaDB, Retrieval & Citation
├── app.py                      # Giao diện ứng dụng Streamlit UI
├── requirements.txt            # Danh sách package phụ thuộc direct
├── .env.example                # Mẫu biến môi trường
├── .env                        # File biến môi trường runtime (Gitignored)
├── .gitignore                  # Cấu hình bỏ qua secret và file tạm
├── README.md                   # Tài liệu vận hành nghiệm thu
├── storage/
│   ├── .gitkeep
│   └── chroma/                 # ChromaDB Persistent Storage local
└── tests/
    ├── __init__.py
    ├── test_rag.py             # Automated Unittest Suite (36 test cases / 47 specs)
    └── fixtures/
        └── chunks_sample.json  # Sample data fixture cho testing
```

## 5. Điều kiện đầu vào
- Thư mục `rag_foundation/buoi_05/output/chunks/` phải chứa các file JSON hợp lệ mang thông tin chunk thuộc ít nhất 3 strategies: `hierarchical`, `semantic`, `fixed-size`.
- Mẫu record chunk phải chứa đủ các trường: `chunk_id`, `strategy`, `source`, `page_start`, `page_end`, `text`.

## 6. Cách dùng `.venv` Buổi 05
Toàn bộ dự án chạy trên Python Interpreter của Buổi 05.
- **Windows**: `rag_foundation/buoi_05/.venv/Scripts/python.exe`
- **Linux/macOS**: `rag_foundation/buoi_05/.venv/bin/python`

Không khởi tạo virtual environment mới cho Buổi 07.

## 7. Cách cài requirements
Chạy lệnh từ thư mục gốc `RAG`:

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m pip install -r .\rag_foundation\buoi_07\requirements.txt
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python -m pip install -r ./rag_foundation/buoi_07/requirements.txt
```

Các package trực tiếp được cài đặt:
- `streamlit>=1.61,<2`
- `google-genai>=2.16,<3`
- `chromadb>=1.5,<2`
- `python-dotenv>=1.2,<2`

## 8. Cách tạo `.env` từ `.env.example`
Sao chép mẫu cấu hình từ `.env.example`:

**Windows PowerShell**:
```powershell
Copy-Item .\rag_foundation\buoi_07\.env.example -Destination .\rag_foundation\buoi_07\.env
```

**Linux / macOS**:
```bash
cp ./rag_foundation/buoi_07/.env.example ./rag_foundation/buoi_07/.env
```

Mở file `rag_foundation/buoi_07/.env` và điền `GEMINI_API_KEY` của bạn:
```env
GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_EMBEDDING_DIM=768
GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
DEFAULT_TOP_K=5
RAG_MAX_DISTANCE=0.45
```

## 9. Giải thích các biến môi trường
- `GEMINI_API_KEY`: API Key kết nối tới Google Gemini Service.
- `GEMINI_EMBEDDING_MODEL`: Tên mô hình tạo vector văn bản (Mặc định: `gemini-embedding-2`).
- `GEMINI_EMBEDDING_DIM`: Số chiều vector tạo ra (Mặc định: `768`, giá trị từ 128 - 3072).
- `GEMINI_GENERATION_MODEL`: Mô hình AI ngôn ngữ sinh câu trả lời tổng hợp (Mặc định: `gemini-3.5-flash-lite`).
- `DEFAULT_TOP_K`: Số lượng đoạn văn bản được truy xuất cao nhất từ Vector DB (Mặc định: `5`).
- `RAG_MAX_DISTANCE`: Ngưỡng Cosine Distance tối đa chấp nhận chứng cứ (Mặc định: `0.45`). Đoạn văn bản có distance > `0.45` sẽ bị Confidence Gate loại bỏ khỏi prompt sinh câu trả lời.

---

## 10. Lệnh Validate dữ liệu
Kiểm tra và kiểm chứng cấu trúc JSON chunks Buổi 05:

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_07\rag.py validate --strategy hierarchical
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python ./rag_foundation/buoi_07/rag.py validate --strategy hierarchical
```

## 11. Lệnh Status kiểm tra Collection (Read-only)

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_07\rag.py status --strategy hierarchical
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python ./rag_foundation/buoi_07/rag.py status --strategy hierarchical
```

## 12. Lệnh Index dữ liệu vào ChromaDB
Tạo embeddings qua Gemini API và lưu vào ChromaDB Persistent Storage:

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_07\rag.py index --strategy hierarchical
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python ./rag_foundation/buoi_07/rag.py index --strategy hierarchical
```

## 13. Lệnh Reset đúng Collection rồi Index lại
Xóa collection đích hiện tại của strategy đã chọn và index mới hoàn toàn:

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_07\rag.py index --strategy hierarchical --reset
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python ./rag_foundation/buoi_07/rag.py index --strategy hierarchical --reset
```

## 14. Lệnh Query CLI

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe .\rag_foundation\buoi_07\rag.py query --strategy hierarchical --top-k 5 --question "Cơ cấu lại thời hạn trả nợ được quy định như thế nào?"
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python ./rag_foundation/buoi_07/rag.py query --strategy hierarchical --top-k 5 --question "Cơ cấu lại thời hạn trả nợ được quy định như thế nào?"
```

## 15. Lệnh chạy Bộ Kiểm Thử Tự Động (Unittest)

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m unittest discover -s .\rag_foundation\buoi_07\tests -v
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python -m unittest discover -s ./rag_foundation/buoi_07/tests -v
```

## 16. Lệnh chạy Giao diện Streamlit UI

**Windows PowerShell**:
```powershell
.\rag_foundation\buoi_05\.venv\Scripts\python.exe -m streamlit run .\rag_foundation\buoi_07\app.py
```

**Linux / macOS**:
```bash
./rag_foundation/buoi_05/.venv/bin/python -m streamlit run ./rag_foundation/buoi_07/app.py
```

---

## 17. Giải thích các khái niệm thuật ngữ
- **Strategy**: Chiến thuật phân đoạn (chunking) văn bản từ Buổi 05 (`hierarchical`: phân tầng theo Chương/Điều, `semantic`: phân đoạn theo ngữ nghĩa, `fixed-size`: phân đoạn độ dài cố định).
- **Embedding Model**: Mô hình AI chuyển đổi văn bản thành vector chuỗi số thực biểu diễn khái niệm ngữ nghĩa (`gemini-embedding-2`).
- **Embedding Dimension**: Số chiều của không gian vector (Mặc định `768`).
- **Collection Identity**: Tên định danh collection duy nhất mã hóa strategy, dimension và hash của model name (Ví dụ: `nhnn-hierarchical-768-fec74714`).
- **Top-K**: Số lượng kết quả có độ tương đồng cao nhất được trích xuất từ Vector DB.
- **Cosine Distance**: Khoảng cách cosin giữa 2 vector. Giá trị càng gần `0.0` thể hiện độ tương đồng ngữ nghĩa càng cao.
- **RAG_MAX_DISTANCE**: Ngưỡng Cosine Distance tối đa chấp nhận chứng cứ (Mặc định `0.45`).
- **Confidence Gate**: Bộ lọc kiểm duyệt độ tin cậy. Chỉ các đoạn văn bản có `distance <= RAG_MAX_DISTANCE` mới được coi là bằng chứng hợp lệ để gửi cho Gemini.
- **Retrieval-only**: Trạng thái hệ thống khi đã tìm thấy tài liệu phù hợp trong Vector DB nhưng quá trình gọi Gemini AI tổng hợp câu trả lời bị lỗi (hoặc trả về câu trả lời rỗng).
- **Citation Mapping**: Cơ chế thay thế nhãn trích dẫn ngắn (`[E1]`) thành thông tin nguồn thực tế từ metadata (`[Nguồn: ..., tr. ..., chunk: ...]`) bằng mã nguồn Python độc lập.

## 18. Cách dừng Streamlit Server
Để dừng tiến trình ứng dụng Streamlit đang chạy trên cửa sổ Terminal, nhấn tổ hợp phím `Ctrl + C`.

---

## 19. Xử lý sự cố thường gặp (Troubleshooting)
- **Thiếu package (`ModuleNotFoundError`)**: Đảm bảo đã chạy đúng lệnh cài `requirements.txt` bằng interpreter `.venv` của Buổi 05.
- **Sai Interpreter**: Kiểm tra đường dẫn chạy lệnh. Không dùng `python` hoặc `pip` toàn cục của máy.
- **Thiếu API Key**: Kiểm tra xem đã sao chép `.env` từ `.env.example` và điền giá trị `GEMINI_API_KEY` chưa.
- **Collection rỗng / chưa tồn tại**: Chạy lệnh `index` trước khi gọi `query` hoặc bấm gửi câu hỏi trên UI.
- **Model / Dimension Mismatch**: Xảy ra khi bạn thay đổi model hoặc dimension trong `.env` đối với collection đã tồn tại. Hãy chạy lệnh `index` bổ sung flag `--reset`.
- **JSON chunks lỗi cấu trúc**: Chạy lệnh `rag.py validate` để phát hiện file/record lỗi.
- **Lỗi Gemini Embedding API (Rate Limit / Exceeded Quota)**: Kiểm tra hạn ngạch API key trên Google AI Studio.

## 20. Giới hạn của Demo
- Demo hỗ trợ truy vấn đơn lượt (Single-turn QA), chưa hỗ trợ hội thoại đa lượt (Multi-turn chat context).
- Không gian vector dựa trên Cosine Distance với HNSW index đơn giản trên ChromaDB local.

## 21. Cảnh báo quan trọng
> [!CAUTION]
> 1. **Không phải tư vấn pháp lý**: Kết quả câu trả lời chỉ mang tính chất hỗ trợ tra cứu thông tin tham khảo từ văn bản, không có giá trị pháp lý chính thức.
> 2. **Threshold cần hiệu chỉnh**: Ngưỡng `RAG_MAX_DISTANCE = 0.45` là ngưỡng thử nghiệm. Tùy thuộc vào tập dữ liệu thực tế, người vận hành cần hiệu chỉnh thích hợp.
> 3. **Retrieval có thể bỏ sót**: Tìm kiếm vector có thể bỏ sót một số chi tiết đặc thù nếu câu hỏi dùng từ khóa quá khác biệt so với văn bản gốc.
> 4. **An toàn dữ liệu**: Khi gọi Gemini API, nội dung văn bản chunk sẽ được gửi tới dịch vụ đám mây của Google. Chỉ sử dụng dữ liệu mà tổ chức/người vận hành được phép gửi ra dịch vụ ngoài.

---

## 22. Kế hoạch Kiểm Thử Thủ Công (Manual Test Plan)

Thực hiện thử nghiệm thủ công với 3 câu hỏi tiêu chuẩn sau khi đã điền `GEMINI_API_KEY` và thực hiện `index --strategy hierarchical`:

### Câu hỏi A (Thuộc phạm vi tài liệu Thông tư 02/2023):
> **Câu hỏi**: `Cơ cấu lại thời hạn trả nợ được quy định như thế nào?`
> - **Kỳ vọng**: Hệ thống truy xuất được các đoạn chunk quy định tại Điều 4 Thông tư 02/2023/TT-NHNN, trả về `status = answered`, hiển thị câu trả lời grounding rõ ràng và kèm trích dẫn nguồn `[Nguồn: TT_02_2023_NHNN.pdf, tr. ..., chunk: ...]`.

### Câu hỏi B (Thuộc phạm vi tài liệu Thông tư 02/2023 & 39/2016):
> **Câu hỏi**: `Việc phân loại nợ và trích lập dự phòng được thực hiện như thế nào?`
> - **Kỳ vọng**: Hệ thống truy xuất các chunk quy định về phân loại nợ/trích lập dự phòng tại Thông tư 02 hoặc Thông tư 39, trả về `status = answered` kèm trích dẫn nguồn metadata thật.

### Câu hỏi C (Ngoài phạm vi tài liệu):
> **Câu hỏi**: `Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?`
> - **Kỳ vọng**:
>   - Do câu hỏi hoàn toàn ngoài phạm vi bộ tài liệu Thông tư NHNN, khoảng cách Cosine Distance của các chunk retrieved sẽ lớn hơn ngưỡng `RAG_MAX_DISTANCE` (0.45).
>   - Confidence Gate hoạt động: Đánh dấu tất cả evidence `accepted = False`.
>   - Hệ thống không gọi Gemini Generation và trả về ngay thông báo: `"Không tìm thấy đủ thông tin liên quan trong tài liệu đã cung cấp."` (`status = insufficient_evidence`).
>   - AI tuyệt đối không bịa đặt tên ngân hàng hay mức lãi suất.
>   *(Lưu ý: Nếu câu hỏi C vẫn đạt threshold, ghi nhận là false positive của retrieval/gate và tiếp tục hiệu chỉnh ngưỡng `RAG_MAX_DISTANCE`).*
