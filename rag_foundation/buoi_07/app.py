"""
app.py - Giao diện Streamlit cho Buổi 07 RAG Pipeline với AI Agent.
Chi làm UI và gọi các hàm xử lý công khai từ module rag.py.
"""

import sys
from pathlib import Path
import streamlit as st

# Thêm directory chứa rag.py vào sys.path để import an toàn
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag import load_config, status_command, index_command, query_command, ALLOWED_STRATEGIES

# Page setup
st.set_page_config(
    page_title="RAG Pipeline - Buổi 07",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
try:
    config = load_config()
    config_error = None
except Exception as e:
    config = {
        "GEMINI_API_KEY": "",
        "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
        "GEMINI_EMBEDDING_DIM": 768,
        "GEMINI_GENERATION_MODEL": "gemini-3.5-flash-lite",
        "DEFAULT_TOP_K": 5,
        "RAG_MAX_DISTANCE": 0.45,
    }
    config_error = str(e)

# Initialize Session State
if "index_result" not in st.session_state:
    st.session_state["index_result"] = None
if "query_result" not in st.session_state:
    st.session_state["query_result"] = None

# Custom CSS for rich Aesthetics
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .status-badge-pass {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-fail {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .evidence-card {
        border-left: 4px solid #3B82F6;
        background-color: #F8FAFC;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 4px;
    }
    .citation-box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤖 RAG Pipeline với AI Agent — Buổi 07</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Hệ thống hỏi đáp tài liệu ngân hàng tiếng Việt tích hợp Gemini & ChromaDB Persistent Storage</div>', unsafe_allow_html=True)

if config_error:
    st.error(f"Lỗi nạp cấu hình .env: {config_error}")

# Sidebar Configuration & Status
st.sidebar.header("⚙️ Cấu hình & Trạng thái")

strategy = st.sidebar.selectbox(
    "Chọn Strategy Chunker:",
    options=["hierarchical", "semantic", "fixed-size"],
    index=0,
    help="Strategy định hình cấu trúc dữ liệu đã được xử lý từ Buổi 05"
)

top_k = st.sidebar.slider(
    "Top-K Evidence (Retrieval):",
    min_value=1,
    max_value=10,
    value=config.get("DEFAULT_TOP_K", 5),
    step=1
)

# Fetch status (Read-only) for selected strategy
status_info = status_command(strategy, config)

st.sidebar.markdown("---")
st.sidebar.subheader("📊 Thông số Hệ thống")

api_key_status = "Có" if config["GEMINI_API_KEY"] else "Thiếu"
if api_key_status == "Có":
    st.sidebar.markdown('API Key: <span class="status-badge-pass">Có</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('API Key: <span class="status-badge-fail">Thiếu</span>', unsafe_allow_html=True)

st.sidebar.text(f"Embedding Model: {status_info['embedding_model']}")
st.sidebar.text(f"Embedding Dim: {status_info['embedding_dim']}")
st.sidebar.text(f"Generation Model: {config['GEMINI_GENERATION_MODEL']}")
st.sidebar.text(f"RAG Max Distance: {config['RAG_MAX_DISTANCE']}")

st.sidebar.markdown("---")
st.sidebar.subheader("🗄️ Vector Collection")
st.sidebar.code(status_info["collection_name"], language="text")
st.sidebar.text(f"Trạng thái: {'Đã tạo' if status_info['exists'] else 'Chưa khởi tạo'}")
st.sidebar.text(f"Số chunk trong DB: {status_info['count']}")

# MAIN TABS
tab_ask, tab_index = st.tabs(["💬 Hỏi Đáp Tài Liệu", "📥 Index Dữ Liệu"])

# TAB 1: ASK QUESTION
with tab_ask:
    st.subheader("Đặt câu hỏi cho RAG Agent")
    question_input = st.text_area(
        "Nhập câu hỏi của bạn:",
        placeholder="Ví dụ: Cơ cấu lại thời hạn trả nợ được quy định như thế nào?",
        height=100
    )

    btn_ask = st.button("🚀 Gửi câu hỏi", type="primary", use_container_width=True)

    if btn_ask:
        if not question_input.strip():
            st.warning("Vui lòng nhập nội dung câu hỏi trước khi gửi.")
        elif not config["GEMINI_API_KEY"]:
            st.error("Chưa có GEMINI_API_KEY trong file .env. Vui lòng điền API Key để thực hiện truy vấn.")
        elif not status_info["exists"] or status_info["count"] == 0:
            st.warning(f"Collection '{status_info['collection_name']}' chưa có dữ liệu index. Vui lòng sang tab 'Index Dữ Liệu' để index trước.")
        else:
            with st.spinner("Đang truy vấn Semantic Retrieval & Gọi Gemini AI..."):
                try:
                    q_res = query_command(
                        question=question_input.strip(),
                        strategy=strategy,
                        top_k=top_k,
                        config=config
                    )
                    st.session_state["query_result"] = q_res
                except Exception as e:
                    st.error(f"Lỗi trong quá trình truy vấn: {e}")

    # Display Query Result if present in session_state
    q_res = st.session_state.get("query_result")
    if q_res:
        st.markdown("---")
        status_val = q_res.get("status")

        if status_val == "answered":
            st.success("✅ Đã tìm thấy chứng cứ và tổng hợp câu trả lời thành công")
            st.markdown("### 📝 Câu trả lời:")
            st.write(q_res["answer"])

            if q_res.get("citations"):
                st.markdown('<div class="citation-box">', unsafe_allow_html=True)
                st.markdown("**📌 Danh sách nguồn trích dẫn từ Metadata thật:**")
                for cit in q_res["citations"]:
                    st.markdown(f"- **[{cit['evidence_id']}]** {cit['display']}")
                st.markdown('</div>', unsafe_allow_html=True)

            if q_res.get("warnings"):
                for w in q_res["warnings"]:
                    st.warning(w)

        elif status_val == "insufficient_evidence":
            st.info("⚠️ **Không tìm thấy đủ thông tin liên quan trong tài liệu đã cung cấp.**")
            st.write(q_res["answer"])

        elif status_val == "retrieval_only":
            st.warning("⚠️ **Đã truy xuất được nguồn nhưng chưa thể tạo câu trả lời tổng hợp.**")
            st.write(q_res["answer"])
            if q_res.get("warnings"):
                for w in q_res["warnings"]:
                    st.error(f"Chi tiết lỗi: {w}")

        # DISPLAY EVIDENCE LIST
        st.markdown("---")
        st.markdown("### 📚 Nguồn tham khảo (Retrieved Evidences)")

        evidences = q_res.get("evidence", [])
        if not evidences:
            st.info("Chưa có evidence nào được truy xuất.")
        else:
            st.caption("Ghi chú: Cosine distance thấp hơn thể hiện độ tương đồng cao hơn. Chỉ các evidence đạt threshold (`accepted = True`) mới được gửi tới Gemini.")
            for ev in evidences:
                acc_label = "✅ ĐẠT THRESHOLD" if ev["accepted"] else "❌ KHÔNG ĐẠT (VƯỢT MAX DISTANCE)"
                page_str = f"tr. {ev['page_start']}" if ev['page_start'] == ev['page_end'] else f"tr. {ev['page_start']}-{ev['page_end']}"
                header_str = f"[{ev['evidence_id']}] {ev['source']} – {page_str} – {ev['chunk_id']} (Distance: {ev['distance']:.4f} | {acc_label})"

                with st.expander(header_str, expanded=ev["accepted"]):
                    st.markdown(f"**Metadata:** Source: `{ev['source']}` | Page: `{page_str}` | Chunk ID: `{ev['chunk_id']}`")
                    st.markdown(f"**Cosine Distance:** `{ev['distance']:.6f}` | **Confidence Gate:** `{ev['accepted']}`")
                    st.markdown("**Nội dung Chunk:**")
                    st.text_area(f"text_{ev['evidence_id']}", value=ev["text"], height=120, disabled=True)

# TAB 2: INDEX DATA
with tab_index:
    st.subheader("Index Dữ Liệu Chunks vào ChromaDB Persistent Storage")

    st.info(f"Đang chọn Strategy: **{strategy}** | Target Collection: **{status_info['collection_name']}**")

    reset_chk = st.checkbox("🔄 Reset collection trước khi index (Xóa toàn bộ record cũ của collection này)", value=False)
    btn_index = st.button("⚡ Bắt đầu Index dữ liệu", type="primary")

    if btn_index:
        if not config["GEMINI_API_KEY"]:
            st.error("Chưa có GEMINI_API_KEY trong file .env. Không thể tạo embeddings và index dữ liệu.")
        else:
            with st.spinner("Đang load chunks, khởi tạo Gemini Embeddings và upsert vào ChromaDB..."):
                try:
                    idx_res = index_command(strategy=strategy, config=config, reset=reset_chk)
                    st.session_state["index_result"] = idx_res
                    st.success("🎉 Index dữ liệu thành công!")
                except Exception as e:
                    st.error(f"Lỗi quá trình Index: {e}")

    # Display Index Result if available
    idx_res = st.session_state.get("index_result")
    if idx_res:
        st.markdown("---")
        st.markdown("### Kết quả Index gần nhất:")
        col1, col2, col3 = st.columns(3)
        col1.metric("Strategy", idx_res["strategy"])
        col2.metric("Số Chunk vừa Index", idx_res["indexed_chunks"])
        col3.metric("Tổng Record trong Collection", idx_res["total_records_in_collection"])

        if idx_res.get("stats"):
            st.caption(f"Đã đọc {idx_res['stats']['files_read']} file JSON. Bỏ qua {idx_res['stats']['empty_text_skipped']} chunk rỗng.")
