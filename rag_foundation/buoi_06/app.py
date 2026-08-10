"""
app.py - Giao diện Streamlit cho RAG Pipeline Buổi 06
"""

import sys
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag import index, ask, status

st.set_page_config(
    page_title="RAG Pipeline Demo - Buổi 06",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Pipeline Demo — Buổi 06")
st.caption("Pipeline Xử lý: Question ➔ Top-k ➔ Gemini ➔ Answer (ChromaDB Vector Store & PostgreSQL / Local DB Text Storage)")

# Lấy trạng thái hệ thống từ status()
sys_status = status()

# --- SIDEBAR: TRẠNG THÁI HỆ THỐNG ---
st.sidebar.header("⚙️ Trạng thái Hệ thống")

# 1. Trạng thái PostgreSQL
st.sidebar.markdown(f"**PostgreSQL**: `{sys_status['pg_status']}`")

# 2. Trạng thái ChromaDB
st.sidebar.markdown(f"**ChromaDB**: `{sys_status['chroma_status']}` (`{sys_status['chroma_count']}` chunks)")

# 3. Trạng thái Gemini API Key
api_key_badge = "✅ Có API Key" if sys_status['has_api_key'] else "❌ Thiếu API Key"
st.sidebar.markdown(f"**Gemini API Key**: {api_key_badge}")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Số lượng Documents**: `{sys_status['document_count']}`")
st.sidebar.markdown(f"**Số lượng Chunks DB**: `{sys_status['chunk_count']}`")

st.sidebar.markdown("---")
top_k_val = st.sidebar.number_input("Tham số Top-k:", min_value=1, max_value=20, value=5, step=1)


# --- MAIN AREA: INDEX & QUESTION ANSWERING ---

# 1. Nút Index
col_idx1, col_idx2 = st.columns([1, 4])
with col_idx1:
    btn_index = st.button("📥 Index Dữ Liệu", type="primary", use_container_width=True)

if btn_index:
    with st.spinner("Đang đọc JSON từ buoi_05/output/chunks/, lưu Text vào DB và tạo Embeddings 384-dim..."):
        idx_res = index()
        if idx_res.get("success"):
            st.success(idx_res["message"])
        else:
            st.error(idx_res.get("message"))

st.markdown("---")

# 2. Ô nhập câu hỏi
question_input = st.text_input(
    "Ô nhập câu hỏi:",
    placeholder="Nhập câu hỏi của bạn (Ví dụ: Cơ cấu lại thời hạn trả nợ được quy định như thế nào?)..."
)

btn_ask = st.button("🚀 Gửi câu hỏi", type="secondary")

# 3. Pipeline xử lý: Question ➔ Top-k ➔ Gemini ➔ Answer
if btn_ask or (question_input and st.session_state.get("last_q") != question_input):
    if not question_input.strip():
        st.warning("Vui lòng nhập câu hỏi trước khi gửi.")
    else:
        st.session_state["last_q"] = question_input
        with st.spinner("Đang thực hiện Top-k Retrieval & Sinh câu trả lời..."):
            res = ask(question_input.strip(), k=top_k_val)
            
            if not res.get("success"):
                st.warning(res.get("message"))
            else:
                # 4. Kết quả Answer (Câu trả lời)
                st.subheader("💡 Answer (Câu trả lời):")
                if sys_status['has_api_key']:
                    st.success(res["answer"])
                else:
                    st.warning("⚠️ **Chế độ Retrieval-Only** (Thiếu GEMINI_API_KEY nên không gọi Gemini LLM).")
                    st.info(res["answer"])

                st.markdown("---")

                # 5. Kết quả Top-k Retrieval
                st.subheader(f"📚 Kết quả Top-k ({len(res.get('evidences', []))} chunks):")
                evs = res.get("evidences", [])
                if not evs:
                    st.info("Không tìm thấy chunk nào phù hợp.")
                else:
                    for idx, ev in enumerate(evs):
                        with st.expander(f"[{idx+1}] Nguồn: {ev['source']} (tr. {ev['page_start']}-{ev['page_end']}) — ID: {ev['chunk_id']}"):
                            st.markdown(f"**Distance (ChromaDB):** `{ev['distance']:.4f}`")
                            st.text_area(f"Nội dung Chunk {idx+1}", value=ev["text"], height=120, disabled=True, key=f"ev_{idx}")
