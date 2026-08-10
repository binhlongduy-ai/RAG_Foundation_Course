"""
app.py - Streamlit Comparison Dashboard cho Advanced RAG Buổi 08.

Bao gồm 4 Tabs:
1. Hỏi đáp Advanced RAG
2. So sánh Retrieval
3. Pipeline Trace
4. Đánh giá
"""

import json
import os
import sys
import time
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag import load_chunks, ALLOWED_STRATEGIES
from advanced_rag import (
    load_config,
    advanced_rag_status,
    query_advanced_rag,
    compare_retrieval_modes,
    search_hybrid_retrieval,
    search_rerank_candidates,
    ALLOWED_MODES,
)

st.set_page_config(
    page_title="Advanced RAG Dashboard - Buổi 08",
    page_icon="⚖️",
    layout="wide",
)


@st.cache_data
def get_cached_chunks(strategy: str):
    """
    Cache corpus chunks theo strategy để tránh đọc file JSON nhiều lần.
    """
    try:
        chunks, stats = load_chunks(strategy=strategy)
        return chunks, stats
    except Exception as e:
        return [], {"error": str(e)}


def main():
    st.title("⚖️ Advanced RAG cho Tài liệu Pháp lý (Buổi 08)")
    st.caption("Hybrid Search (BM25 + Gemini Semantic) | Reciprocal Rank Fusion (RRF) | Cross-Encoder Reranker")

    config = load_config()

    # --- SIDEBAR CONFIGURATION ---
    with st.sidebar:
        st.header("⚙️ Cấu hình Hệ thống")

        strategy = st.selectbox(
            "Chiến lược phân đoạn (Strategy)",
            options=sorted(list(ALLOWED_STRATEGIES)),
            index=sorted(list(ALLOWED_STRATEGIES)).index("hierarchical"),
            help="Chọn chiến lược chunking từ Buổi 05",
        )

        mode = st.selectbox(
            "Chế độ Retrieval (Mode)",
            options=["hybrid_rerank", "hybrid", "semantic", "bm25"],
            index=0,
            help="Mode mặc định: hybrid_rerank",
        )

        st.divider()
        st.subheader("📊 Tham số Retrieval & Rerank")
        final_top_k = st.slider("Final Top-K", min_value=1, max_value=20, value=config["FINAL_TOP_K"])
        bm25_k = st.slider("BM25 Candidates K", min_value=5, max_value=50, value=config["BM25_CANDIDATES"])
        sem_k = st.slider("Semantic Candidates K", min_value=5, max_value=50, value=config["SEMANTIC_CANDIDATES"])

        st.markdown(f"**RRF Config**: $K={config['RRF_K']}$, $W_{{bm25}}={config['RRF_BM25_WEIGHT']}$, $W_{{sem}}={config['RRF_SEMANTIC_WEIGHT']}$")
        st.markdown(f"**Reranker Model**: `{config['RERANKER_MODEL']}`")
        st.markdown(f"**Rerank Candidates K**: {config['RERANK_CANDIDATES']} | **Min Score**: {config['RERANK_MIN_SCORE']}")
        st.markdown(f"**Device**: `{config['RERANK_DEVICE']}`")

        st.divider()
        st.subheader("🔍 Trạng thái Thành phần")
        status_info = advanced_rag_status(strategy=strategy, config=config)

        st.write(f"- **API Key**: {'✅ Có' if status_info['api_key_status'] == 'Có' else '❌ Thiếu'}")
        st.write(f"- **Corpus Size**: `{status_info['corpus_size']}` chunks")
        st.write(f"- **BM25 Corpus**: {'✅ Ready' if status_info['bm25_ready'] else '❌ Chưa ready'}")
        st.write(f"- **Semantic DB**: {'✅ Tồn tại (' + str(status_info['semantic_collection_count']) + ' records)' if status_info['semantic_collection_exists'] else '⚠️ Chưa index'}")
        st.write(f"- **Reranker Cache**: {'✅ Có sẵn' if status_info['reranker_cache_exists'] else '⚠️ Chưa tải'}")

        if not status_info['semantic_collection_exists']:
            st.warning("⚠️ Chưa có Semantic Index. Chạy `prepare-semantic` CLI để index dữ liệu thật.")

    # Override config from UI controls
    custom_config = config.copy()
    custom_config["FINAL_TOP_K"] = final_top_k
    custom_config["BM25_CANDIDATES"] = bm25_k
    custom_config["SEMANTIC_CANDIDATES"] = sem_k

    tab1, tab2, tab3, tab4 = st.tabs([
        "💬 Hỏi đáp Advanced RAG",
        "🔀 So sánh Retrieval",
        "📈 Pipeline Trace",
        "📊 Đánh giá",
    ])

    # --- TAB 1: ANSWER PIPELINE ---
    with tab1:
        st.subheader("Hỏi đáp Pháp lý với Advanced RAG")

        default_query = "Điều 7 quy định như thế nào về cơ cấu lại thời hạn trả nợ?"
        user_question = st.text_input("Nhập câu hỏi pháp lý:", value=default_query, key="tab1_question")

        if st.button("🚀 Gửi truy vấn RAG", type="primary", key="tab1_submit"):
            if not user_question.strip():
                st.error("Vui lòng nhập câu hỏi.")
            else:
                with st.spinner("Đang thực thi Advanced RAG Pipeline..."):
                    res = query_advanced_rag(
                        user_question.strip(),
                        mode=mode,
                        strategy=strategy,
                        config=custom_config,
                    )
                    st.session_state["last_query_result"] = res

        if "last_query_result" in st.session_state:
            res = st.session_state["last_query_result"]
            status = res["status"]

            # Status banner
            if status == "answered":
                st.success(f"🟢 Status: **ANSWERED** (Mode: `{res['mode']}`)")
            elif status == "insufficient_evidence":
                st.warning(f"🟡 Status: **INSUFFICIENT EVIDENCE** (Không đủ bằng chứng đạt ngưỡng confidence gate)")
            elif status == "retrieval_only":
                st.info(f"🔵 Status: **RETRIEVAL ONLY** (Đã tìm thấy bằng chứng nhưng không sinh được văn bản)")
            elif status == "reranker_unavailable":
                st.error(f"🔴 Status: **RERANKER UNAVAILABLE** (Reranker model chưa sẵn sàng)")
                st.info("💡 **Hướng dẫn**: Đảm bảo máy có kết nối Internet để tải model `BAAI/bge-reranker-v2-m3` (~2.2GB) khi chạy lần đầu.")

            # Answer & Citations
            st.markdown("### 📝 Câu trả lời")
            st.markdown(res["answer"])

            if res["citations"]:
                st.markdown("#### 📚 Trích dẫn Nguồn:")
                for c in res["citations"]:
                    st.write(f"- {c['display']}")

            if res["warnings"]:
                st.markdown("#### ⚠️ Cảnh báo:")
                for w in res["warnings"]:
                    st.caption(f"- {w}")

            # Evidence Cards
            st.markdown("---")
            st.markdown(f"### 🔍 Danh sách Bằng chứng Retrieved ({len(res['evidence'])} candidates)")

            for ev in res["evidence"]:
                acc_badge = "✅ ACCEPTED" if ev["accepted"] else "❌ REJECTED"
                page_str = f"tr. {ev['page_start']}" if ev['page_start'] == ev['page_end'] else f"tr. {ev['page_start']}-{ev['page_end']}"

                with st.expander(f"[{ev['evidence_id']}] {ev['source']} - {page_str} | Chunk: {ev['chunk_id']} ({acc_badge})"):
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        b_r = ev['bm25_rank'] if ev['bm25_rank'] is not None else "N/A"
                        b_s = f"{ev['bm25_score']:.4f}" if ev['bm25_score'] is not None else "N/A"
                        st.metric("BM25", f"Rank {b_r}", f"Score: {b_s}")
                    with col_b:
                        s_r = ev['semantic_rank'] if ev['semantic_rank'] is not None else "N/A"
                        s_d = f"{ev['semantic_distance']:.4f}" if ev['semantic_distance'] is not None else "N/A"
                        st.metric("Semantic", f"Rank {s_r}", f"Dist: {s_d}")
                    with col_c:
                        f_r = ev['fused_rank'] if ev['fused_rank'] is not None else "N/A"
                        r_s = f"{ev['rrf_score']:.6f}" if ev['rrf_score'] is not None else "N/A"
                        st.metric("RRF Fusion", f"Rank {f_r}", f"Score: {r_s}")
                    with col_d:
                        rk_r = ev['rerank_rank'] if ev['rerank_rank'] is not None else "N/A"
                        rk_s = f"{ev['rerank_score']:.6f}" if ev['rerank_score'] is not None else "N/A"
                        ch = f"{ev['rank_change']:+d}" if ev['rank_change'] is not None else "0"
                        st.metric("Rerank", f"Rank {rk_r}", f"Score: {rk_s} ({ch})")

                    st.markdown("**Nội dung văn bản:**")
                    st.write(ev["text"])

    # --- TAB 2: RETRIEVAL COMPARISON ---
    with tab2:
        st.subheader("🔀 So sánh 4 Retrieval Modes trên cùng câu hỏi")
        st.caption("Chỉ thực hiện retrieval và rerank, KHÔNG phát sinh 4 lần gọi Generation LLM API.")

        comp_query = st.text_input("Nhập câu hỏi để so sánh:", value="Khách hàng gặp khó khăn tài chính được gia hạn trả nợ thế nào?", key="tab2_question")

        if st.button("📊 So sánh Modes", type="primary", key="tab2_submit"):
            with st.spinner("Đang truy xuất dữ liệu qua 4 modes..."):
                comp_res = compare_retrieval_modes(
                    comp_query.strip(),
                    strategy=strategy,
                    config=custom_config,
                )
                st.session_state["last_compare_result"] = comp_res

        if "last_compare_result" in st.session_state:
            comp_res = st.session_state["last_compare_result"]

            st.markdown("### ⏱️ Latency từng Mode (ms)")
            l_cols = st.columns(4)
            for idx, (m_name, lat) in enumerate(comp_res["latencies_ms"].items()):
                with l_cols[idx]:
                    st.metric(m_name.upper(), f"{lat:.2f} ms")

            if comp_res.get("rerank_error"):
                st.error(f"Lỗi Rerank: {comp_res['rerank_error']}")

            st.markdown("---")
            st.markdown("### 📋 Bảng Tổng hợp Thứ hạng Candidates qua từng Tầng")

            # Convert table to DataFrame-friendly dict
            table_data = []
            for row in comp_res["comparison_table"]:
                table_data.append({
                    "Chunk ID": row["chunk_id"],
                    "BM25 Rank": row["bm25_rank"] if row["bm25_rank"] is not None else "-",
                    "Semantic Rank": row["semantic_rank"] if row["semantic_rank"] is not None else "-",
                    "Fused Rank": row["fused_rank"] if row["fused_rank"] is not None else "-",
                    "Rerank Rank": row["rerank_rank"] if row["rerank_rank"] is not None else "-",
                    "Rank Movement": f"{row['rank_change']:+d}" if row["rank_change"] is not None else "-",
                    "Modes Xuất Hiện": ", ".join(row["final_modes"]),
                })
            st.dataframe(table_data, use_container_width=True)

            st.markdown("---")
            st.markdown("### 📑 Chi tiết Top-K Candidates theo từng Mode")
            c1, c2, c3, c4 = st.columns(4)

            modes_list = ["bm25", "semantic", "hybrid", "hybrid_rerank"]
            cols_list = [c1, c2, c3, c4]

            for m_name, col in zip(modes_list, cols_list):
                with col:
                    st.markdown(f"#### {m_name.upper()}")
                    cands = comp_res["mode_candidates"].get(m_name, [])
                    if not cands:
                        st.caption("Không có candidate / Lỗi mode")
                    for c in cands:
                        rk = c.get("rerank_rank") or c.get("fused_rank") or c.get("semantic_rank") or c.get("bm25_rank") or "-"
                        sc_val = c.get("rerank_score") or c.get("rrf_score") or c.get("semantic_distance") or c.get("bm25_score") or 0.0
                        st.markdown(f"**[{rk}] `{c['chunk_id']}`**")
                        st.caption(f"Score/Dist: `{sc_val}`")
                        st.text(c["text"][:70] + "...")
                        st.divider()

    # --- TAB 3: PIPELINE TRACE ---
    with tab3:
        st.subheader("📈 Pipeline Trace & Luồng Dữ liệu")

        if "last_query_result" in st.session_state:
            res = st.session_state["last_query_result"]
            tr = res["trace"]

            st.markdown("### 🔄 Sơ đồ Chuyển đổi Số lượng Candidate qua các Tầng")
            t_col1, t_col2, t_col3, t_col4, t_col5 = st.columns(5)
            with t_col1:
                st.metric("1. BM25 Candidates", f"{tr['bm25_candidates']}")
            with t_col2:
                st.metric("2. Semantic Candidates", f"{tr['semantic_candidates']}")
            with t_col3:
                st.metric("3. Union (Overlap)", f"{tr['union']} ({tr['overlap']})")
            with t_col4:
                st.metric("4. Reranked Pool", f"{tr['reranked']}")
            with t_col5:
                st.metric("5. Accepted Final", f"{tr['accepted']}")

            st.markdown("---")
            st.markdown("### ⏱️ Phân bổ Thời gian Xử lý (Latency Breakdown)")
            l_col1, l_col2, l_col3, l_col4, l_col5, l_col6 = st.columns(6)
            lat = tr["latency_ms"]
            with l_col1:
                st.metric("BM25", f"{lat['bm25']} ms")
            with l_col2:
                st.metric("Semantic", f"{lat['semantic']} ms")
            with l_col3:
                st.metric("Fusion", f"{lat['fusion']} ms")
            with l_col4:
                st.metric("Rerank", f"{lat['rerank']} ms")
            with l_col5:
                st.metric("Generation", f"{lat['generation']} ms")
            with l_col6:
                st.metric("TOTAL", f"{lat['total']} ms", delta="ms")

        else:
            st.info("Chạy một câu hỏi tại Tab 'Hỏi đáp Advanced RAG' để xem dữ liệu trace thời gian thực.")

        st.divider()
        st.markdown("### 💡 Ghi chú Thang đo & Ý nghĩa Chỉ số:")
        st.markdown("""
        - **BM25 Score**: Điểm trùng khớp từ khóa (Lexical matching). Điểm càng **cao** càng tốt.
        - **Cosine Distance**: Khoảng cách ngữ nghĩa giữa Query Vector và Chunk Vector. Khoảng cách càng **thấp** (gần `0.0`) càng tốt.
        - **RRF Score**: Điểm hợp nhất vị trí thứ hạng Reciprocal Rank Fusion. Điểm càng **cao** càng tốt.
        - **Rerank Score**: Điểm tương quan chấm bởi Cross-Encoder (`BAAI/bge-reranker-v2-m3`) đã chuẩn hóa qua hàm Sigmoid $[0, 1]$. Điểm càng **cao** càng tốt. *(Lưu ý: Rerank score không phải là xác suất đúng).*
        """)

    # --- TAB 4: EVALUATION ---
    with tab4:
        st.subheader("📊 Báo cáo Đánh giá Offline (Evaluation Reports)")
        st.caption("Chỉ đọc file báo cáo JSON đã tạo sẵn trong thư mục `reports/`. Không tự chạy API hàng loạt khi mở ứng dụng.")

        reports_dir = BASE_DIR / "reports"
        json_reports = sorted(list(reports_dir.glob("*.json")))

        if not json_reports:
            st.warning("⚠️ Chưa có file báo cáo JSON nào trong `rag_foundation/buoi_08/reports/`.")
            st.info("💡 **Hướng dẫn**: Chạy script offline evaluator từ terminal để tạo báo cáo:\n"
                    "```powershell\n"
                    ".\\rag_foundation\\buoi_05\\.venv\\Scripts\\python.exe rag_foundation/buoi_08/evaluate.py --strategy hierarchical --k 5\n"
                    "```")
        else:
            report_names = [f.name for f in json_reports]
            selected_report = st.selectbox("Chọn file báo cáo đánh giá:", options=report_names, index=len(report_names) - 1)

            report_file = reports_dir / selected_report
            try:
                with open(report_file, "r", encoding="utf-8") as f:
                    rep_data = json.load(f)

                st.markdown(f"**Báo cáo**: `{selected_report}` | **Thời gian tạo**: `{rep_data.get('timestamp', 'N/A')}`")

                if rep_data.get("has_unreviewed_gold"):
                    st.warning("⚠️ **CẢNH BÁO**: Tập câu hỏi benchmark chứa gold labels có `needs_human_review=true`. Kết quả đánh giá chỉ mang tính tham khảo, không tuyên bố chiến thắng chính thức.")

                st.markdown("### 🏆 Bảng Chỉ số Đánh giá Retrieval theo Mode (K={})".format(rep_data.get("k", 5)))

                metrics_summary = rep_data.get("metrics_summary", {})
                eval_table = []
                for m_name, m_vals in metrics_summary.items():
                    eval_table.append({
                        "Mode": m_name.upper(),
                        "Recall@K": f"{m_vals.get('recall', 0.0):.4f}",
                        "MRR@K": f"{m_vals.get('mrr', 0.0):.4f}",
                        "nDCG@K": f"{m_vals.get('ndcg', 0.0):.4f}",
                        "Mean Latency (ms)": f"{m_vals.get('mean_latency_ms', 0.0):.2f}",
                        "P50 Latency (ms)": f"{m_vals.get('p50_latency_ms', 0.0):.2f}",
                    })

                st.dataframe(eval_table, use_container_width=True)

            except Exception as e:
                st.error(f"Lỗi đọc file báo cáo '{selected_report}': {e}")


if __name__ == "__main__":
    main()
