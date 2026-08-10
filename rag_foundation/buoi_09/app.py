"""
app.py - Streamlit Interface cho Buổi 09 (Multi-query Expansion & Parent-Child Retrieval).

Triển khai 5 Tabs đặc trưng:
1. Ask Advanced RAG (Answer & Citations)
2. Query Fan-out (Cards Q0..Qn & Query-Child Matrix)
3. Parent-Child Explorer (Hierarchical Tree & Rank Movement)
4. Mode Comparison (So sánh 4 modes retrieval-only)
5. Evaluation (Đánh giá benchmark)
"""

import json
import os
import sys
import time
from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from hierarchical_rag import (
    load_config_buoi_09,
    hierarchy_status,
    build_and_save_hierarchy_store,
    answer_hierarchical_rag,
    compare_retrieval_modes,
    HIERARCHY_STORE_DIR,
)
from advanced_rag import (
    get_collection_name,
    get_chroma_client,
    index_command,
)

# -----------------------------------------------------------------------------
# UI Helper Functions (Thuần Python, dễ Unit Test)
# -----------------------------------------------------------------------------

def build_query_child_matrix(child_hits: list[dict], query_items: list[dict]) -> pd.DataFrame:
    """
    Tạo ma trận Query-Child: Hàng là Child ID, Cột là các truy vấn Q0..Qn và điểm số.
    """
    if not child_hits or not query_items:
        return pd.DataFrame()

    qids = [q["query_id"] for q in query_items]
    rows = []

    for ch in child_hits:
        cid = ch["child_id"]
        row_data = {"Child ID": cid}

        for qid in qids:
            rank = ch.get("per_query_ranks", {}).get(qid)
            row_data[qid] = str(rank) if rank is not None else "—"

        row_data["Support Count"] = ch.get("support_query_count", 0)
        row_data["MQ-RRF Score"] = ch.get("multi_query_rrf_score", 0.0)
        rows.append(row_data)

    df = pd.DataFrame(rows)
    return df


def format_parent_tree_node(parent: dict) -> dict:
    """
    Format dữ liệu hiển thị cho một node Parent trong Cây Parent-Child.
    """
    path_dict = parent.get("structural_path", {}) or {}
    art = path_dict.get("article") or "N/A"
    chap = path_dict.get("chapter") or "N/A"

    p_rank = parent.get("parent_rank", "N/A")
    rr_rank = parent.get("parent_rerank_rank", "N/A")
    rank_change = parent.get("parent_rank_change", 0)

    if rank_change > 0:
        change_str = f"▲ +{rank_change}"
    elif rank_change < 0:
        change_str = f"▼ {rank_change}"
    else:
        change_str = "="

    return {
        "parent_id": parent.get("parent_id"),
        "title": f"Parent [{parent.get('parent_id')}] — {art} ({chap})",
        "source": f"{parent.get('source')} (Tr. {parent.get('page_start')}-{parent.get('page_end')})",
        "rank_display": f"Rank: {p_rank} → {rr_rank} ({change_str})",
        "scores_display": f"RRF Score: {parent.get('parent_rrf_score', 0.0):.6f} | Rerank Score: {parent.get('parent_rerank_score', 0.0):.6f}",
        "anchor_child": parent.get("anchor_child_id"),
        "supporting_children": parent.get("supporting_child_ids", []),
        "supporting_queries": parent.get("support_query_ids", []),
        "ambiguous": parent.get("ambiguous", False),
        "warnings": parent.get("warnings", []),
        "text": parent.get("text", ""),
    }


def format_citation_badge(cit: dict) -> str:
    """
    Format nhãn trích dẫn cho Evidence Card.
    """
    ev_id = cit.get("evidence_id", "P?")
    src = cit.get("source", "doc")
    p_start = cit.get("page_start", "?")
    p_end = cit.get("page_end", "?")
    score = cit.get("parent_rerank_score", 0.0)
    return f"[{ev_id}] {src} (tr. {p_start}-{p_end}) | Score: {score:.4f}"


def build_mode_comparison_row(mode: str, comp_data: dict) -> dict:
    """
    Tạo dữ liệu dòng so sánh mode cho Tab 4.
    """
    unit_type = "Parent Document" if "parent" in mode else "Child Chunk"
    return {
        "Mode": mode,
        "Unit Type": unit_type,
        "Queries": comp_data.get("query_count", 1),
        "Candidates": comp_data.get("candidate_count", 0),
        "Accepted Evidence": comp_data.get("accepted_evidence_count", 0),
        "Top-1 Score": f"{comp_data.get('top1_score', 0.0):.6f}",
        "Latency (ms)": comp_data.get("total_latency_ms", 0.0),
        "Top-1 Snippet": comp_data.get("top1_snippet", ""),
    }


def map_status_to_user_guidance(status: str) -> dict:
    """
    Ánh xạ trạng thái pipeline sang thông báo và hướng xử lý giao diện người dùng.
    """
    mapping = {
        "hierarchy_not_ready": {
            "type": "error",
            "title": "Hierarchy Store chưa sẵn sàng",
            "message": "Chưa tồn tại dữ liệu phân cấp Parent-Child (storage/hierarchy/). Hãy bấm nút 'Build Hierarchy Store' ở thanh bên trái.",
        },
        "collection_not_ready": {
            "type": "error",
            "title": "Semantic Vector Collection chưa chuẩn bị",
            "message": "Collection Chroma DB chưa được index vector. Hãy bấm nút 'Prepare Semantic Index' ở thanh bên trái.",
        },
        "query_generation_unavailable": {
            "type": "warning",
            "title": "Không thể sinh Multi-Query expansion",
            "message": "Kiểm tra Gemini API Key hoặc kết nối mạng. Hệ thống đã chuyển sang chế độ Single Query (Q0).",
        },
        "multi_query_partial": {
            "type": "warning",
            "title": "Multi-Query hoàn thành một phần",
            "message": "Một số biến thể câu hỏi bị lỗi hoặc timeout. Hệ thống vẫn tiếp tục tra cứu trên các truy vấn hợp lệ còn lại.",
        },
        "reranker_unavailable": {
            "type": "error",
            "title": "Reranker Model không khả dụng",
            "message": "Không thể tải hoặc suy luận mô hình Cross-Encoder (BAAI/bge-reranker-v2-m3). Hãy kiểm tra thư viện PyTorch/Transformers.",
        },
        "insufficient_evidence": {
            "type": "warning",
            "title": "Không đủ chứng cứ tin cậy",
            "message": "Các tài liệu tìm thấy đều không đạt ngưỡng tin cậy RERANK_MIN_SCORE. Hệ thống dừng sinh câu trả lời để tránh hallucination.",
        },
        "answered": {
            "type": "success",
            "title": "Hoàn thành trả lời thành công",
            "message": "Đã tìm thấy chứng cứ phù hợp và sinh câu trả lời đính kèm trích dẫn.",
        },
    }
    return mapping.get(status, {
        "type": "info",
        "title": f"Trạng thái: {status}",
        "message": "Hệ thống đã thực thi xong.",
    })


# -----------------------------------------------------------------------------
# MAIN STREAMLIT APP
# -----------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Buổi 09 — Multi-query & Parent-Child RAG",
        page_icon="📚",
        layout="wide",
    )

    st.title("RAG Foundation — Buổi 09: Multi-query & Parent–Child Retrieval")
    st.caption("Pipeline nâng cao: Query fan-out ➔ Hybrid per query ➔ Cross-query RRF ➔ Parent expansion ➔ Parent rerank")

    # Load initial config
    try:
        config = load_config_buoi_09()
    except Exception as e:
        st.error(f"Lỗi nạp cấu hình .env: {e}")
        return

    # Check Hierarchy Store Status
    h_status = hierarchy_status()

    # Check Semantic Collection Status
    col_name = get_collection_name(strategy="hierarchical", embedding_dim=config["GEMINI_EMBEDDING_DIM"])
    client = get_chroma_client()
    try:
        col = client.get_collection(col_name)
        col_count = col.count()
        col_ready = True
    except Exception:
        col_count = 0
        col_ready = False

    # -------------------------------------------------------------------------
    # SIDEBAR WIDGETS
    # -------------------------------------------------------------------------
    st.sidebar.header("⚙️ Cấu hình RAG Pipeline")

    mode = st.sidebar.selectbox(
        "Retrieval Mode",
        options=["multi_parent", "single_parent", "multi_flat", "single_flat"],
        index=0,
        help="multi_parent là mode mặc định cho Advanced RAG Buổi 09",
    )

    multi_query_count = st.sidebar.slider("MULTI_QUERY_COUNT", 1, 5, config["MULTI_QUERY_COUNT"])
    per_query_candidates = st.sidebar.slider("PER_QUERY_CANDIDATES", 1, 50, config["PER_QUERY_CANDIDATES"])
    parent_candidates = st.sidebar.slider("PARENT_CANDIDATES", 1, 50, config["PARENT_CANDIDATES"])
    final_parent_top_k = st.sidebar.slider("FINAL_PARENT_TOP_K", 1, 10, config["FINAL_PARENT_TOP_K"])
    rerank_min_score = st.sidebar.slider("RERANK_MIN_SCORE", 0.0, 1.0, config["RERANK_MIN_SCORE"], step=0.05)

    # Runtime config updates
    config["MULTI_QUERY_COUNT"] = multi_query_count
    config["PER_QUERY_CANDIDATES"] = per_query_candidates
    config["PARENT_CANDIDATES"] = parent_candidates
    config["FINAL_PARENT_TOP_K"] = final_parent_top_k
    config["RERANK_MIN_SCORE"] = rerank_min_score

    st.sidebar.divider()
    st.sidebar.subheader("📌 Trạng thái Hệ thống")
    st.sidebar.text(f"Strategy: hierarchical")

    api_key = config.get("GEMINI_API_KEY", "")
    if api_key:
        st.sidebar.success("Gemini API Key: Có (Đã nạp)")
    else:
        st.sidebar.error("Gemini API Key: Thiếu (.env)")

    st.sidebar.caption(f"Embed Model: {config['GEMINI_EMBEDDING_MODEL']}")
    st.sidebar.caption(f"Gen Model: {config['GEMINI_GENERATION_MODEL']}")
    st.sidebar.caption(f"Reranker Model: {config['RERANKER_MODEL']}")

    st.sidebar.divider()
    if h_status.get("store_exists"):
        st.sidebar.success(f"Hierarchy Store: Ready ({h_status['total_children']} children, {h_status['total_parents']} parents)")
    else:
        st.sidebar.warning("Hierarchy Store: Missing/Stale")

    if col_ready:
        st.sidebar.success(f"Semantic Index: Ready ({col_count} vectors)")
    else:
        st.sidebar.warning("Semantic Index: Missing")

    st.sidebar.divider()
    st.sidebar.subheader("🛠️ Hành động Quản trị")

    if st.sidebar.button("Build Hierarchy Store"):
        with st.spinner("Đang xây dựng Hierarchy Store..."):
            try:
                res = build_and_save_hierarchy_store(config=config)
                st.sidebar.success(f"Thành công! {res['total_children']} children, {res['total_parents']} parents.")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Build thất bại: {e}")

    if st.sidebar.button("Prepare Semantic Index"):
        with st.spinner("Đang index vector vào Chroma DB..."):
            try:
                res = index_command(strategy="hierarchical", reset=False)
                st.sidebar.success("Index Semantic thành công!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Index thất bại: {e}")

    # Initialize Session State
    if "latest_query_result" not in st.session_state:
        st.session_state["latest_query_result"] = None

    # -------------------------------------------------------------------------
    # TABS NAVIGATION
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Ask Advanced RAG",
        "🔀 Query Fan-out",
        "🌳 Parent–Child Explorer",
        "📊 Mode Comparison",
        "📈 Evaluation",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: ASK ADVANCED RAG
    # -------------------------------------------------------------------------
    with tab1:
        st.header("Hỏi đáp Advanced RAG")

        default_q = "Điều kiện vay vốn và các nhu cầu vốn không được cho vay được quy định thế nào?"
        question = st.text_area("Nhập câu hỏi pháp lý ngân hàng:", value=default_q, height=100)

        if st.button("🚀 Chạy RAG Pipeline", type="primary"):
            if not question.strip():
                st.warning("Vui lòng nhập câu hỏi.")
            else:
                with st.spinner("Đang thực thi Multi-Query Expansion, Retrieval, Parent Aggregation, Reranking & Answer Generation..."):
                    res = answer_hierarchical_rag(
                        question=question,
                        mode=mode,
                        config=config,
                    )
                    st.session_state["latest_query_result"] = res

        q_res = st.session_state["latest_query_result"]

        if q_res:
            st.divider()
            guidance = map_status_to_user_guidance(q_res["status"])
            if guidance["type"] == "error":
                st.error(f"**{guidance['title']}**: {guidance['message']}")
            elif guidance["type"] == "warning":
                st.warning(f"**{guidance['title']}**: {guidance['message']}")
            else:
                st.success(f"**{guidance['title']}**")

            # Metrics bar
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                st.metric("Pipeline Mode", q_res.get("mode", mode))
            with m_col2:
                lat = q_res.get("stage_latencies_ms", {}).get("total", 0.0)
                st.metric("Total Latency", f"{lat:.1f} ms")
            with m_col3:
                gen_calls = q_res.get("api_call_counts", {}).get("generation_api_calls", 0)
                st.metric("Generation Calls", f"{gen_calls} API Call(s)")
            with m_col4:
                emb_calls = q_res.get("api_call_counts", {}).get("embedding_api_calls", 0)
                st.metric("Embedding Calls", f"{emb_calls} Vector Call(s)")

            # Answer text
            if q_res.get("answer"):
                st.subheader("💡 Câu trả lời:")
                st.markdown(q_res["answer"])

            # Citations
            if q_res.get("citations"):
                st.subheader("📌 Trích dẫn chứng cứ (Citations):")
                for cit in q_res["citations"]:
                    st.info(format_citation_badge(cit))

            # Evidence Cards
            if q_res.get("accepted_evidence"):
                st.subheader("📄 Chi tiết Accepted Evidence Cards:")
                for idx, ev in enumerate(q_res["accepted_evidence"], start=1):
                    art = ev.get("structural_path", {}).get("article") or "Trích đoạn"
                    score = ev.get("parent_rerank_score", ev.get("rerank_score", 0.0))
                    with st.expander(f"Evidence [{idx}] — {ev.get('source')} | {art} (Score: {score:.4f})"):
                        st.markdown(f"**Text:**\n{ev['text']}")
                        st.caption(f"Anchor Child: {ev.get('anchor_child_id', ev.get('child_id'))}")

    # -------------------------------------------------------------------------
    # TAB 2: QUERY FAN-OUT & MATRIX
    # -------------------------------------------------------------------------
    with tab2:
        st.header("Query Fan-out & Query-Child Matrix")

        q_res = st.session_state.get("latest_query_result")
        if not q_res or "query_set" not in q_res or not q_res["query_set"]:
            st.info("Hãy chạy pipeline ở Tab 1 để xem thông tin Multi-Query Fan-out.")
        else:
            q_set = q_res["query_set"]
            queries = q_set.get("queries", [])

            st.subheader(f"1. Danh sách Queries Fan-out ({len(queries)} Queries)")

            q_cols = st.columns(min(len(queries), 4))
            for idx, q_item in enumerate(queries):
                col_idx = idx % len(q_cols)
                with q_cols[col_idx]:
                    if q_item["origin"] == "original":
                        st.success(f"**[{q_item['query_id']} Original]**\n\n'{q_item['text']}'\n\nFocus: {q_item['focus']} | Weight: {q_item['weight']}")
                    else:
                        st.info(f"**[{q_item['query_id']} Generated]**\n\n'{q_item['text']}'\n\nFocus: {q_item['focus']} | Weight: {q_item['weight']}")

            st.divider()
            st.subheader("2. Query–Child Hit Rank Matrix")
            st.caption("Hiển thị Rank của từng Child Chunk trong từng Query (Q0..Qn) cùng điểm Cross-Query RRF Score.")

            child_hits = q_res.get("child_hits", [])
            if child_hits:
                df_matrix = build_query_child_matrix(child_hits, queries)
                st.dataframe(df_matrix, use_container_width=True)
            else:
                st.warning("Không có dữ liệu Child Hits trong kết quả gần nhất.")

    # -------------------------------------------------------------------------
    # TAB 3: PARENT-CHILD EXPLORER
    # -------------------------------------------------------------------------
    with tab3:
        st.header("Parent–Child Explorer & Rank Movement")

        q_res = st.session_state.get("latest_query_result")
        if not q_res or "candidates" not in q_res or not q_res["candidates"]:
            st.info("Hãy chạy pipeline ở Tab 1 để khám phá cây Parent-Child.")
        else:
            cands = q_res["candidates"]
            if "parent_id" not in cands[0]:
                st.warning("Kết quả hiện tại ở mode Flat (Child-level). Hãy chuyển sang mode 'multi_parent' hoặc 'single_parent' ở thanh bên trái để xem cây Parent-Child.")
            else:
                st.subheader(f"Cây Phân cấp Parent Documents ({len(cands)} Candidates)")

                for idx, parent in enumerate(cands, start=1):
                    tree_node = format_parent_tree_node(parent)

                    with st.expander(f"{idx}. {tree_node['title']} | {tree_node['rank_display']}"):
                        st.write(f"**Nguồn:** {tree_node['source']}")
                        st.write(f"**Score:** {tree_node['scores_display']}")
                        st.write(f"**Anchor Child:** `{tree_node['anchor_child']}`")
                        st.write(f"**Supporting Children:** `{tree_node['supporting_children']}`")
                        st.write(f"**Supporting Queries:** `{tree_node['supporting_queries']}`")

                        if tree_node["ambiguous"]:
                            st.warning(f"Cảnh báo phân cấp (Ambiguous): {tree_node['warnings']}")

                        st.markdown("**Nội dung Parent Document Context:**")
                        st.code(tree_node["text"], language="text")

    # -------------------------------------------------------------------------
    # TAB 4: MODE COMPARISON
    # -------------------------------------------------------------------------
    with tab4:
        st.header("Mode Comparison (Retrieval-Only)")
        st.caption("So sánh độc lập 4 modes trên cùng một câu hỏi. Tầng này **KHÔNG gọi LLM Answer Generation**.")

        comp_q = st.text_input("Câu hỏi so sánh:", value="Điều kiện vay vốn và các nhu cầu vốn không được cho vay là gì?")

        if st.button("📊 Chạy So sánh 4 Modes"):
            with st.spinner("Đang chạy so sánh retrieval & rerank trên 4 modes..."):
                comp_res = compare_retrieval_modes(comp_q, config=config)

                rows = []
                for m, data in comp_res["comparison"].items():
                    rows.append(build_mode_comparison_row(m, data))

                df_comp = pd.DataFrame(rows)
                st.dataframe(df_comp, use_container_width=True)

                st.info("Lưu ý: Bảng so sánh hiển thị hiệu năng Retrieval & Reranking. Không đưa ra kết luận mode thắng nếu chưa có nhãn benchmark chuẩn.")

    # -------------------------------------------------------------------------
    # TAB 5: EVALUATION
    # -------------------------------------------------------------------------
    with tab5:
        st.header("Báo cáo Đánh giá Benchmark (Offline Report)")

        report_file = BASE_DIR / "reports" / "latest_evaluation.json"

        if not report_file.exists():
            st.info("Chưa có báo cáo đánh giá nào trong `reports/latest_evaluation.json`. Hãy chạy `evaluate.py` qua CLI để tạo báo cáo.")
        else:
            try:
                with open(report_file, "r", encoding="utf-8") as f:
                    report_data = json.load(f)

                st.subheader("Chỉ số Đánh giá Retrieval & RAG:")
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Child Recall@K", f"{report_data.get('child_recall_k', 0.0):.4f}")
                with m2:
                    st.metric("Parent Recall@K", f"{report_data.get('parent_recall_k', 0.0):.4f}")
                with m3:
                    st.metric("MRR@K", f"{report_data.get('mrr_k', 0.0):.4f}")
                with m4:
                    st.metric("nDCG@K", f"{report_data.get('ndcg_k', 0.0):.4f}")

                if report_data.get("needs_human_review"):
                    st.warning("⚠️ Báo cáo có đánh dấu `needs_human_review=true`. Một số câu hỏi benchmark chưa có nhãn gold chuẩn.")

                st.json(report_data)

            except Exception as e:
                st.error(f"Lỗi đọc file báo cáo evaluation: {e}")


if __name__ == "__main__":
    main()
