"""
hierarchical_rag.py - Multi-Query Expansion & Parent-Child Retrieval cho Buổi 09.

Triển khai:
- Config Validation Buổi 09
- Hierarchy Registry Builder (Child resolution & Parent Document Aggregation)
- Multi-Query Expansion Generator (Q0 original + Q1..Qn variants) với In-Process Cache
- Multi-Query Hybrid Child Search & Cross-Query RRF Fusion
- Child-to-Parent Mapping & Parent Aggregation ("Retrieve Child, Return Parent")
- Cross-Encoder Parent/Child Reranking, Evidence Gating & Citation-based Answer Generation
- Atomic Store Management (children.json, parents.json, manifest.json)
- CLI Subcommands: hierarchy-audit, build-hierarchy, hierarchy-status, expand-query, multi-child, parent-retrieve, query, compare
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from dotenv import dotenv_values
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag import load_chunks, ALLOWED_STRATEGIES
from advanced_rag import (
    load_config,
    search_hybrid_retrieval,
    get_reranker_model,
    RerankerUnavailableError,
)

HIERARCHY_STORE_DIR = BASE_DIR / "storage" / "hierarchy"

_QUERY_EXPANSION_CACHE = {}


def load_config_buoi_09(env_path: str | Path = None) -> dict:
    """
    Nạp và validate cấu hình độc lập cho Buổi 09.
    """
    config = load_config(env_path)

    target_env = Path(env_path) if env_path else BASE_DIR / ".env"
    env_vars = {}
    if target_env.exists():
        env_vars = dotenv_values(target_env)

    try:
        multi_query_count = int(env_vars.get("MULTI_QUERY_COUNT", 3))
    except ValueError:
        raise ValueError("MULTI_QUERY_COUNT trong .env phải là số nguyên.")
    if not (1 <= multi_query_count <= 5):
        raise ValueError(f"MULTI_QUERY_COUNT ({multi_query_count}) phải từ 1 đến 5.")

    try:
        multi_query_max_chars = int(env_vars.get("MULTI_QUERY_MAX_CHARS", 300))
    except ValueError:
        raise ValueError("MULTI_QUERY_MAX_CHARS phải là số nguyên.")
    if not (50 <= multi_query_max_chars <= 1000):
        raise ValueError(f"MULTI_QUERY_MAX_CHARS ({multi_query_max_chars}) phải từ 50 đến 1000.")

    try:
        multi_query_temp = float(env_vars.get("MULTI_QUERY_TEMPERATURE", 0.2))
    except ValueError:
        raise ValueError("MULTI_QUERY_TEMPERATURE phải là số thực.")
    if not (0.0 <= multi_query_temp <= 1.0):
        raise ValueError(f"MULTI_QUERY_TEMPERATURE ({multi_query_temp}) phải từ 0.0 đến 1.0.")

    try:
        multi_query_orig_w = float(env_vars.get("MULTI_QUERY_ORIGINAL_WEIGHT", 1.5))
        multi_query_var_w = float(env_vars.get("MULTI_QUERY_VARIANT_WEIGHT", 1.0))
    except ValueError:
        raise ValueError("MULTI_QUERY weights phải là số thực.")
    if multi_query_orig_w < 0.0 or multi_query_var_w < 0.0:
        raise ValueError("MULTI_QUERY weights không được âm.")
    if multi_query_orig_w == 0.0 and multi_query_var_w == 0.0:
        raise ValueError("MULTI_QUERY weights không thể đồng thời bằng 0.")

    try:
        multi_query_rrf_k = float(env_vars.get("MULTI_QUERY_RRF_K", 60))
    except ValueError:
        raise ValueError("MULTI_QUERY_RRF_K phải là số thực hoặc số nguyên.")
    if multi_query_rrf_k <= 0:
        raise ValueError(f"MULTI_QUERY_RRF_K ({multi_query_rrf_k}) phải lớn hơn 0.")

    try:
        per_query_candidates = int(env_vars.get("PER_QUERY_CANDIDATES", 12))
    except ValueError:
        raise ValueError("PER_QUERY_CANDIDATES phải là số nguyên.")
    if not (1 <= per_query_candidates <= 100):
        raise ValueError(f"PER_QUERY_CANDIDATES ({per_query_candidates}) phải từ 1 đến 100.")

    try:
        parent_max_chars = int(env_vars.get("PARENT_MAX_CHARS", 6000))
    except ValueError:
        raise ValueError("PARENT_MAX_CHARS phải là số nguyên.")
    if not (1000 <= parent_max_chars <= 20000):
        raise ValueError(f"PARENT_MAX_CHARS ({parent_max_chars}) phải từ 1000 đến 20000.")

    try:
        parent_score_child_limit = int(env_vars.get("PARENT_SCORE_CHILD_LIMIT", 3))
    except ValueError:
        raise ValueError("PARENT_SCORE_CHILD_LIMIT phải là số nguyên.")
    if not (1 <= parent_score_child_limit <= 20):
        raise ValueError(f"PARENT_SCORE_CHILD_LIMIT ({parent_score_child_limit}) phải từ 1 đến 20.")

    try:
        parent_rrf_k = float(env_vars.get("PARENT_RRF_K", 60))
    except ValueError:
        raise ValueError("PARENT_RRF_K phải là số thực hoặc số nguyên.")
    if parent_rrf_k <= 0:
        raise ValueError(f"PARENT_RRF_K ({parent_rrf_k}) phải lớn hơn 0.")

    try:
        parent_candidates = int(env_vars.get("PARENT_CANDIDATES", 10))
    except ValueError:
        raise ValueError("PARENT_CANDIDATES phải là số nguyên.")
    if not (1 <= parent_candidates <= 100):
        raise ValueError(f"PARENT_CANDIDATES ({parent_candidates}) phải từ 1 đến 100.")

    try:
        final_parent_top_k = int(env_vars.get("FINAL_PARENT_TOP_K", 3))
    except ValueError:
        raise ValueError("FINAL_PARENT_TOP_K phải là số nguyên.")
    if not (1 <= final_parent_top_k <= parent_candidates):
        raise ValueError(
            f"FINAL_PARENT_TOP_K ({final_parent_top_k}) không được lớn hơn PARENT_CANDIDATES ({parent_candidates})."
        )

    try:
        total_context_max_chars = int(env_vars.get("TOTAL_CONTEXT_MAX_CHARS", 16000))
    except ValueError:
        raise ValueError("TOTAL_CONTEXT_MAX_CHARS phải là số nguyên.")
    if total_context_max_chars < parent_max_chars:
        raise ValueError(
            f"TOTAL_CONTEXT_MAX_CHARS ({total_context_max_chars}) không được nhỏ hơn PARENT_MAX_CHARS ({parent_max_chars})."
        )

    config.update({
        "MULTI_QUERY_COUNT": multi_query_count,
        "MULTI_QUERY_MAX_CHARS": multi_query_max_chars,
        "MULTI_QUERY_TEMPERATURE": multi_query_temp,
        "MULTI_QUERY_ORIGINAL_WEIGHT": multi_query_orig_w,
        "MULTI_QUERY_VARIANT_WEIGHT": multi_query_var_w,
        "MULTI_QUERY_RRF_K": multi_query_rrf_k,
        "PER_QUERY_CANDIDATES": per_query_candidates,
        "PARENT_MAX_CHARS": parent_max_chars,
        "PARENT_SCORE_CHILD_LIMIT": parent_score_child_limit,
        "PARENT_RRF_K": parent_rrf_k,
        "PARENT_CANDIDATES": parent_candidates,
        "FINAL_PARENT_TOP_K": final_parent_top_k,
        "TOTAL_CONTEXT_MAX_CHARS": total_context_max_chars,
    })
    return config


def normalize_query_key(text: str) -> str:
    """
    Chuẩn hóa query text để so sánh trùng lặp: NFC, lower case, whitespace gọn.
    """
    norm = unicodedata.normalize("NFC", text).casefold().strip()
    return re.sub(r"\s+", " ", norm)


def expand_question(
    question: str,
    config: dict = None,
    query_generator_fn=None,
) -> dict:
    """
    Multi-Query Expansion Generator: Giữ nguyên Q0 và sinh các biến thể Q1..Qn.
    """
    t_start = time.perf_counter()
    if config is None:
        config = load_config_buoi_09()

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Câu hỏi không được để rỗng.")

    q0_clean = unicodedata.normalize("NFC", question.strip())
    q0_key = normalize_query_key(q0_clean)

    if len(q0_clean) > config["MULTI_QUERY_MAX_CHARS"]:
        raise ValueError(f"Câu hỏi vượt quá giới hạn MULTI_QUERY_MAX_CHARS ({config['MULTI_QUERY_MAX_CHARS']} ký tự).")

    cache_key = hashlib.sha256(
        f"{q0_key}::{config['MULTI_QUERY_COUNT']}::{config['MULTI_QUERY_TEMPERATURE']}::{config['GEMINI_GENERATION_MODEL']}".encode("utf-8")
    ).hexdigest()

    if cache_key in _QUERY_EXPANSION_CACHE:
        cached_result = dict(_QUERY_EXPANSION_CACHE[cache_key])
        cached_result["cache_hit"] = True
        cached_result["generation_latency_ms"] = 0.0
        return cached_result

    q0_item = {
        "query_id": "Q0",
        "text": q0_clean,
        "origin": "original",
        "focus": "original_intent",
        "weight": config["MULTI_QUERY_ORIGINAL_WEIGHT"],
    }

    q0_articles = set(re.findall(r"Điều\s+\d+", q0_clean, re.IGNORECASE))

    generated_variants = []
    dropped_duplicate_count = 0
    warnings = []
    status = "ready"

    gen_count = config["MULTI_QUERY_COUNT"]

    if query_generator_fn is not None:
        try:
            raw_variants = query_generator_fn(q0_clean, gen_count, config)
        except Exception as e:
            status = "query_generation_unavailable"
            warnings.append(f"Lỗi Mock Query Generator: {e}")
            raw_variants = []
    else:
        api_key = config.get("GEMINI_API_KEY", "")
        if not api_key:
            status = "query_generation_unavailable"
            warnings.append("Thiếu GEMINI_API_KEY để gọi Multi-Query Expansion API.")
            raw_variants = []
        else:
            prompt = (
                f"Bạn là chuyên gia tra cứu văn bản pháp luật ngân hàng Việt Nam.\n"
                f"Nhiệm vụ: Dựa trên câu hỏi pháp lý gốc bên dưới, hãy tạo đúng {gen_count} biến thể câu hỏi tìm kiếm (search query variants) khác nhau để tra cứu tài liệu.\n\n"
                f"QUY TẮC BẮT BUỘC:\n"
                f"1. KHÔNG trả lời câu hỏi. KHÔNG thêm thông tin hay kết luận ngoài câu hỏi.\n"
                f"2. Phân loại focus của các biến thể vào 1 trong 3 nhóm:\n"
                f"   - 'exact_legal_terms': dùng thuật ngữ pháp lý chính xác\n"
                f"   - 'paraphrase': diễn đạt tương đương\n"
                f"   - 'missing_aspect': tập trung khía cạnh phụ của câu hỏi\n"
                f"3. Nếu câu hỏi gốc có chứa số Điều, Khoản, Thông tư... BẮT BUỘC giữ nguyên số hiệu đó trong ít nhất một biến thể. KHÔNG tự bịa số Điều mới.\n"
                f"4. Trả về đúng định dạng JSON:\n"
                f"{{\n"
                f'  "queries": [\n'
                f'    {{"text": "nội dung biến thể 1", "focus": "exact_legal_terms"}},\n'
                f'    {{"text": "nội dung biến thể 2", "focus": "paraphrase"}}\n'
                f"  ]\n"
                f"}}\n\n"
                f"CÂU HỎI GỐC: {q0_clean}"
            )

            try:
                gen_client = genai.Client(api_key=api_key)
                response = gen_client.models.generate_content(
                    model=config["GEMINI_GENERATION_MODEL"],
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=config["MULTI_QUERY_TEMPERATURE"],
                    ),
                )
                resp_text = response.text or "{}"
                parsed = json.loads(resp_text)
                raw_variants = parsed.get("queries", [])
            except Exception as e:
                status = "query_generation_unavailable"
                warnings.append(f"Lỗi Gemini API khi sinh Multi-Query: {e}")
                raw_variants = []

    seen_keys = {q0_key}

    for item in raw_variants:
        if len(generated_variants) >= gen_count:
            break

        v_text = item.get("text", "")
        if not isinstance(v_text, str):
            continue

        v_clean = unicodedata.normalize("NFC", v_text.strip())
        if not v_clean or len(v_clean) > config["MULTI_QUERY_MAX_CHARS"]:
            continue

        v_key = normalize_query_key(v_clean)
        if v_key in seen_keys:
            dropped_duplicate_count += 1
            continue

        v_articles = set(re.findall(r"Điều\s+\d+", v_clean, re.IGNORECASE))
        invented_articles = v_articles - q0_articles
        if q0_articles and invented_articles:
            continue

        v_focus = item.get("focus", "paraphrase")
        if v_focus not in {"exact_legal_terms", "paraphrase", "missing_aspect"}:
            v_focus = "paraphrase"

        seen_keys.add(v_key)
        generated_variants.append({
            "text": v_clean,
            "focus": v_focus,
        })

    final_queries = [q0_item]
    for idx, var in enumerate(generated_variants, start=1):
        final_queries.append({
            "query_id": f"Q{idx}",
            "text": var["text"],
            "origin": "generated",
            "focus": var["focus"],
            "weight": config["MULTI_QUERY_VARIANT_WEIGHT"],
        })

    t_latency_ms = (time.perf_counter() - t_start) * 1000.0

    result = {
        "status": status,
        "original_question": q0_clean,
        "queries": final_queries,
        "model": config["GEMINI_GENERATION_MODEL"],
        "generation_latency_ms": round(t_latency_ms, 2),
        "dropped_duplicate_count": dropped_duplicate_count,
        "cache_hit": False,
        "warnings": warnings,
    }

    if status == "ready":
        _QUERY_EXPANSION_CACHE[cache_key] = result

    return result


def cross_query_rrf_fusion(
    per_query_results: dict[str, list[dict]],
    query_items: list[dict],
    multi_query_rrf_k: float = 60.0,
) -> tuple[list[dict], dict]:
    """
    Tầng Fusion thứ hai (Cross-Query RRF): Hợp nhất ranks của child chunks qua nhiều truy vấn Q0..Qn.
    """
    if multi_query_rrf_k <= 0:
        raise ValueError(f"multi_query_rrf_k ({multi_query_rrf_k}) phải lớn hơn 0.")

    weight_map = {q["query_id"]: q.get("weight", 1.0) for q in query_items}
    ordered_query_ids = [q["query_id"] for q in query_items if q["query_id"] in per_query_results]

    merged_map = {}

    for qid in ordered_query_ids:
        cands = per_query_results[qid]
        q_weight = weight_map.get(qid, 1.0)

        for cand in cands:
            cid = cand.get("chunk_id") or cand.get("child_id")
            if not cid:
                continue

            inner_rank = cand["fused_rank"]

            if cid in merged_map:
                existing = merged_map[cid]

                if (
                    existing["text"] != cand["text"]
                    or existing["source"] != cand["source"]
                    or existing["page_start"] != cand["page_start"]
                    or existing["page_end"] != cand["page_end"]
                ):
                    raise ValueError(f"Metadata mismatch cho child_id '{cid}' giữa các queries.")

                existing["support_query_count"] += 1
                if qid not in existing["support_query_ids"]:
                    existing["support_query_ids"].append(qid)

                existing["per_query_ranks"][qid] = inner_rank
                existing["per_query_trace"][qid] = {
                    "inner_fused_rank": inner_rank,
                    "bm25_rank": cand.get("bm25_rank"),
                    "semantic_rank": cand.get("semantic_rank"),
                }
                existing["multi_query_rrf_score"] += q_weight / (multi_query_rrf_k + inner_rank)

            else:
                merged_map[cid] = {
                    "child_id": cid,
                    "text": cand["text"],
                    "source": cand["source"],
                    "page_start": cand["page_start"],
                    "page_end": cand["page_end"],
                    "multi_query_rrf_score": q_weight / (multi_query_rrf_k + inner_rank),
                    "support_query_count": 1,
                    "support_query_ids": [qid],
                    "per_query_ranks": {qid: inner_rank},
                    "per_query_trace": {
                        qid: {
                            "inner_fused_rank": inner_rank,
                            "bm25_rank": cand.get("bm25_rank"),
                            "semantic_rank": cand.get("semantic_rank"),
                        }
                    },
                }

    fused_list = list(merged_map.values())

    for item in fused_list:
        item["best_query_rank"] = min(item["per_query_ranks"].values())
        item["multi_query_rrf_score"] = round(item["multi_query_rrf_score"], 6)

    fused_list.sort(
        key=lambda x: (
            -x["multi_query_rrf_score"],
            -x["support_query_count"],
            x["best_query_rank"],
            x["child_id"],
        )
    )

    for rank, item in enumerate(fused_list, start=1):
        item["multi_query_rank"] = rank

    overlap_dist = {}
    for item in fused_list:
        cnt = item["support_query_count"]
        key = f"hit_by_{cnt}_queries"
        overlap_dist[key] = overlap_dist.get(key, 0) + 1

    stats = {
        "union_child_count": len(fused_list),
        "overlap_distribution": overlap_dist,
    }

    return fused_list, stats


def search_multi_query_child_hits(
    question: str,
    mode: str = "multi_parent",
    strategy: str = "hierarchical",
    config: dict = None,
    input_dir: str | Path = None,
    chroma_path: str | Path = None,
    embed_fn=None,
    query_generator_fn=None,
    hybrid_search_fn=None,
) -> dict:
    """
    Thực thi Multi-Query Child Hits Search cho cả 4 modes.
    """
    t_start_total = time.perf_counter()
    if config is None:
        config = load_config_buoi_09()

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Câu hỏi không được để rỗng.")

    if mode in {"single_flat", "single_parent"}:
        q0_clean = unicodedata.normalize("NFC", question.strip())
        queries = [{
            "query_id": "Q0",
            "text": q0_clean,
            "origin": "original",
            "focus": "original_intent",
            "weight": config["MULTI_QUERY_ORIGINAL_WEIGHT"],
        }]
        expansion_res = {
            "status": "ready",
            "original_question": q0_clean,
            "queries": queries,
            "model": "none",
            "generation_latency_ms": 0.0,
            "dropped_duplicate_count": 0,
            "cache_hit": False,
            "warnings": [],
        }
    else:
        expansion_res = expand_question(question, config=config, query_generator_fn=query_generator_fn)
        queries = expansion_res["queries"]

    per_query_results = {}
    per_query_timings_ms = {}
    per_query_result_counts = {}

    query_count_requested = len(queries)
    query_count_valid = len(queries)
    query_count_executed = 0
    query_count_failed = 0
    warnings = list(expansion_res.get("warnings", []))

    for q_item in queries:
        qid = q_item["query_id"]
        q_text = q_item["text"]

        t_q0 = time.perf_counter()
        try:
            if hybrid_search_fn is not None:
                h_res = hybrid_search_fn(q_text, config)
            else:
                h_res = search_hybrid_retrieval(
                    q_text,
                    strategy=strategy,
                    bm25_candidates_k=config["PER_QUERY_CANDIDATES"],
                    semantic_candidates_k=config["PER_QUERY_CANDIDATES"],
                    config=config,
                    input_dir=input_dir,
                    chroma_path=chroma_path,
                    embed_fn=embed_fn,
                )
            t_q_ms = (time.perf_counter() - t_q0) * 1000.0

            cands = h_res["candidates"][: config["PER_QUERY_CANDIDATES"]]
            per_query_results[qid] = cands
            per_query_timings_ms[qid] = round(t_q_ms, 2)
            per_query_result_counts[qid] = len(cands)
            query_count_executed += 1

        except Exception as e:
            query_count_failed += 1
            if qid == "Q0":
                raise RuntimeError(f"Lỗi truy vấn Hybrid Search cho Q0 (Original Question): {e}")
            else:
                warnings.append(f"Truy vấn thất bại cho {qid} ('{q_text}'): {e}")

    if not per_query_results.get("Q0"):
        raise RuntimeError("Không thể lấy kết quả truy vấn cho Q0.")

    t_f0 = time.perf_counter()
    fused_child_hits, fusion_stats = cross_query_rrf_fusion(
        per_query_results,
        queries,
        multi_query_rrf_k=config["MULTI_QUERY_RRF_K"],
    )
    t_fusion_ms = (time.perf_counter() - t_f0) * 1000.0

    t_total_ms = (time.perf_counter() - t_start_total) * 1000.0

    status = "ready"
    if query_count_failed > 0 or expansion_res["status"] == "query_generation_unavailable":
        status = "multi_query_partial"

    trace = {
        "status": status,
        "query_count_requested": query_count_requested,
        "query_count_valid": query_count_valid,
        "query_count_executed": query_count_executed,
        "query_count_failed": query_count_failed,
        "per_query_timings_ms": per_query_timings_ms,
        "per_query_result_counts": per_query_result_counts,
        "union_child_count": fusion_stats["union_child_count"],
        "overlap_distribution": fusion_stats["overlap_distribution"],
        "cross_query_fusion_latency_ms": round(t_fusion_ms, 2),
        "total_retrieval_latency_ms": round(t_total_ms, 2),
        "warnings": warnings,
    }

    return {
        "status": status,
        "original_question": expansion_res["original_question"],
        "expansion_result": expansion_res,
        "child_hits": fused_child_hits,
        "trace": trace,
    }


def search_parent_candidates(
    question: str,
    mode: str = "multi_parent",
    strategy: str = "hierarchical",
    config: dict = None,
    store_dir: str | Path = None,
    input_dir: str | Path = None,
    chroma_path: str | Path = None,
    embed_fn=None,
    query_generator_fn=None,
    hybrid_search_fn=None,
    children_store_data: list[dict] = None,
    parents_store_data: list[dict] = None,
) -> dict:
    """
    "Retrieve Child, Return Parent" Pipeline.
    """
    t_start_total = time.perf_counter()
    if config is None:
        config = load_config_buoi_09()

    target_store_dir = Path(store_dir) if store_dir else HIERARCHY_STORE_DIR

    if children_store_data is not None and parents_store_data is not None:
        children_map = {c["child_id"]: c for c in children_store_data}
        parents_map = {p["parent_id"]: p for p in parents_store_data}
    else:
        st_info = hierarchy_status(store_dir=target_store_dir)
        if not st_info.get("store_exists") or not st_info.get("manifest_exists"):
            return {
                "status": "hierarchy_not_ready",
                "original_question": question,
                "parent_candidates": [],
                "warnings": [f"Hierarchy store chưa sẵn sàng tại {target_store_dir}. Hãy chạy build-hierarchy CLI trước."],
                "trace": {"status": "hierarchy_not_ready"},
            }

        c_file = target_store_dir / "children.json"
        p_file = target_store_dir / "parents.json"

        try:
            with open(c_file, "r", encoding="utf-8") as f:
                c_list = json.load(f)
            with open(p_file, "r", encoding="utf-8") as f:
                p_list = json.load(f)

            children_map = {c["child_id"]: c for c in c_list}
            parents_map = {p["parent_id"]: p for p in p_list}
        except Exception as e:
            return {
                "status": "hierarchy_not_ready",
                "original_question": question,
                "parent_candidates": [],
                "warnings": [f"Lỗi đọc Hierarchy Store: {e}"],
                "trace": {"status": "hierarchy_not_ready"},
            }

    child_search_res = search_multi_query_child_hits(
        question=question,
        mode=mode,
        strategy=strategy,
        config=config,
        input_dir=input_dir,
        chroma_path=chroma_path,
        embed_fn=embed_fn,
        query_generator_fn=query_generator_fn,
        hybrid_search_fn=hybrid_search_fn,
    )

    fused_child_hits = child_search_res["child_hits"]
    child_trace = child_search_res["trace"]

    parent_groups = {}

    for ch in fused_child_hits:
        cid = ch["child_id"]
        if cid not in children_map:
            raise RuntimeError(f"Child ID '{cid}' phát hiện trong retrieval kết quả nhưng KHÔNG có trong children registry.")

        child_meta = children_map[cid]
        pid = child_meta.get("parent_id")
        if not pid or pid not in parents_map:
            raise RuntimeError(f"Parent ID '{pid}' tương ứng với child '{cid}' không tồn tại trong parents store.")

        if pid not in parent_groups:
            parent_groups[pid] = []
        parent_groups[pid].append(ch)

    parent_rrf_k = config["PARENT_RRF_K"]
    child_score_limit = config["PARENT_SCORE_CHILD_LIMIT"]

    parent_candidates = []

    for pid, group_child_hits in parent_groups.items():
        parent_raw_doc = parents_map[pid]
        group_child_hits.sort(key=lambda x: x["multi_query_rank"])

        anchor_child = group_child_hits[0]
        anchor_cid = anchor_child["child_id"]

        scoring_children = group_child_hits[:child_score_limit]
        scoring_child_ids = [c["child_id"] for c in scoring_children]
        supporting_child_ids = [c["child_id"] for c in group_child_hits]

        p_score = 0.0
        score_components = []
        for sc in scoring_children:
            mq_rank = sc["multi_query_rank"]
            contrib = 1.0 / (parent_rrf_k + mq_rank)
            p_score += contrib
            score_components.append(round(contrib, 6))

        sup_qids = []
        for ch in group_child_hits:
            for qid in ch["support_query_ids"]:
                if qid not in sup_qids:
                    sup_qids.append(qid)

        best_child_rank = anchor_child["multi_query_rank"]
        ref_child_meta = children_map[anchor_cid]

        p_cand = {
            "parent_id": pid,
            "source": parent_raw_doc["source"],
            "page_start": parent_raw_doc["page_start"],
            "page_end": parent_raw_doc["page_end"],
            "structural_path": ref_child_meta["structural_path"],
            "text": parent_raw_doc["text"],
            "char_count": parent_raw_doc["char_count"],
            "parent_rrf_score": round(p_score, 6),
            "anchor_child_id": anchor_cid,
            "scoring_child_ids": scoring_child_ids,
            "supporting_child_ids": supporting_child_ids,
            "support_query_ids": sup_qids,
            "best_child_rank": best_child_rank,
            "ambiguous": parent_raw_doc.get("ambiguous_child_count", 0) > 0,
            "warnings": list(parent_raw_doc.get("warnings", [])),
            "_score_components": score_components,
        }
        parent_candidates.append(p_cand)

    parent_candidates.sort(
        key=lambda x: (
            -x["parent_rrf_score"],
            -len(x["support_query_ids"]),
            x["best_child_rank"],
            x["parent_id"],
        )
    )

    for rank, p in enumerate(parent_candidates, start=1):
        p["parent_rank"] = rank

    p_cand_limit = config["PARENT_CANDIDATES"]
    after_cand_limit = parent_candidates[:p_cand_limit]
    dropped_by_cand_limit = len(parent_candidates) - len(after_cand_limit)

    total_budget = config["TOTAL_CONTEXT_MAX_CHARS"]
    final_parents = []
    current_chars = 0
    dropped_by_budget = 0
    budget_warning = None

    for idx, p in enumerate(after_cand_limit):
        p_len = p["char_count"]
        added_len = p_len + (1 if final_parents else 0)

        if final_parents and (current_chars + added_len > total_budget):
            dropped_by_budget += 1
        elif not final_parents and (p_len > total_budget):
            p["warnings"].append("oversized_first_parent_context")
            budget_warning = f"oversized_first_parent_context: Parent đầu tiên ({p['parent_id']}) dài {p_len} chars vượt TOTAL_CONTEXT_MAX_CHARS ({total_budget}). Đã giữ nguyên parent đầu tiên."
            final_parents.append(p)
            current_chars = p_len
        else:
            final_parents.append(p)
            current_chars += added_len

    t_latency_ms = (time.perf_counter() - t_start_total) * 1000.0

    total_child_chars = sum(len(c["text"]) for c in fused_child_hits)
    total_expanded_parent_chars = sum(p["char_count"] for p in final_parents)
    expansion_factor = round(total_expanded_parent_chars / total_child_chars, 2) if total_child_chars > 0 else 0.0

    children_per_parent = {p["parent_id"]: len(p["supporting_child_ids"]) for p in final_parents}
    parent_score_components = {p["parent_id"]: p.pop("_score_components") for p in final_parents}

    all_warnings = list(child_trace.get("warnings", []))
    if budget_warning:
        all_warnings.append(budget_warning)

    trace = {
        "status": child_search_res["status"],
        "input_child_hit_count": len(fused_child_hits),
        "unique_parent_count": len(parent_groups),
        "children_per_parent": children_per_parent,
        "parent_score_components": parent_score_components,
        "dropped_by_candidate_limit": dropped_by_cand_limit,
        "dropped_by_context_budget": dropped_by_budget,
        "total_child_chars": total_child_chars,
        "total_expanded_parent_chars": total_expanded_parent_chars,
        "context_expansion_factor": expansion_factor,
        "ambiguous_parent_count": sum(1 for p in final_parents if p["ambiguous"]),
        "mapping_and_aggregation_latency_ms": round(t_latency_ms, 2),
        "child_trace": child_trace,
        "warnings": all_warnings,
    }

    return {
        "status": child_search_res["status"],
        "original_question": child_search_res["original_question"],
        "mode": mode,
        "expansion_result": child_search_res["expansion_result"],
        "parent_candidates": final_parents,
        "trace": trace,
    }


def rerank_evidence_items(
    question: str,
    evidence_items: list[dict],
    config: dict,
    reranker_fn=None,
) -> tuple[list[dict], float]:
    """
    Rerank danh sách candidates (Parent Candidates hoặc Flat Child Hits) dùng Cross-Encoder với câu hỏi gốc Q0.
    """
    t0 = time.perf_counter()
    if not evidence_items:
        return [], 0.0

    if reranker_fn is not None:
        reranked_items = reranker_fn(question, evidence_items, config)
        t_ms = (time.perf_counter() - t0) * 1000.0
        return reranked_items, round(t_ms, 2)

    # Pairs are strictly (Q0, evidence_text)
    pairs = [(question, item["text"]) for item in evidence_items]

    tokenizer, model, device = get_reranker_model(config)

    import torch
    inputs = tokenizer(
        [p[0] for p in pairs],
        [p[1] for p in pairs],
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits.squeeze(-1)
        if logits.dim() == 0:
            logits = logits.unsqueeze(0)
        raw_scores = logits.cpu().tolist()

    for idx, item in enumerate(evidence_items):
        raw_score = raw_scores[idx]
        sig_score = round(1.0 / (1.0 + math.exp(-raw_score)), 6)

        if "parent_id" in item:
            item["parent_rerank_raw_score"] = round(raw_score, 6)
            item["parent_rerank_score"] = sig_score
        else:
            item["rerank_raw_score"] = round(raw_score, 6)
            item["rerank_score"] = sig_score

    # Sort key
    if "parent_id" in evidence_items[0]:
        evidence_items.sort(key=lambda x: (-x["parent_rerank_score"], x["parent_rank"], x["parent_id"]))
        for new_rank, item in enumerate(evidence_items, start=1):
            item["parent_rerank_rank"] = new_rank
            item["parent_rank_change"] = item["parent_rank"] - new_rank
    else:
        evidence_items.sort(key=lambda x: (-x["rerank_score"], x.get("multi_query_rank", x.get("fused_rank", 1)), x.get("child_id", "")))
        for new_rank, item in enumerate(evidence_items, start=1):
            item["rerank_rank"] = new_rank

    t_ms = (time.perf_counter() - t0) * 1000.0
    return evidence_items, round(t_ms, 2)


def generate_hierarchical_answer(
    question: str,
    accepted_evidence: list[dict],
    config: dict,
    llm_generator_fn=None,
) -> tuple[str, list[dict], float]:
    """
    Sinh câu trả lời từ accepted evidence (Parent candidates hoặc Flat child hits) đính kèm citations [P1], [P2]...
    """
    t0 = time.perf_counter()

    citations = []
    context_blocks = []

    for idx, ev in enumerate(accepted_evidence, start=1):
        cid_label = f"P{idx}"
        parent_id = ev.get("parent_id") or ev.get("child_id")
        anchor_cid = ev.get("anchor_child_id") or ev.get("child_id")
        sup_cids = ev.get("supporting_child_ids") or [anchor_cid]

        score = ev.get("parent_rerank_score") if "parent_rerank_score" in ev else ev.get("rerank_score")

        cit_obj = {
            "evidence_id": cid_label,
            "parent_id": parent_id,
            "anchor_child_id": anchor_cid,
            "supporting_child_ids": sup_cids,
            "source": ev.get("source"),
            "page_start": ev.get("page_start"),
            "page_end": ev.get("page_end"),
            "structural_path": ev.get("structural_path"),
            "parent_rerank_score": score,
            "ambiguous": ev.get("ambiguous", False),
            "warnings": ev.get("warnings", []),
        }
        citations.append(cit_obj)

        art_title = ev.get("structural_path", {}).get("article") if ev.get("structural_path") else "Trích đoạn"
        context_blocks.append(f"[{cid_label}] Nguồn: {ev.get('source')}, Trang {ev.get('page_start')}-{ev.get('page_end')} ({art_title}):\n{ev['text']}")

    full_context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "Bạn là trợ lý AI chuyên gia về văn bản pháp luật ngân hàng Việt Nam.\n"
        "Nhiệm vụ: Trả lời câu hỏi gốc chỉ dựa trên các đoạn văn bản chứng cứ (accepted evidence) được cung cấp bên dưới.\n\n"
        "QUY TẮC NGHÊM NGẶT:\n"
        "1. KHÔNG tự suy diễn, KHÔNG tự đưa thêm kiến thức ngoài các đoạn văn bản chứng cứ.\n"
        "2. Mỗi khẳng định trong câu trả lời BẮT BUỘC phải đính kèm trích dẫn mã chứng cứ tương ứng ngay cuối câu, ví dụ: [P1] hoặc [P1][P2].\n"
        "3. Nếu thông tin trong chứng cứ không đủ để trả lời câu hỏi, hãy nêu rõ ràng giới hạn thông tin.\n"
        "4. Tuyệt đối KHÔNG tự tạo ra mã chứng cứ, số trang, hoặc số Điều/Khoản không có trong tài liệu.\n"
    )

    user_content = f"CÂU HỎI GỐC: {question}\n\nCÁC VĂN BẢN CHỨNG CỨ:\n{full_context_str}"

    if llm_generator_fn is not None:
        answer_text = llm_generator_fn(question, accepted_evidence, config)
    else:
        api_key = config.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY để gọi Answer Generation API.")

        gen_client = genai.Client(api_key=api_key)
        response = gen_client.models.generate_content(
            model=config["GEMINI_GENERATION_MODEL"],
            contents=f"{system_prompt}\n\n{user_content}",
        )
        answer_text = response.text or "Không thể sinh câu trả lời."

    t_ms = (time.perf_counter() - t0) * 1000.0
    return answer_text, citations, round(t_ms, 2)


def answer_hierarchical_rag(
    question: str,
    mode: str = "multi_parent",
    strategy: str = "hierarchical",
    config: dict = None,
    store_dir: str | Path = None,
    input_dir: str | Path = None,
    chroma_path: str | Path = None,
    embed_fn=None,
    query_generator_fn=None,
    hybrid_search_fn=None,
    reranker_fn=None,
    llm_generator_fn=None,
    children_store_data: list[dict] = None,
    parents_store_data: list[dict] = None,
) -> dict:
    """
    Toàn bộ Answer Pipeline cho cả 4 modes (single_flat, multi_flat, single_parent, multi_parent).
    """
    t_start_pipeline = time.perf_counter()
    if config is None:
        config = load_config_buoi_09()

    if mode not in {"single_flat", "multi_flat", "single_parent", "multi_parent"}:
        raise ValueError(f"Mode '{mode}' không hợp lệ. Chọn 1 trong: single_flat, multi_flat, single_parent, multi_parent.")

    generation_api_call_count = 0
    embedding_api_call_count = 0
    warnings = []

    # 1. Retrieval Stage
    if mode in {"single_parent", "multi_parent"}:
        p_res = search_parent_candidates(
            question=question,
            mode=mode,
            strategy=strategy,
            config=config,
            store_dir=store_dir,
            input_dir=input_dir,
            chroma_path=chroma_path,
            embed_fn=embed_fn,
            query_generator_fn=query_generator_fn,
            hybrid_search_fn=hybrid_search_fn,
            children_store_data=children_store_data,
            parents_store_data=parents_store_data,
        )

        if p_res["status"] == "hierarchy_not_ready":
            return {
                "status": "hierarchy_not_ready",
                "mode": mode,
                "original_question": question,
                "warnings": p_res["warnings"],
            }

        candidates = p_res["parent_candidates"]
        expansion_res = p_res["expansion_result"]
        retrieval_status = p_res["status"]
        warnings.extend(p_res["trace"].get("warnings", []))
    else:
        child_search_res = search_multi_query_child_hits(
            question=question,
            mode=mode,
            strategy=strategy,
            config=config,
            input_dir=input_dir,
            chroma_path=chroma_path,
            embed_fn=embed_fn,
            query_generator_fn=query_generator_fn,
            hybrid_search_fn=hybrid_search_fn,
        )
        candidates = child_search_res["child_hits"]
        expansion_res = child_search_res["expansion_result"]
        retrieval_status = child_search_res["status"]
        warnings.extend(child_search_res["trace"].get("warnings", []))

    if mode in {"multi_flat", "multi_parent"} and expansion_res.get("model") != "none":
        generation_api_call_count += 1

    embedding_api_call_count += len(expansion_res.get("queries", [1]))

    # 2. Reranking Stage
    try:
        reranked_candidates, t_rerank_ms = rerank_evidence_items(
            question=expansion_res["original_question"],
            evidence_items=candidates,
            config=config,
            reranker_fn=reranker_fn,
        )
    except RerankerUnavailableError as e:
        return {
            "status": "reranker_unavailable",
            "mode": mode,
            "original_question": question,
            "warnings": [f"Lỗi Reranker Model: {e}"],
        }
    except Exception as e:
        return {
            "status": "reranker_unavailable",
            "mode": mode,
            "original_question": question,
            "warnings": [f"Lỗi Reranking Stage: {e}"],
        }

    # Top-K after reranking
    final_top_k = config["FINAL_PARENT_TOP_K"] if mode in {"single_parent", "multi_parent"} else config["FINAL_TOP_K"]
    top_candidates = reranked_candidates[:final_top_k]

    # 3. Evidence Gating
    min_score = config["RERANK_MIN_SCORE"]
    accepted_evidence = []

    for item in top_candidates:
        score = item.get("parent_rerank_score") if "parent_rerank_score" in item else item.get("rerank_score", 0.0)
        if score >= min_score:
            accepted_evidence.append(item)

    if not accepted_evidence:
        t_total_ms = (time.perf_counter() - t_start_pipeline) * 1000.0
        return {
            "status": "insufficient_evidence",
            "mode": mode,
            "original_question": question,
            "query_set": expansion_res,
            "candidates": top_candidates,
            "accepted_evidence": [],
            "answer": "Không tìm thấy đủ văn bản chứng cứ pháp lý đạt ngưỡng tin cậy để trả lời câu hỏi.",
            "citations": [],
            "stage_latencies_ms": {
                "reranking": t_rerank_ms,
                "total": round(t_total_ms, 2),
            },
            "api_call_counts": {
                "generation_api_calls": generation_api_call_count,
                "embedding_api_calls": embedding_api_call_count,
            },
            "warnings": warnings,
        }

    # 4. Answer Generation Stage
    try:
        answer_text, citations, t_gen_ms = generate_hierarchical_answer(
            question=expansion_res["original_question"],
            accepted_evidence=accepted_evidence,
            config=config,
            llm_generator_fn=llm_generator_fn,
        )
        generation_api_call_count += 1
    except Exception as e:
        return {
            "status": "query_generation_unavailable",
            "mode": mode,
            "original_question": question,
            "warnings": [f"Lỗi Answer Generation Stage: {e}"],
        }

    t_total_ms = (time.perf_counter() - t_start_pipeline) * 1000.0

    return {
        "status": "answered" if retrieval_status == "ready" else "multi_query_partial",
        "mode": mode,
        "original_question": question,
        "query_set": expansion_res,
        "candidates": top_candidates,
        "accepted_evidence": accepted_evidence,
        "answer": answer_text,
        "citations": citations,
        "stage_latencies_ms": {
            "reranking": t_rerank_ms,
            "generation": t_gen_ms,
            "total": round(t_total_ms, 2),
        },
        "api_call_counts": {
            "generation_api_calls": generation_api_call_count,
            "embedding_api_calls": embedding_api_call_count,
        },
        "identities": {
            "config_model": config["GEMINI_GENERATION_MODEL"],
            "reranker_model": config["RERANKER_MODEL"],
            "strategy": strategy,
        },
        "warnings": warnings,
    }


def compare_retrieval_modes(
    question: str,
    strategy: str = "hierarchical",
    config: dict = None,
    store_dir: str | Path = None,
    input_dir: str | Path = None,
    chroma_path: str | Path = None,
    embed_fn=None,
    query_generator_fn=None,
    hybrid_search_fn=None,
    reranker_fn=None,
    children_store_data: list[dict] = None,
    parents_store_data: list[dict] = None,
) -> dict:
    """
    So sánh 4 modes retrieval/rerank mà KHÔNG gọi Answer Generation LLM.
    """
    if config is None:
        config = load_config_buoi_09()

    modes = ["single_flat", "multi_flat", "single_parent", "multi_parent"]
    compare_results = {}

    for m in modes:
        t0 = time.perf_counter()
        if m in {"single_parent", "multi_parent"}:
            p_res = search_parent_candidates(
                question=question,
                mode=m,
                strategy=strategy,
                config=config,
                store_dir=store_dir,
                input_dir=input_dir,
                chroma_path=chroma_path,
                embed_fn=embed_fn,
                query_generator_fn=query_generator_fn,
                hybrid_search_fn=hybrid_search_fn,
                children_store_data=children_store_data,
                parents_store_data=parents_store_data,
            )
            cands = p_res.get("parent_candidates", [])
            q_res = p_res.get("expansion_result", {})
        else:
            c_res = search_multi_query_child_hits(
                question=question,
                mode=m,
                strategy=strategy,
                config=config,
                input_dir=input_dir,
                chroma_path=chroma_path,
                embed_fn=embed_fn,
                query_generator_fn=query_generator_fn,
                hybrid_search_fn=hybrid_search_fn,
            )
            cands = c_res.get("child_hits", [])
            q_res = c_res.get("expansion_result", {})

        try:
            reranked, t_rr_ms = rerank_evidence_items(
                question=question,
                evidence_items=cands,
                config=config,
                reranker_fn=reranker_fn,
            )
        except Exception:
            reranked = cands
            t_rr_ms = 0.0

        top_k = config["FINAL_PARENT_TOP_K"] if "parent" in m else config["FINAL_TOP_K"]
        final_cands = reranked[:top_k]

        min_score = config["RERANK_MIN_SCORE"]
        accepted_cnt = sum(
            1 for c in final_cands
            if (c.get("parent_rerank_score") if "parent_rerank_score" in c else c.get("rerank_score", 0.0)) >= min_score
        )

        t_ms = (time.perf_counter() - t0) * 1000.0

        top1_score = 0.0
        top1_text = ""
        if final_cands:
            top1 = final_cands[0]
            top1_score = top1.get("parent_rerank_score") if "parent_rerank_score" in top1 else top1.get("rerank_score", 0.0)
            top1_text = top1["text"][:120] + "..."

        compare_results[m] = {
            "mode": m,
            "query_count": len(q_res.get("queries", [1])),
            "candidate_count": len(final_cands),
            "accepted_evidence_count": accepted_cnt,
            "top1_score": top1_score,
            "top1_snippet": top1_text,
            "total_latency_ms": round(t_ms, 2),
        }

    return {
        "original_question": question,
        "comparison": compare_results,
    }


def get_sequence_index(chunk: dict) -> int:
    """
    Trích xuất phần index số ở cuối chunk_id.
    """
    cid = chunk.get("chunk_id", "")
    match = re.search(r":(\d+)$", cid)
    return int(match.group(1)) if match else 0


def build_parent_documents(children: list[dict], parent_max_chars: int) -> list[dict]:
    """
    Gom nhóm child records thành các Parent Documents theo Điều luật (hoặc Fallback)
    và thực hiện window splitting nếu vượt quá PARENT_MAX_CHARS.
    """
    grouped = []
    current_key = None
    current_group = []

    for child in children:
        src = child["source"]
        art = child["structural_path"]["article"]
        group_key = (src, art)

        if current_key is None:
            current_key = group_key
            current_group = [child]
        elif current_key == group_key:
            current_group.append(child)
        else:
            grouped.append((current_key, current_group))
            current_key = group_key
            current_group = [child]

    if current_group:
        grouped.append((current_key, current_group))

    parent_documents = []

    for (src, art_key), group_children in grouped:
        window_index = 1
        window_children = []
        window_char_count = 0

        for child in group_children:
            child_text = child["text"]
            child_len = len(child_text)
            added_len = child_len + (1 if window_children else 0)

            if window_children and (window_char_count + added_len > parent_max_chars):
                parent_doc = create_parent_window(src, art_key, window_index, window_children)
                parent_documents.append(parent_doc)

                window_index += 1
                window_children = []
                window_char_count = 0

            if child_len > parent_max_chars:
                if "oversized_single_child" not in child["warnings"]:
                    child["warnings"].append("oversized_single_child")
                    child["ambiguous"] = True

                oversized_window = [child]
                parent_doc = create_parent_window(src, art_key, window_index, oversized_window)
                parent_doc["warnings"].append("oversized_single_child")
                parent_documents.append(parent_doc)

                window_index += 1
                window_children = []
                window_char_count = 0
            else:
                window_children.append(child)
                window_char_count += added_len

        if window_children:
            parent_doc = create_parent_window(src, art_key, window_index, window_children)
            parent_documents.append(parent_doc)

    return parent_documents


def create_parent_window(source: str, article_key: str, window_index: int, children: list[dict]) -> dict:
    """
    Tạo một đối tượng Parent Document từ danh sách children trong window.
    """
    raw_id_str = f"{source}::{article_key}::w{window_index}"
    parent_id = hashlib.sha256(raw_id_str.encode("utf-8")).hexdigest()[:16]

    child_ids = [c["child_id"] for c in children]
    for c in children:
        c["parent_id"] = parent_id

    page_starts = [c["page_start"] for c in children]
    page_ends = [c["page_end"] for c in children]
    p_start = min(page_starts)
    p_end = max(page_ends)

    texts = [c["text"] for c in children]
    parent_text = "\n".join(texts)

    ambiguous_count = sum(1 for c in children if c.get("ambiguous", False))

    warnings = []
    for c in children:
        for w in c.get("warnings", []):
            if w not in warnings:
                warnings.append(w)

    return {
        "parent_id": parent_id,
        "source": source,
        "page_start": p_start,
        "page_end": p_end,
        "article_key": article_key,
        "window_index": window_index,
        "child_ids": child_ids,
        "text": parent_text,
        "char_count": len(parent_text),
        "ambiguous_child_count": ambiguous_count,
        "warnings": warnings,
    }


def resolve_hierarchy(chunks: list[dict], parent_max_chars: int = 6000) -> tuple[list[dict], list[dict]]:
    """
    Xây dựng Hierarchy Child Records và Parent Documents từ danh sách chunks.
    """
    if not chunks:
        raise ValueError("Danh sách input chunks rỗng.")

    seen_ids = set()
    for c in chunks:
        cid = c["chunk_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate chunk_id '{cid}' phát hiện trong input chunks.")
        seen_ids.add(cid)

    by_source = {}
    for c in chunks:
        src = c["source"]
        if src not in by_source:
            by_source[src] = []
        by_source[src].append(c)

    resolved_children = []

    for src, src_chunks in by_source.items():
        src_chunks.sort(key=get_sequence_index)

        current_chapter = None
        current_article = None

        for c in src_chunks:
            cid = c["chunk_id"]
            text = c.get("text", "")
            struct = c.get("structure", {}) or {}

            meta_chap = struct.get("chapter")
            meta_art = struct.get("article")
            meta_clause = struct.get("clause")
            meta_point = struct.get("point")

            text_lines = text.strip().split("\n")
            first_line = text_lines[0].strip() if text_lines else ""

            text_chap = None
            text_art = None

            chap_match = re.match(r"^(?:Chương|CHƯƠNG)\s+([0-9IVXLCDM]+)", first_line, re.IGNORECASE)
            if chap_match:
                text_chap = f"Chương {chap_match.group(1).upper()}"

            art_match = re.match(r"^(?:Điều|ĐIỀU)\s+(\d+)", first_line, re.IGNORECASE)
            if art_match:
                text_art = f"Điều {art_match.group(1)}"

            res_method = "metadata"
            ambiguous = False
            warnings = []

            resolved_chap = None
            if meta_chap:
                resolved_chap = meta_chap
            elif text_chap:
                resolved_chap = text_chap
                res_method = "heading_inferred"
            elif current_chapter:
                resolved_chap = current_chapter
                res_method = "carried_forward"

            if resolved_chap:
                current_chapter = resolved_chap

            resolved_art = None
            if meta_art:
                resolved_art = meta_art
                if text_art and text_art != meta_art:
                    ambiguous = True
                    warnings.append(f"Xung đột tiêu đề: Metadata ({meta_art}) vs Text Heading ({text_art}).")
            elif text_art:
                resolved_art = text_art
                res_method = "heading_inferred"
            elif current_article:
                resolved_art = current_article
                res_method = "carried_forward"
            else:
                resolved_art = "Document_Fallback"
                res_method = "document_fallback"
                ambiguous = True
                warnings.append("Không thể xác định Điều luật từ metadata hoặc heading, dùng document_fallback.")

            if resolved_art != "Document_Fallback":
                current_article = resolved_art

            child_rec = {
                "child_id": cid,
                "parent_id": None,
                "source": src,
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "text": text,
                "structural_path": {
                    "chapter": resolved_chap,
                    "article": resolved_art,
                    "clause": meta_clause,
                    "point": meta_point,
                },
                "resolution_method": res_method,
                "ambiguous": ambiguous,
                "warnings": warnings,
            }
            resolved_children.append(child_rec)

    parent_documents = build_parent_documents(resolved_children, parent_max_chars)
    return resolved_children, parent_documents


def build_and_save_hierarchy_store(
    input_dir: str | Path = None,
    strategy: str = "hierarchical",
    store_dir: str | Path = None,
    config: dict = None,
) -> dict:
    """
    Xây dựng và ghi atomically Hierarchy Store (children.json, parents.json, manifest.json).
    """
    if config is None:
        config = load_config_buoi_09()

    chunks, load_stats = load_chunks(input_dir=input_dir, strategy=strategy)
    resolved_children, parent_docs = resolve_hierarchy(chunks, parent_max_chars=config["PARENT_MAX_CHARS"])

    target_store_dir = Path(store_dir) if store_dir else HIERARCHY_STORE_DIR
    target_store_dir.mkdir(parents=True, exist_ok=True)

    ambiguous_count = sum(1 for c in resolved_children if c["ambiguous"])
    warning_count = sum(len(c["warnings"]) for c in resolved_children)

    manifest_data = {
        "schema_version": "1.0",
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "files_read": load_stats.get("files_read", 0),
        "total_input_chunks": len(chunks),
        "total_children": len(resolved_children),
        "total_parents": len(parent_docs),
        "ambiguous_children_count": ambiguous_count,
        "warnings_count": warning_count,
        "config_identity": {
            "PARENT_MAX_CHARS": config["PARENT_MAX_CHARS"],
            "PARENT_CANDIDATES": config["PARENT_CANDIDATES"],
        },
    }

    tmp_children = target_store_dir / ".children.json.tmp"
    tmp_parents = target_store_dir / ".parents.json.tmp"
    tmp_manifest = target_store_dir / ".manifest.json.tmp"

    dst_children = target_store_dir / "children.json"
    dst_parents = target_store_dir / "parents.json"
    dst_manifest = target_store_dir / "manifest.json"

    with open(tmp_children, "w", encoding="utf-8") as f:
        json.dump(resolved_children, f, ensure_ascii=False, indent=2)

    with open(tmp_parents, "w", encoding="utf-8") as f:
        json.dump(parent_docs, f, ensure_ascii=False, indent=2)

    with open(tmp_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, ensure_ascii=False, indent=2)

    os.replace(tmp_children, dst_children)
    os.replace(tmp_parents, dst_parents)
    os.replace(tmp_manifest, dst_manifest)

    return {
        "status": "success",
        "store_dir": str(target_store_dir),
        "total_children": len(resolved_children),
        "total_parents": len(parent_docs),
        "ambiguous_children": ambiguous_count,
        "warnings_count": warning_count,
    }


def hierarchy_status(store_dir: str | Path = None) -> dict:
    """
    Kiểm tra trạng thái Hierarchy Store (Read-only).
    """
    target_store_dir = Path(store_dir) if store_dir else HIERARCHY_STORE_DIR
    manifest_path = target_store_dir / "manifest.json"

    if not manifest_path.exists():
        return {
            "store_exists": False,
            "manifest_exists": False,
            "message": f"Hierarchy store chưa tồn tại tại {target_store_dir}.",
        }

    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        return {
            "store_exists": True,
            "manifest_exists": True,
            "schema_version": manifest.get("schema_version"),
            "build_timestamp": manifest.get("build_timestamp"),
            "strategy": manifest.get("strategy"),
            "total_children": manifest.get("total_children"),
            "total_parents": manifest.get("total_parents"),
            "ambiguous_children_count": manifest.get("ambiguous_children_count"),
            "warnings_count": manifest.get("warnings_count"),
        }
    except Exception as e:
        return {
            "store_exists": True,
            "manifest_exists": False,
            "error": f"Lỗi đọc manifest.json: {e}",
        }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config = load_config_buoi_09()

    parser = argparse.ArgumentParser(description="Hierarchical RAG CLI Tool - Buổi 09")
    subparsers = parser.add_subparsers(dest="command", help="Lệnh thực thi")

    # hierarchy-audit
    audit_parser = subparsers.add_parser("hierarchy-audit", help="Audit phân cấp dữ liệu chunks")
    audit_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")
    audit_parser.add_argument("--input-dir", default=None, help="Đường dẫn thư mục chunks JSON")

    # build-hierarchy
    build_parser = subparsers.add_parser("build-hierarchy", help="Xây dựng và lưu trữ Hierarchy Store (children & parents)")
    build_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")
    build_parser.add_argument("--input-dir", default=None, help="Đường dẫn thư mục chunks JSON")

    # hierarchy-status
    status_parser = subparsers.add_parser("hierarchy-status", help="Kiểm tra trạng thái Hierarchy Store (Read-only)")

    # expand-query
    expand_parser = subparsers.add_parser("expand-query", help="Multi-Query Expansion cho câu hỏi gốc")
    expand_parser.add_argument("--question", required=True, help="Câu hỏi cần mở rộng multi-query")

    # multi-child
    multichild_parser = subparsers.add_parser("multi-child", help="Multi-Query Child Search & Cross-Query RRF Fusion")
    multichild_parser.add_argument("--question", required=True, help="Câu hỏi cần tra cứu multi-child")
    multichild_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")

    # parent-retrieve
    parent_parser = subparsers.add_parser("parent-retrieve", help="Child to Parent Expansion & Aggregation")
    parent_parser.add_argument("--question", required=True, help="Câu hỏi cần tra cứu parent context")
    parent_parser.add_argument("--mode", default="multi_parent", choices=["single_parent", "multi_parent"], help="Mode tra cứu (mặc định: multi_parent)")
    parent_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")

    # query
    query_parser = subparsers.add_parser("query", help="Full Multi-Query Parent-Child RAG Pipeline")
    query_parser.add_argument("--question", required=True, help="Câu hỏi cần giải đáp")
    query_parser.add_argument("--mode", default="multi_parent", choices=["single_flat", "multi_flat", "single_parent", "multi_parent"], help="Mode RAG (mặc định: multi_parent)")
    query_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")

    # compare
    compare_parser = subparsers.add_parser("compare", help="So sánh 4 modes retrieval/rerank (không gọi LLM Answer Generation)")
    compare_parser.add_argument("--question", required=True, help="Câu hỏi cần so sánh 4 modes")
    compare_parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")

    args = parser.parse_args()

    if args.command == "hierarchy-audit":
        print(f"=== HIERARCHY DATA AUDIT (Strategy: {args.strategy}) ===")
        try:
            chunks, stats = load_chunks(input_dir=args.input_dir, strategy=args.strategy)
            resolved_children, parent_docs = resolve_hierarchy(chunks, parent_max_chars=config["PARENT_MAX_CHARS"])

            print(f"Loaded {len(chunks)} chunks từ {stats['files_read']} files.")
            print(f"  - Resolved Children Count: {len(resolved_children)}")
            print(f"  - Generated Parent Documents: {len(parent_docs)}")

            methods = {}
            for c in resolved_children:
                m = c["resolution_method"]
                methods[m] = methods.get(m, 0) + 1
            print("\n--- PHÂN BỐ RESOLUTION METHODS ---")
            for m, count in sorted(methods.items(), key=lambda x: -x[1]):
                print(f"  - {m:20s}: {count} children")

            ambiguous_cands = [c for c in resolved_children if c["ambiguous"]]
            print(f"\n--- AMBIGUOUS CHILDREN ({len(ambiguous_cands)}) ---")
            for ac in ambiguous_cands[:5]:
                print(f"  - [Child {ac['child_id']}] Method: {ac['resolution_method']} | Warnings: {ac['warnings']}")

            parent_sizes = [p["char_count"] for p in parent_docs]
            parent_sizes.sort()
            print(f"\n--- KÍCH THƯỚC PARENT DOCUMENTS (Ký tự) ---")
            print(f"  - Min: {parent_sizes[0]}")
            print(f"  - Median: {parent_sizes[len(parent_sizes)//2]}")
            print(f"  - Max: {parent_sizes[-1]}")

        except Exception as e:
            print(f"\n[HIERARCHY AUDIT FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "build-hierarchy":
        print(f"=== BUILD HIERARCHY STORE (Strategy: {args.strategy}) ===")
        try:
            res = build_and_save_hierarchy_store(input_dir=args.input_dir, strategy=args.strategy, config=config)
            print("Xây dựng Hierarchy Store thành công!")
            print(f"  - Thư mục lưu trữ: {res['store_dir']}")
            print(f"  - Children Records: {res['total_children']}")
            print(f"  - Parent Documents: {res['total_parents']}")
            print(f"  - Ambiguous Children: {res['ambiguous_children']}")
        except Exception as e:
            print(f"\n[BUILD HIERARCHY FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "hierarchy-status":
        print("=== HIERARCHY STORE STATUS (Read-only) ===")
        st_res = hierarchy_status()
        print(f"  - Store Exists: {'Có' if st_res['store_exists'] else 'Chưa'}")
        if st_res.get("manifest_exists"):
            print(f"  - Build Timestamp: {st_res['build_timestamp']}")
            print(f"  - Total Children: {st_res['total_children']}")
            print(f"  - Total Parents: {st_res['total_parents']}")
            print(f"  - Ambiguous Count: {st_res['ambiguous_children_count']}")
        else:
            print(f"  - Message: {st_res.get('message') or st_res.get('error')}")

    elif args.command == "expand-query":
        print(f"=== MULTI-QUERY EXPANSION ===")
        print(f"Câu hỏi gốc: '{args.question}'")
        try:
            res = expand_question(args.question, config=config)
            print(f"\nStatus: {res['status']} | Model: {res['model']} | Latency: {res['generation_latency_ms']} ms | Cache Hit: {res['cache_hit']}")
            print(f"Dropped Duplicate Count: {res['dropped_duplicate_count']}")
            print("\n--- DANH SÁCH QUERY EXPANSIONS ---")
            for q in res["queries"]:
                print(f"  [{q['query_id']}] Origin: {q['origin']:9s} | Focus: {q['focus']:18s} | Weight: {q['weight']} | Text: '{q['text']}'")

            if res.get("warnings"):
                print("\n--- CẢNH BÁO ---")
                for w in res["warnings"]:
                    print(f"  - {w}")
        except Exception as e:
            print(f"\n[EXPAND QUERY FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "multi-child":
        print(f"=== MULTI-QUERY CHILD HITS SEARCH & CROSS-QUERY RRF ===")
        print(f"Câu hỏi: '{args.question}'")
        try:
            res = search_multi_query_child_hits(args.question, strategy=args.strategy, config=config)
            tr = res["trace"]
            print(f"\nStatus: {res['status']} | Requested: {tr['query_count_requested']} | Executed: {tr['query_count_executed']} | Failed: {tr['query_count_failed']}")
            print(f"Union Child Hits: {tr['union_child_count']} | Overlap: {tr['overlap_distribution']}")
            print(f"Latency: Total={tr['total_retrieval_latency_ms']} ms | Cross-Query Fusion={tr['cross_query_fusion_latency_ms']} ms")

            print("\n--- KẾT QUẢ MERGED CHILD HITS (TOP 10) ---")
            print(f"{'MQ Rank':7s} | {'MQ-RRF Score':13s} | {'Support':7s} | {'Per-Query Ranks':25s} | {'Child ID'}")
            print("-" * 85)
            for c in res["child_hits"][:10]:
                q_ranks_str = ", ".join([f"{q}:{r}" for q, r in c["per_query_ranks"].items()])
                print(
                    f"[Rank {c['multi_query_rank']:2d}] | {c['multi_query_rrf_score']:13.6f} | {c['support_query_count']:2d} q's   | {q_ranks_str:25s} | {c['child_id']}"
                )

            if tr.get("warnings"):
                print("\n--- CẢNH BÁO ---")
                for w in tr["warnings"]:
                    print(f"  - {w}")

        except Exception as e:
            print(f"\n[MULTI-CHILD SEARCH FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "parent-retrieve":
        print(f"=== CHILD TO PARENT EXPANSION & AGGREGATION (Mode: {args.mode}) ===")
        print(f"Câu hỏi: '{args.question}'")
        try:
            res = search_parent_candidates(args.question, mode=args.mode, strategy=args.strategy, config=config)

            if res["status"] == "hierarchy_not_ready":
                print("\n[LỖI] Hierarchy Store chưa sẵn sàng! Hãy chạy 'build-hierarchy' CLI trước.", file=sys.stderr)
                sys.exit(1)

            tr = res["trace"]
            print(f"\nStatus: {res['status']} | Input Child Hits: {tr['input_child_hit_count']} | Unique Parents: {tr['unique_parent_count']}")
            print(f"Child Chars: {tr['total_child_chars']} -> Expanded Parent Chars: {tr['total_expanded_parent_chars']} (Expansion Factor: {tr['context_expansion_factor']}x)")

            print("\n--- CÂY GIẢI THÍCH HIERARCHICAL MAPPING (TOP PARENT CANDIDATES) ---")
            for p in res["parent_candidates"]:
                art_str = p["structural_path"]["article"] or "N/A"
                print(f"\nParent Document [{p['parent_id']}] (Rank {p['parent_rank']}, Score: {p['parent_rrf_score']:.6f})")
                print(f"  - Nguồn: {p['source']}, tr. {p['page_start']}-{p['page_end']} | Điều/Khoản: {art_str} | Chars: {p['char_count']}")
                print(f"  └── Anchor Child: {p['anchor_child_id']} (Best MQ Rank: {p['best_child_rank']})")
                print(f"      ├── Supporting Child IDs: {p['supporting_child_ids']}")
                print(f"      └── Supporting Query IDs: {p['support_query_ids']}")

            if tr.get("warnings"):
                print("\n--- CẢNH BÁO ---")
                for w in tr["warnings"]:
                    print(f"  - {w}")

        except Exception as e:
            print(f"\n[PARENT RETRIEVE FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "query":
        print(f"=== FULL MULTI-QUERY PARENT-CHILD RAG PIPELINE (Mode: {args.mode}) ===")
        print(f"Câu hỏi: '{args.question}'")
        try:
            res = answer_hierarchical_rag(args.question, mode=args.mode, strategy=args.strategy, config=config)
            print(f"\nStatus: {res['status']} | Mode: {res['mode']}")
            if res.get("stage_latencies_ms"):
                sl = res["stage_latencies_ms"]
                print(f"Stage Latencies (ms): Rerank={sl.get('reranking')} | Gen={sl.get('generation')} | Total={sl.get('total')}")
            if res.get("api_call_counts"):
                ac = res["api_call_counts"]
                print(f"API Calls: Generation Calls={ac['generation_api_calls']} | Embedding Calls={ac['embedding_api_call_count']}")

            print("\n--- CÂU TRẢ LỜI ---")
            print(res.get("answer", "No answer."))

            print("\n--- TRÍCH DẪN (CITATIONS) ---")
            for cit in res.get("citations", []):
                print(f"  [{cit['evidence_id']}] Parent: {cit['parent_id']} | Anchor Child: {cit['anchor_child_id']} | Score: {cit['parent_rerank_score']:.6f}")

            if res.get("warnings"):
                print("\n--- CẢNH BÁO ---")
                for w in res["warnings"]:
                    print(f"  - {w}")

        except Exception as e:
            print(f"\n[RAG QUERY FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "compare":
        print(f"=== SO SÁNH 4 MODES RETRIEVAL/RERANK (Không gọi LLM Answer Generation) ===")
        print(f"Câu hỏi: '{args.question}'")
        try:
            comp_res = compare_retrieval_modes(args.question, strategy=args.strategy, config=config)
            print("\n--- BẢNG SO SÁNH RETRIEVAL MODES ---")
            print(f"{'Mode':15s} | {'Queries':7s} | {'Candidates':10s} | {'Accepted':8s} | {'Top-1 Score':11s} | {'Total Latency'}")
            print("-" * 75)
            for m, data in comp_res["comparison"].items():
                print(f"{data['mode']:15s} | {data['query_count']:7d} | {data['candidate_count']:10d} | {data['accepted_evidence_count']:8d} | {data['top1_score']:11.6f} | {data['total_latency_ms']} ms")

        except Exception as e:
            print(f"\n[COMPARE FAILED] {e}", file=sys.stderr)
            sys.exit(1)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
