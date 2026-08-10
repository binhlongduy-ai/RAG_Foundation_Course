"""
evaluate.py - Evaluator Benchmark 4 Modes cho Buổi 09.

So sánh 4 modes (single_flat, multi_flat, single_parent, multi_parent)
trên bộ câu hỏi benchmark eval/questions.json:
- Child Recall@K / Parent Recall@K
- MRR@K / nDCG@K (Binary Relevance)
- Mean / P50 Latency (ms)
- Context Chars & Context Expansion Factor
- Separate API Call Counts (Embedding vs Generation)
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from hierarchical_rag import (
    load_config_buoi_09,
    hierarchy_status,
    search_multi_query_child_hits,
    search_parent_candidates,
    rerank_evidence_items,
    HIERARCHY_STORE_DIR,
)

EVAL_DIR = BASE_DIR / "eval"
REPORTS_DIR = BASE_DIR / "reports"


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """
    Tính MRR (Mean Reciprocal Rank).
    """
    if not relevant_ids:
        return 0.0
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def compute_ndcg_binary(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """
    Tính nDCG@K với binary relevance (0 hoặc 1).
    """
    if not relevant_ids:
        return 0.0

    retrieved_k = retrieved_ids[:k]
    dcg = 0.0
    for idx, rid in enumerate(retrieved_k, start=1):
        rel = 1.0 if rid in relevant_ids else 0.0
        dcg += rel / math.log2(idx + 1)

    # Ideal DCG: perfect ordering of min(len(relevant_ids), k) 1s
    idcg = 0.0
    ideal_count = min(len(relevant_ids), k)
    for idx in range(1, ideal_count + 1):
        idcg += 1.0 / math.log2(idx + 1)

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_mode_on_questions(
    questions: list[dict],
    mode: str,
    strategy: str = "hierarchical",
    config: dict = None,
    store_dir: str | Path = None,
    children_store_data: list[dict] = None,
    parents_store_data: list[dict] = None,
    query_generator_fn=None,
    hybrid_search_fn=None,
    reranker_fn=None,
) -> dict:
    """
    Đánh giá một mode cụ thể trên danh sách câu hỏi benchmark.
    """
    if config is None:
        config = load_config_buoi_09()

    per_question_eval = []

    child_recalls = []
    parent_recalls = []
    mrrs = []
    ndcgs = []
    latencies = []
    context_chars_list = []
    expansion_factors = []
    gen_call_counts = []
    emb_call_counts = []

    top_k = config["FINAL_PARENT_TOP_K"] if "parent" in mode else config["FINAL_TOP_K"]

    for item in questions:
        q_id = item["question_id"]
        q_text = item["question"]
        rel_child_ids = set(item.get("relevant_child_ids", []))
        rel_parent_ids = set(item.get("relevant_parent_ids", []))

        t0 = time.perf_counter()

        if "parent" in mode:
            p_res = search_parent_candidates(
                question=q_text,
                mode=mode,
                strategy=strategy,
                config=config,
                store_dir=store_dir,
                query_generator_fn=query_generator_fn,
                hybrid_search_fn=hybrid_search_fn,
                children_store_data=children_store_data,
                parents_store_data=parents_store_data,
            )
            cands = p_res.get("parent_candidates", [])
            q_res = p_res.get("expansion_result", {})
            child_count = p_res.get("trace", {}).get("input_child_hit_count", 0)
            expanded_parent_chars = p_res.get("trace", {}).get("total_expanded_parent_chars", 0)
            exp_factor = p_res.get("trace", {}).get("context_expansion_factor", 1.0)
        else:
            c_res = search_multi_query_child_hits(
                question=q_text,
                mode=mode,
                strategy=strategy,
                config=config,
                query_generator_fn=query_generator_fn,
                hybrid_search_fn=hybrid_search_fn,
            )
            cands = c_res.get("child_hits", [])
            q_res = c_res.get("expansion_result", {})
            child_count = len(cands)
            expanded_parent_chars = sum(len(c["text"]) for c in cands)
            exp_factor = 1.0

        try:
            reranked, _ = rerank_evidence_items(
                question=q_text,
                evidence_items=cands,
                config=config,
                reranker_fn=reranker_fn,
            )
        except Exception:
            reranked = cands

        final_cands = reranked[:top_k]
        t_ms = (time.perf_counter() - t0) * 1000.0

        # Extract IDs for evaluation
        if "parent" in mode:
            ret_parent_ids = [p["parent_id"] for p in final_cands]
            ret_child_ids = []
            for p in final_cands:
                ret_child_ids.extend(p.get("supporting_child_ids", []))
        else:
            ret_child_ids = [c["child_id"] for c in final_cands]
            ret_parent_ids = []

        # Calculate metrics
        c_recall = len(set(ret_child_ids) & rel_child_ids) / len(rel_child_ids) if rel_child_ids else (1.0 if not ret_child_ids else 0.0)
        p_recall = len(set(ret_parent_ids) & rel_parent_ids) / len(rel_parent_ids) if rel_parent_ids else (1.0 if not ret_parent_ids else 0.0)

        target_rel_ids = rel_parent_ids if "parent" in mode else rel_child_ids
        target_ret_ids = ret_parent_ids if "parent" in mode else ret_child_ids

        mrr_val = compute_mrr(target_ret_ids, target_rel_ids)
        ndcg_val = compute_ndcg_binary(target_ret_ids, target_rel_ids, k=top_k)

        # API calls calculation
        queries_generated = len(q_res.get("queries", [1]))
        gen_calls = 1 if mode in {"multi_flat", "multi_parent"} and q_res.get("model") != "none" else 0
        emb_calls = queries_generated

        child_recalls.append(c_recall)
        parent_recalls.append(p_recall)
        mrrs.append(mrr_val)
        ndcgs.append(ndcg_val)
        latencies.append(t_ms)
        context_chars_list.append(expanded_parent_chars)
        expansion_factors.append(exp_factor)
        gen_call_counts.append(gen_calls)
        emb_call_counts.append(emb_calls)

        per_question_eval.append({
            "question_id": q_id,
            "question": q_text,
            "question_type": item.get("question_type"),
            "child_recall_k": round(c_recall, 4),
            "parent_recall_k": round(p_recall, 4),
            "mrr_k": round(mrr_val, 4),
            "ndcg_k": round(ndcg_val, 4),
            "latency_ms": round(t_ms, 2),
            "context_chars": expanded_parent_chars,
        })

    latencies.sort()
    n = len(latencies)
    p50_lat = latencies[n // 2] if n > 0 else 0.0

    return {
        "mode": mode,
        "question_count": len(questions),
        "mean_child_recall_k": round(sum(child_recalls) / n, 4) if n > 0 else 0.0,
        "mean_parent_recall_k": round(sum(parent_recalls) / n, 4) if n > 0 else 0.0,
        "mean_mrr_k": round(sum(mrrs) / n, 4) if n > 0 else 0.0,
        "mean_ndcg_k": round(sum(ndcgs) / n, 4) if n > 0 else 0.0,
        "mean_latency_ms": round(sum(latencies) / n, 2) if n > 0 else 0.0,
        "p50_latency_ms": round(p50_lat, 2),
        "mean_context_chars": round(sum(context_chars_list) / n, 1) if n > 0 else 0.0,
        "mean_expansion_factor": round(sum(expansion_factors) / n, 2) if n > 0 else 1.0,
        "mean_generation_api_calls": round(sum(gen_call_counts) / n, 2) if n > 0 else 0.0,
        "mean_embedding_api_calls": round(sum(emb_call_counts) / n, 2) if n > 0 else 0.0,
        "per_question_results": per_question_eval,
    }


def run_benchmark_evaluation(
    questions_file: str | Path = None,
    strategy: str = "hierarchical",
    config: dict = None,
    store_dir: str | Path = None,
    reports_dir: str | Path = None,
    query_generator_fn=None,
    hybrid_search_fn=None,
    reranker_fn=None,
    children_store_data: list[dict] = None,
    parents_store_data: list[dict] = None,
) -> dict:
    """
    Chạy Benchmark Evaluation đầy đủ trên cả 4 modes và xuất report JSON.
    """
    if config is None:
        config = load_config_buoi_09()

    q_path = Path(questions_file) if questions_file else EVAL_DIR / "questions.json"
    if not q_path.exists():
        raise FileNotFoundError(f"File benchmark questions không tồn tại tại {q_path}")

    with open(q_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    modes = ["single_flat", "multi_flat", "single_parent", "multi_parent"]
    mode_evaluations = {}
    needs_review = any(item.get("needs_human_review", False) for item in questions)

    for m in modes:
        mode_evaluations[m] = evaluate_mode_on_questions(
            questions=questions,
            mode=m,
            strategy=strategy,
            config=config,
            store_dir=store_dir,
            children_store_data=children_store_data,
            parents_store_data=parents_store_data,
            query_generator_fn=query_generator_fn,
            hybrid_search_fn=hybrid_search_fn,
            reranker_fn=reranker_fn,
        )

    ts_iso = datetime.now(timezone.utc).isoformat()
    ts_file = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Aggregates summary for quick reading
    multi_p = mode_evaluations["multi_parent"]

    report = {
        "schema_version": "1.0",
        "timestamp": ts_iso,
        "strategy": strategy,
        "question_count": len(questions),
        "needs_human_review": needs_review,
        "child_recall_k": multi_p["mean_child_recall_k"],
        "parent_recall_k": multi_p["mean_parent_recall_k"],
        "mrr_k": multi_p["mean_mrr_k"],
        "ndcg_k": multi_p["mean_ndcg_k"],
        "config_identity": {
            "GEMINI_GENERATION_MODEL": config["GEMINI_GENERATION_MODEL"],
            "RERANKER_MODEL": config["RERANKER_MODEL"],
            "MULTI_QUERY_COUNT": config["MULTI_QUERY_COUNT"],
            "PARENT_MAX_CHARS": config["PARENT_MAX_CHARS"],
        },
        "mode_comparison": mode_evaluations,
    }

    target_reports_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    target_reports_dir.mkdir(parents=True, exist_ok=True)

    timestamp_file = target_reports_dir / f"evaluation_{ts_file}.json"
    latest_file = target_reports_dir / "latest_evaluation.json"

    tmp_file = target_reports_dir / ".report.json.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    os.replace(tmp_file, latest_file)
    with open(timestamp_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    config = load_config_buoi_09()

    parser = argparse.ArgumentParser(description="Evaluation Benchmark Tool - Buổi 09")
    parser.add_argument("--strategy", default="hierarchical", choices=["hierarchical"], help="Strategy (mặc định: hierarchical)")
    parser.add_argument("--questions", default=None, help="Đường dẫn file benchmark questions.json")
    parser.add_argument("--k", type=int, default=None, help="Overriding top-k evaluation limit")

    args = parser.parse_args()

    if args.k is not None:
        config["FINAL_PARENT_TOP_K"] = args.k
        config["FINAL_TOP_K"] = args.k

    print("=== STARTING BENCHMARK EVALUATION (4 MODES) ===")
    try:
        report = run_benchmark_evaluation(questions_file=args.questions, strategy=args.strategy, config=config)

        print("\n=== KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP (SUMMARY) ===")
        print(f"Timestamp: {report['timestamp']}")
        print(f"Human Review Flag: {'Có' if report['needs_human_review'] else 'Không'}")
        print(f"Multi-Parent Child Recall@K: {report['child_recall_k']:.4f}")
        print(f"Multi-Parent Parent Recall@K: {report['parent_recall_k']:.4f}")
        print(f"Multi-Parent MRR@K: {report['mrr_k']:.4f}")
        print(f"Multi-Parent nDCG@K: {report['ndcg_k']:.4f}")

        print("\n--- BẢNG SO SÁNH 4 MODES EVALUATION ---")
        print(f"{'Mode':15s} | {'ChildRec':8s} | {'ParentRec':9s} | {'MRR@K':6s} | {'nDCG@K':6s} | {'Mean Latency':12s} | {'Expansion'}")
        print("-" * 75)
        for m, data in report["mode_comparison"].items():
            print(
                f"{m:15s} | {data['mean_child_recall_k']:8.4f} | {data['mean_parent_recall_k']:9.4f} | {data['mean_mrr_k']:6.4f} | {data['mean_ndcg_k']:6.4f} | {data['mean_latency_ms']:10.2f} ms | {data['mean_expansion_factor']}x"
            )

        print(f"\nReport đã được ghi atomically vào 'reports/latest_evaluation.json'.")

    except Exception as e:
        print(f"\n[EVALUATION FAILED] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
