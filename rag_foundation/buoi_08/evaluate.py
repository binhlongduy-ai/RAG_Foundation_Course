"""
evaluate.py - Evaluator script đánh giá offline cho Advanced RAG Buổi 08.

Đánh giá 4 retrieval modes (bm25, semantic, hybrid, hybrid_rerank) dựa trên các chỉ số:
- Recall@K
- MRR@K
- nDCG@K (Binary relevance)
- Mean & P50 Latency (ms)
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from rag import load_chunks
from advanced_rag import (
    load_config,
    search_bm25,
    search_semantic_candidates,
    search_hybrid_retrieval,
    search_rerank_candidates,
    RerankerUnavailableError,
)


def compute_recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """
    Recall@K = |retrieved_K ∩ gold| / |gold|
    """
    if not gold_ids:
        return 0.0
    top_k_retrieved = set(retrieved_ids[:k])
    gold_set = set(gold_ids)
    intersection = top_k_retrieved.intersection(gold_set)
    return len(intersection) / len(gold_set)


def compute_mrr_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """
    MRR@K = 1 / rank của gold item đầu tiên trong top K. Nếu không có gold item nào -> 0.0
    """
    if not gold_ids:
        return 0.0
    gold_set = set(gold_ids)
    top_k = retrieved_ids[:k]
    for rank_idx, item_id in enumerate(top_k, start=1):
        if item_id in gold_set:
            return 1.0 / rank_idx
    return 0.0


def compute_ndcg_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    """
    nDCG@K với binary relevance.
    DCG@K = sum_{i=1}^K (rel_i / log2(i + 1))
    IDCG@K = sum_{i=1}^{min(|gold|, K)} (1 / log2(i + 1))
    """
    if not gold_ids:
        return 0.0

    gold_set = set(gold_ids)
    top_k = retrieved_ids[:k]

    dcg = 0.0
    for i, item_id in enumerate(top_k, start=1):
        rel = 1.0 if item_id in gold_set else 0.0
        dcg += rel / math.log2(i + 1)

    ideal_count = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_count + 1))

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def compute_p50_latency(latencies: list[float]) -> float:
    """
    Tính trung vị P50 latency.
    """
    if not latencies:
        return 0.0
    sorted_lat = sorted(latencies)
    n = len(sorted_lat)
    if n % 2 == 1:
        return sorted_lat[n // 2]
    else:
        return (sorted_lat[n // 2 - 1] + sorted_lat[n // 2]) / 2.0


def evaluate_dataset(
    eval_file: str | Path = None,
    strategy: str = "hierarchical",
    k: int = 5,
    config: dict = None,
    input_dir: str | Path = None,
    chroma_path: str | Path = None,
    embed_fn=None,
    reranker_fn=None,
) -> dict:
    """
    Chạy đánh giá toàn bộ dataset câu hỏi benchmark qua 4 modes retrieval.
    """
    if config is None:
        config = load_config()

    eval_path = Path(eval_file) if eval_file else BASE_DIR / "eval" / "questions.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"File benchmark '{eval_path}' không tồn tại.")

    with open(eval_path, "r", encoding="utf-8") as f:
        questions_data = json.load(f)

    if not isinstance(questions_data, list) or not questions_data:
        raise ValueError("File questions.json không hợp lệ hoặc rỗng.")

    has_unreviewed_gold = False
    for q_item in questions_data:
        if q_item.get("needs_human_review", False):
            has_unreviewed_gold = True
            break

    chunks, _ = load_chunks(input_dir=input_dir, strategy=strategy)

    modes = ["bm25", "semantic", "hybrid", "hybrid_rerank"]
    mode_results = {m: {"recalls": [], "mrrs": [], "ndcgs": [], "latencies": [], "failures": 0} for m in modes}

    per_question_details = []

    for q_entry in questions_data:
        q_id = q_entry.get("id", "N/A")
        q_text = q_entry.get("question", "")
        gold_chunk_ids = q_entry.get("gold_chunk_ids", [])

        q_detail = {
            "id": q_id,
            "question": q_text,
            "gold_chunk_ids": gold_chunk_ids,
            "modes": {},
        }

        # 1. BM25
        t0 = time.perf_counter()
        try:
            bm25_cands = search_bm25(q_text, chunks, candidate_k=k)
            t_bm25 = (time.perf_counter() - t0) * 1000.0
            b_ids = [c["chunk_id"] for c in bm25_cands]
            rec_b = compute_recall_at_k(b_ids, gold_chunk_ids, k)
            mrr_b = compute_mrr_at_k(b_ids, gold_chunk_ids, k)
            ndcg_b = compute_ndcg_at_k(b_ids, gold_chunk_ids, k)

            mode_results["bm25"]["recalls"].append(rec_b)
            mode_results["bm25"]["mrrs"].append(mrr_b)
            mode_results["bm25"]["ndcgs"].append(ndcg_b)
            mode_results["bm25"]["latencies"].append(t_bm25)
            q_detail["modes"]["bm25"] = {"retrieved_ids": b_ids[:k], "recall": rec_b, "mrr": mrr_b, "ndcg": ndcg_b, "latency_ms": round(t_bm25, 2)}
        except Exception as e:
            mode_results["bm25"]["failures"] += 1
            q_detail["modes"]["bm25"] = {"error": str(e)}

        # 2. Semantic
        t0 = time.perf_counter()
        try:
            sem_cands = search_semantic_candidates(
                q_text, strategy=strategy, candidate_k=k, config=config, chroma_path=chroma_path, embed_fn=embed_fn
            )
            t_sem = (time.perf_counter() - t0) * 1000.0
            s_ids = [c["chunk_id"] for c in sem_cands]
            rec_s = compute_recall_at_k(s_ids, gold_chunk_ids, k)
            mrr_s = compute_mrr_at_k(s_ids, gold_chunk_ids, k)
            ndcg_s = compute_ndcg_at_k(s_ids, gold_chunk_ids, k)

            mode_results["semantic"]["recalls"].append(rec_s)
            mode_results["semantic"]["mrrs"].append(mrr_s)
            mode_results["semantic"]["ndcgs"].append(ndcg_s)
            mode_results["semantic"]["latencies"].append(t_sem)
            q_detail["modes"]["semantic"] = {"retrieved_ids": s_ids[:k], "recall": rec_s, "mrr": mrr_s, "ndcg": ndcg_s, "latency_ms": round(t_sem, 2)}
        except Exception as e:
            mode_results["semantic"]["failures"] += 1
            q_detail["modes"]["semantic"] = {"error": str(e)}

        # 3. Hybrid RRF
        t0 = time.perf_counter()
        try:
            hybrid_full = search_hybrid_retrieval(
                q_text,
                strategy=strategy,
                bm25_candidates_k=config["BM25_CANDIDATES"],
                semantic_candidates_k=config["SEMANTIC_CANDIDATES"],
                config=config,
                input_dir=input_dir,
                chroma_path=chroma_path,
                embed_fn=embed_fn,
            )
            t_hybrid = (time.perf_counter() - t0) * 1000.0
            h_cands = hybrid_full["candidates"][:k]
            h_ids = [c["chunk_id"] for c in h_cands]
            rec_h = compute_recall_at_k(h_ids, gold_chunk_ids, k)
            mrr_h = compute_mrr_at_k(h_ids, gold_chunk_ids, k)
            ndcg_h = compute_ndcg_at_k(h_ids, gold_chunk_ids, k)

            mode_results["hybrid"]["recalls"].append(rec_h)
            mode_results["hybrid"]["mrrs"].append(mrr_h)
            mode_results["hybrid"]["ndcgs"].append(ndcg_h)
            mode_results["hybrid"]["latencies"].append(t_hybrid)
            q_detail["modes"]["hybrid"] = {"retrieved_ids": h_ids[:k], "recall": rec_h, "mrr": mrr_h, "ndcg": ndcg_h, "latency_ms": round(t_hybrid, 2)}
        except Exception as e:
            mode_results["hybrid"]["failures"] += 1
            q_detail["modes"]["hybrid"] = {"error": str(e)}

        # 4. Hybrid + Rerank
        t0 = time.perf_counter()
        try:
            hybrid_for_rerank = search_hybrid_retrieval(
                q_text,
                strategy=strategy,
                bm25_candidates_k=config["BM25_CANDIDATES"],
                semantic_candidates_k=config["SEMANTIC_CANDIDATES"],
                config=config,
                input_dir=input_dir,
                chroma_path=chroma_path,
                embed_fn=embed_fn,
            )
            rerank_cands, _ = search_rerank_candidates(
                q_text,
                hybrid_for_rerank["candidates"],
                final_top_k=k,
                rerank_candidates_limit=config["RERANK_CANDIDATES"],
                config=config,
                reranker_fn=reranker_fn,
            )
            t_rerank = (time.perf_counter() - t0) * 1000.0
            r_ids = [c["chunk_id"] for c in rerank_cands]
            rec_r = compute_recall_at_k(r_ids, gold_chunk_ids, k)
            mrr_r = compute_mrr_at_k(r_ids, gold_chunk_ids, k)
            ndcg_r = compute_ndcg_at_k(r_ids, gold_chunk_ids, k)

            mode_results["hybrid_rerank"]["recalls"].append(rec_r)
            mode_results["hybrid_rerank"]["mrrs"].append(mrr_r)
            mode_results["hybrid_rerank"]["ndcgs"].append(ndcg_r)
            mode_results["hybrid_rerank"]["latencies"].append(t_rerank)
            q_detail["modes"]["hybrid_rerank"] = {"retrieved_ids": r_ids[:k], "recall": rec_r, "mrr": mrr_r, "ndcg": ndcg_r, "latency_ms": round(t_rerank, 2)}
        except Exception as e:
            mode_results["hybrid_rerank"]["failures"] += 1
            q_detail["modes"]["hybrid_rerank"] = {"error": str(e)}

        per_question_details.append(q_detail)

    # Compute Summary Metrics per Mode
    metrics_summary = {}
    for m in modes:
        res_m = mode_results[m]
        count = len(res_m["recalls"])
        if count > 0:
            mean_rec = sum(res_m["recalls"]) / count
            mean_mrr = sum(res_m["mrrs"]) / count
            mean_ndcg = sum(res_m["ndcgs"]) / count
            mean_lat = sum(res_m["latencies"]) / count
            p50_lat = compute_p50_latency(res_m["latencies"])
        else:
            mean_rec, mean_mrr, mean_ndcg, mean_lat, p50_lat = 0.0, 0.0, 0.0, 0.0, 0.0

        metrics_summary[m] = {
            "eval_count": count,
            "fail_count": res_m["failures"],
            "recall": round(mean_rec, 4),
            "mrr": round(mean_mrr, 4),
            "ndcg": round(mean_ndcg, 4),
            "mean_latency_ms": round(mean_lat, 2),
            "p50_latency_ms": round(p50_lat, 2),
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    report_dict = {
        "timestamp": now_iso,
        "eval_file": str(eval_path.name),
        "total_questions": len(questions_data),
        "strategy": strategy,
        "k": k,
        "has_unreviewed_gold": has_unreviewed_gold,
        "warning": (
            "Tập câu hỏi benchmark chứa gold labels chưa qua thẩm định thủ công (needs_human_review=true). "
            "Kết quả chỉ mang tính chất tham khảo, không tuyên bố chiến thắng chính thức cho bất kỳ mode nào."
            if has_unreviewed_gold
            else None
        ),
        "config": {
            "embedding_model": config["GEMINI_EMBEDDING_MODEL"],
            "embedding_dim": config["GEMINI_EMBEDDING_DIM"],
            "reranker_model": config["RERANKER_MODEL"],
            "rrf_k": config["RRF_K"],
            "rrf_bm25_weight": config["RRF_BM25_WEIGHT"],
            "rrf_semantic_weight": config["RRF_SEMANTIC_WEIGHT"],
        },
        "metrics_summary": metrics_summary,
        "per_question_details": per_question_details,
    }

    # Save JSON Report
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts_file = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_file = reports_dir / f"eval_report_{strategy}_k{k}_{ts_file}.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    report_dict["saved_report_path"] = str(out_file)
    return report_dict


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Advanced RAG Evaluator CLI - Buổi 08")
    parser.add_argument(
        "--eval-file",
        default=None,
        help="Đường dẫn file câu hỏi benchmark (mặc định: eval/questions.json)",
    )
    parser.add_argument(
        "--strategy",
        default="hierarchical",
        choices=["hierarchical", "semantic", "fixed-size"],
        help="Strategy chunking cần đánh giá (mặc định: hierarchical)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Giá trị K cho Recall@K, MRR@K, nDCG@K (mặc định: 5)",
    )

    args = parser.parse_args()
    config = load_config()

    print(f"=== ADVANCED RAG EVALUATOR (Strategy: {args.strategy}, K: {args.k}) ===")
    try:
        report = evaluate_dataset(
            eval_file=args.eval_file,
            strategy=args.strategy,
            k=args.k,
            config=config,
        )

        print(f"\n✅ Đã lưu báo cáo đánh giá vào: {report['saved_report_path']}")
        if report.get("warning"):
            print(f"\n⚠️ CẢNH BÁO: {report['warning']}")

        print("\n--- BẢNG TỔNG HỢP CHỈ SỐ ĐÁNH GIÁ RETRIEVAL ---")
        print(f"{'Mode':15s} | {'Recall@K':9s} | {'MRR@K':9s} | {'nDCG@K':9s} | {'Mean (ms)':9s} | {'P50 (ms)':9s} | {'Failures'}")
        print("-" * 78)
        for mode_name, m in report["metrics_summary"].items():
            print(
                f"{mode_name.upper():15s} | {m['recall']:9.4f} | {m['mrr']:9.4f} | {m['ndcg']:9.4f} | {m['mean_latency_ms']:9.2f} | {m['p50_latency_ms']:9.2f} | {m['fail_count']}"
            )

    except Exception as e:
        print(f"\n[EVALUATION FAILED] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
