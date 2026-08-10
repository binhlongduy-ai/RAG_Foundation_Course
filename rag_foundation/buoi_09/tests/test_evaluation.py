"""
test_evaluation.py - Unit tests cho Evaluator Metrics & Reports trong Buổi 09.
"""

import json
import math
import tempfile
import unittest
import sys
from pathlib import Path

BUOI_09_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_09_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_09_DIR))

import evaluate
from evaluate import (
    compute_mrr,
    compute_ndcg_binary,
    evaluate_mode_on_questions,
    run_benchmark_evaluation,
)


class TestEvaluation(unittest.TestCase):

    def setUp(self):
        self.config = evaluate.load_config_buoi_09()
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.reports_dir = Path(self.temp_dir.name) / "reports"

        self.mock_questions = [
            {
                "question_id": "Q01",
                "question": "Điều kiện vay vốn?",
                "question_type": "exact",
                "relevant_child_ids": ["C1"],
                "relevant_parent_ids": ["P1"],
                "needs_human_review": True,
            }
        ]

        self.mock_children = [
            {
                "child_id": "C1",
                "parent_id": "P1",
                "source": "s.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Text C1",
                "structural_path": {"chapter": "Chương I", "article": "Điều 1"},
                "resolution_method": "metadata",
                "ambiguous": False,
                "warnings": [],
            }
        ]

        self.mock_parents = [
            {
                "parent_id": "P1",
                "source": "s.pdf",
                "page_start": 1,
                "page_end": 1,
                "article_key": "Điều 1",
                "window_index": 1,
                "child_ids": ["C1"],
                "text": "Điều 1. Text C1",
                "char_count": 200,
                "ambiguous_child_count": 0,
                "warnings": [],
            }
        ]

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_01_compute_mrr_arithmetic(self):
        # Retrieved C2 (rank 1), C1 (rank 2). Relevant is {C1} -> MRR = 1/2 = 0.5
        retrieved = ["C2", "C1", "C3"]
        relevant = {"C1"}
        mrr = compute_mrr(retrieved, relevant)
        self.assertEqual(mrr, 0.5)

    def test_02_compute_ndcg_binary(self):
        # Retrieved C2 (rank 1, rel=0), C1 (rank 2, rel=1). Relevant is {C1} -> DCG = 1/log2(3) ≈ 0.6309. Ideal DCG = 1/log2(2) = 1.0. nDCG = 0.6309
        retrieved = ["C2", "C1"]
        relevant = {"C1"}
        ndcg = compute_ndcg_binary(retrieved, relevant, k=5)
        expected_ndcg = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        self.assertAlmostEqual(ndcg, expected_ndcg, places=4)

    def test_03_evaluate_mode_offline_mock(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                item["parent_rerank_score"] = 0.9
            return cands

        eval_res = evaluate_mode_on_questions(
            questions=self.mock_questions,
            mode="multi_parent",
            config=self.config,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(eval_res["question_count"], 1)
        self.assertEqual(eval_res["mean_child_recall_k"], 1.0)
        self.assertEqual(eval_res["mean_parent_recall_k"], 1.0)
        self.assertEqual(eval_res["mean_mrr_k"], 1.0)

    def test_04_run_benchmark_evaluation_atomic_report(self):
        q_file = Path(self.temp_dir.name) / "questions.json"
        with open(q_file, "w", encoding="utf-8") as f:
            json.dump(self.mock_questions, f)

        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                item["parent_rerank_score"] = 0.9
            return cands

        report = run_benchmark_evaluation(
            questions_file=q_file,
            config=self.config,
            reports_dir=self.reports_dir,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
        )

        self.assertTrue(report["needs_human_review"])
        self.assertTrue((self.reports_dir / "latest_evaluation.json").exists())


if __name__ == "__main__":
    import math
    unittest.main()
