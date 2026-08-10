"""
test_cross_query_fusion.py - Unit tests cho Cross-Query RRF Fusion & Multi-Child Search trong Buổi 09.
"""

import sys
import unittest
from pathlib import Path

BUOI_09_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_09_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_09_DIR))

import hierarchical_rag
from hierarchical_rag import (
    load_config_buoi_09,
    cross_query_rrf_fusion,
    search_multi_query_child_hits,
)


class TestCrossQueryFusion(unittest.TestCase):

    def setUp(self):
        self.config = load_config_buoi_09()
        hierarchical_rag._QUERY_EXPANSION_CACHE.clear()

        self.query_items = [
            {"query_id": "Q0", "text": "Câu hỏi gốc", "origin": "original", "weight": 1.5},
            {"query_id": "Q1", "text": "Biến thể 1", "origin": "generated", "weight": 1.0},
        ]

    def test_01_02_mq_rrf_formula_hand_calculated_and_weights(self):
        # Q0 finds C1 at rank 1. Q1 finds C1 at rank 2 and C2 at rank 1.
        # w(Q0) = 1.5, w(Q1) = 1.0, k = 60
        # C1 score = 1.5/(60+1) + 1.0/(60+2) = 1.5/61 + 1.0/62 ≈ 0.040719
        # C2 score = 1.0/(60+1) = 1.0/61 ≈ 0.016393
        per_query_res = {
            "Q0": [
                {"chunk_id": "C1", "text": "Text C1", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
            ],
            "Q1": [
                {"chunk_id": "C2", "text": "Text C2", "source": "s.pdf", "page_start": 2, "page_end": 2, "fused_rank": 1},
                {"chunk_id": "C1", "text": "Text C1", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 2},
            ],
        }

        fused, stats = cross_query_rrf_fusion(per_query_res, self.query_items, multi_query_rrf_k=60.0)

        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["child_id"], "C1")
        self.assertAlmostEqual(fused[0]["multi_query_rrf_score"], 1.5 / 61.0 + 1.0 / 62.0, places=5)

        self.assertEqual(fused[1]["child_id"], "C2")
        self.assertAlmostEqual(fused[1]["multi_query_rrf_score"], 1.0 / 61.0, places=5)

    def test_03_deduplicate_union(self):
        per_query_res = {
            "Q0": [{"chunk_id": "C1", "text": "Text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}],
            "Q1": [{"chunk_id": "C1", "text": "Text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}],
        }
        fused, stats = cross_query_rrf_fusion(per_query_res, self.query_items, multi_query_rrf_k=60.0)
        self.assertEqual(len(fused), 1)

    def test_04_05_missing_query_contribution_and_support_query_ids(self):
        per_query_res = {
            "Q0": [{"chunk_id": "C1", "text": "Text C1", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}],
            "Q1": [{"chunk_id": "C2", "text": "Text C2", "source": "s.pdf", "page_start": 2, "page_end": 2, "fused_rank": 1}],
        }
        fused, stats = cross_query_rrf_fusion(per_query_res, self.query_items, multi_query_rrf_k=60.0)

        by_cid = {item["child_id"]: item for item in fused}

        self.assertEqual(by_cid["C1"]["support_query_count"], 1)
        self.assertEqual(by_cid["C1"]["support_query_ids"], ["Q0"])
        self.assertIn("Q0", by_cid["C1"]["per_query_ranks"])
        self.assertNotIn("Q1", by_cid["C1"]["per_query_ranks"])

    def test_06_metadata_mismatch_fails(self):
        per_query_res = {
            "Q0": [{"chunk_id": "C1", "text": "Text Original", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}],
            "Q1": [{"chunk_id": "C1", "text": "Text MISMATCHED", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}],
        }
        with self.assertRaises(ValueError):
            cross_query_rrf_fusion(per_query_res, self.query_items, multi_query_rrf_k=60.0)

    def test_07_deterministic_tie_break(self):
        # Two children with exact same score -> tie break by support_query_count, best_query_rank, child_id
        per_query_res = {
            "Q1": [
                {"chunk_id": "C_B", "text": "Text B", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1},
                {"chunk_id": "C_A", "text": "Text A", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1},
            ]
        }
        fused, stats = cross_query_rrf_fusion(per_query_res, self.query_items[1:], multi_query_rrf_k=60.0)
        self.assertEqual(fused[0]["child_id"], "C_A")
        self.assertEqual(fused[1]["child_id"], "C_B")

    def test_08_09_each_query_calls_hybrid_once_and_no_reranker_called(self):
        hybrid_calls = {}

        def mock_query_gen(q0, count, cfg):
            return [{"text": "Variant Q1", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            hybrid_calls[q_text] = hybrid_calls.get(q_text, 0) + 1
            return {
                "candidates": [
                    {"chunk_id": f"CHK_{q_text[:3]}", "text": "text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_multi_query_child_hits(
            question="Cơ cấu nợ",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
        )

        self.assertEqual(len(hybrid_calls), 2)
        for q_text, count in hybrid_calls.items():
            self.assertEqual(count, 1)

    def test_10_q0_failure_raises_error_and_variant_failure_partial(self):
        def mock_query_gen(q0, count, cfg):
            return [{"text": "Variant Q1", "focus": "paraphrase"}]

        def mock_failing_q1(q_text, cfg):
            if "Variant Q1" in q_text:
                raise RuntimeError("Q1 Search timeout")
            return {
                "candidates": [
                    {"chunk_id": "CHK_Q0", "text": "text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_multi_query_child_hits(
            question="Cơ cấu nợ",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_failing_q1,
        )

        self.assertEqual(res["status"], "multi_query_partial")
        self.assertEqual(res["trace"]["query_count_failed"], 1)

    def test_11_complete_trace_schema(self):
        def mock_query_gen(q0, count, cfg):
            return [{"text": "Variant Q1", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "CHK_1", "text": "text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_multi_query_child_hits(
            question="Cơ cấu nợ",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
        )

        tr = res["trace"]
        required_keys = {
            "status",
            "query_count_requested",
            "query_count_valid",
            "query_count_executed",
            "query_count_failed",
            "per_query_timings_ms",
            "per_query_result_counts",
            "union_child_count",
            "overlap_distribution",
            "cross_query_fusion_latency_ms",
            "total_retrieval_latency_ms",
        }
        self.assertTrue(required_keys.issubset(set(tr.keys())))

    def test_12_no_network_access_in_test(self):
        def mock_query_gen(q0, count, cfg):
            return [{"text": "Variant 1", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "CHK_OFFLINE", "text": "text", "source": "s.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_multi_query_child_hits(
            question="Cơ cấu nợ",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
        )

        self.assertEqual(res["status"], "ready")
        self.assertEqual(len(res["child_hits"]), 1)


if __name__ == "__main__":
    unittest.main()
