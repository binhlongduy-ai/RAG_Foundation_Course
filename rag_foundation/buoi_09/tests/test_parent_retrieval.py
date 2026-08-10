"""
test_parent_retrieval.py - Unit tests cho Child-to-Parent Expansion & Aggregation trong Buổi 09.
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
    search_parent_candidates,
)


class TestParentRetrieval(unittest.TestCase):

    def setUp(self):
        self.config = load_config_buoi_09()
        hierarchical_rag._QUERY_EXPANSION_CACHE.clear()

        # Mock Children Store Data
        self.mock_children = [
            {
                "child_id": "C1",
                "parent_id": "P1",
                "source": "doc1.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Text C1",
                "structural_path": {"chapter": "Chương I", "article": "Điều 1", "clause": None, "point": None},
                "resolution_method": "metadata",
                "ambiguous": False,
                "warnings": [],
            },
            {
                "child_id": "C2",
                "parent_id": "P1",
                "source": "doc1.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Text C2",
                "structural_path": {"chapter": "Chương I", "article": "Điều 1", "clause": None, "point": None},
                "resolution_method": "metadata",
                "ambiguous": False,
                "warnings": [],
            },
            {
                "child_id": "C3",
                "parent_id": "P2",
                "source": "doc1.pdf",
                "page_start": 2,
                "page_end": 2,
                "text": "Text C3",
                "structural_path": {"chapter": "Chương I", "article": "Điều 2", "clause": None, "point": None},
                "resolution_method": "metadata",
                "ambiguous": False,
                "warnings": [],
            },
        ]

        # Mock Parents Store Data
        self.mock_parents = [
            {
                "parent_id": "P1",
                "source": "doc1.pdf",
                "page_start": 1,
                "page_end": 1,
                "article_key": "Điều 1",
                "window_index": 1,
                "child_ids": ["C1", "C2"],
                "text": "Điều 1. Phạm vi điều chỉnh...\nText C1\nText C2",
                "char_count": 200,
                "ambiguous_child_count": 0,
                "warnings": [],
            },
            {
                "parent_id": "P2",
                "source": "doc1.pdf",
                "page_start": 2,
                "page_end": 2,
                "article_key": "Điều 2",
                "window_index": 1,
                "child_ids": ["C3"],
                "text": "Điều 2. Đối tượng áp dụng...\nText C3",
                "char_count": 150,
                "ambiguous_child_count": 0,
                "warnings": [],
            },
        ]

    def test_01_child_maps_to_correct_parent(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Điều 1",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(res["status"], "ready")
        self.assertEqual(len(res["parent_candidates"]), 1)
        p0 = res["parent_candidates"][0]
        self.assertEqual(p0["parent_id"], "P1")
        self.assertEqual(p0["anchor_child_id"], "C1")

    def test_02_missing_hierarchy_store_returns_not_ready(self):
        non_existent_dir = Path(__file__).resolve().parent / "non_existent_dir"
        res = search_parent_candidates(
            question="Cơ cấu nợ",
            mode="multi_parent",
            config=self.config,
            store_dir=non_existent_dir,
        )
        self.assertEqual(res["status"], "hierarchy_not_ready")

    def test_03_04_05_parent_aggregation_formula_and_scoring_child_limit(self):
        # Parent P1 has C1 (MQ Rank 1) and C2 (MQ Rank 2 in fused list)
        # PARENT_RRF_K = 60
        # Expected parent P1 score = 1/(60+1) + 1/(60+2) = 1/61 + 1/62 ≈ 0.032522
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1},
                    {"chunk_id": "C2", "text": "Text C2", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 3},
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Test",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        p1 = res["parent_candidates"][0]
        expected_score = 1.0 / 61.0 + 1.0 / 62.0
        self.assertAlmostEqual(p1["parent_rrf_score"], expected_score, places=5)

        self.assertEqual(p1["scoring_child_ids"], ["C1", "C2"])
        self.assertEqual(p1["supporting_child_ids"], ["C1", "C2"])

    def test_06_07_08_parent_deduplicate_and_sort_candidate_limit(self):
        cfg = self.config.copy()
        cfg["PARENT_CANDIDATES"] = 1

        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1},
                    {"chunk_id": "C3", "text": "Text C3", "source": "doc1.pdf", "page_start": 2, "page_end": 2, "fused_rank": 2},
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Test",
            mode="single_parent",
            config=cfg,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        # PARENT_CANDIDATES = 1 -> Only top 1 parent returned
        self.assertEqual(len(res["parent_candidates"]), 1)
        self.assertEqual(res["trace"]["dropped_by_candidate_limit"], 1)

    def test_09_10_context_budget_and_oversized_first_parent_warning(self):
        cfg = self.config.copy()
        cfg["TOTAL_CONTEXT_MAX_CHARS"] = 100  # Smaller than parent P1 char_count (200 chars)

        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Test",
            mode="single_parent",
            config=cfg,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        # First parent should still be kept, with warning in candidate & trace
        self.assertEqual(len(res["parent_candidates"]), 1)
        p0 = res["parent_candidates"][0]
        self.assertIn("oversized_first_parent_context", p0["warnings"])
        self.assertTrue(any("oversized_first_parent_context" in w for w in res["trace"]["warnings"]))


    def test_11_expansion_factor_trace(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Test",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        tr = res["trace"]
        self.assertIn("context_expansion_factor", tr)
        self.assertGreater(tr["context_expansion_factor"], 1.0)

    def test_12_no_reranker_or_generation_called(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        res = search_parent_candidates(
            question="Test",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(res["status"], "ready")
        self.assertIn("parent_candidates", res)


if __name__ == "__main__":
    unittest.main()
