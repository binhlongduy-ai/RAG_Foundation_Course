"""
test_ui_helpers.py - Unit tests cho UI Helper functions trong Buổi 09 app.py.
"""

import sys
import unittest
from pathlib import Path

BUOI_09_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_09_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_09_DIR))

from app import (
    build_query_child_matrix,
    format_parent_tree_node,
    format_citation_badge,
    build_mode_comparison_row,
    map_status_to_user_guidance,
)


class TestUIHelpers(unittest.TestCase):

    def test_01_build_query_child_matrix(self):
        query_items = [
            {"query_id": "Q0", "text": "Q0 text"},
            {"query_id": "Q1", "text": "Q1 text"},
        ]

        child_hits = [
            {
                "child_id": "C1",
                "per_query_ranks": {"Q0": 1, "Q1": 2},
                "support_query_count": 2,
                "multi_query_rrf_score": 0.040719,
            },
            {
                "child_id": "C2",
                "per_query_ranks": {"Q1": 1},
                "support_query_count": 1,
                "multi_query_rrf_score": 0.016393,
            },
        ]

        df = build_query_child_matrix(child_hits, query_items)

        self.assertEqual(len(df), 2)
        self.assertIn("Child ID", df.columns)
        self.assertIn("Q0", df.columns)
        self.assertIn("Q1", df.columns)
        self.assertEqual(df.iloc[0]["Q0"], "1")
        self.assertEqual(df.iloc[1]["Q0"], "—")

    def test_02_format_parent_tree_node(self):
        parent_item = {
            "parent_id": "P1",
            "source": "TT_02_2023.pdf",
            "page_start": 1,
            "page_end": 5,
            "structural_path": {"chapter": "Chương I", "article": "Điều 7"},
            "parent_rank": 1,
            "parent_rerank_rank": 1,
            "parent_rank_change": 0,
            "parent_rrf_score": 0.0325,
            "parent_rerank_score": 0.8523,
            "anchor_child_id": "C1",
            "supporting_child_ids": ["C1", "C2"],
            "support_query_ids": ["Q0", "Q1"],
            "ambiguous": False,
            "warnings": [],
            "text": "Parent text...",
        }

        node = format_parent_tree_node(parent_item)

        self.assertEqual(node["parent_id"], "P1")
        self.assertIn("Điều 7", node["title"])
        self.assertIn("Rank: 1 → 1 (=)", node["rank_display"])
        self.assertIn("0.852300", node["scores_display"])
        self.assertEqual(node["anchor_child"], "C1")

    def test_03_format_citation_badge(self):
        cit = {
            "evidence_id": "P1",
            "source": "TT_02.pdf",
            "page_start": 1,
            "page_end": 2,
            "parent_rerank_score": 0.9123,
        }

        badge = format_citation_badge(cit)
        self.assertIn("[P1]", badge)
        self.assertIn("TT_02.pdf", badge)
        self.assertIn("0.9123", badge)

    def test_04_build_mode_comparison_row(self):
        comp_data = {
            "query_count": 4,
            "candidate_count": 3,
            "accepted_evidence_count": 2,
            "top1_score": 0.8845,
            "total_latency_ms": 120.5,
            "top1_snippet": "Trích đoạn...",
        }

        row = build_mode_comparison_row("multi_parent", comp_data)

        self.assertEqual(row["Mode"], "multi_parent")
        self.assertEqual(row["Unit Type"], "Parent Document")
        self.assertEqual(row["Queries"], 4)
        self.assertEqual(row["Accepted Evidence"], 2)

    def test_05_map_status_to_user_guidance(self):
        g_ready = map_status_to_user_guidance("hierarchy_not_ready")
        self.assertEqual(g_ready["type"], "error")
        self.assertIn("Build Hierarchy Store", g_ready["message"])

        g_ans = map_status_to_user_guidance("answered")
        self.assertEqual(g_ans["type"], "success")

    def test_06_no_network_or_browser_dependency(self):
        # Verify functions work without active streamlit runtime or network connection
        df = build_query_child_matrix([], [])
        self.assertTrue(df.empty)


if __name__ == "__main__":
    unittest.main()
