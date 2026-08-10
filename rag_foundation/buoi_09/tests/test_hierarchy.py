"""
test_hierarchy.py - Unit tests cho Hierarchy Builder và Parent Store trong Buổi 09.
"""

import json
import tempfile
import unittest
import sys
from pathlib import Path

BUOI_09_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_09_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_09_DIR))

from hierarchical_rag import (
    load_config_buoi_09,
    resolve_hierarchy,
    build_and_save_hierarchy_store,
    hierarchy_status,
)


class TestHierarchyBuilder(unittest.TestCase):

    def setUp(self):
        self.config = load_config_buoi_09()
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.store_dir = Path(self.temp_dir.name) / "hierarchy"

        # Mock sample chunks for testing hierarchy rules
        self.sample_chunks = [
            {
                "chunk_id": "SRC_A.pdf:hierarchical:0001",
                "strategy": "hierarchical",
                "source": "SRC_A.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Chương I\nQUY ĐỊNH CHUNG\nĐiều 1. Phạm vi điều chỉnh\nThông tư này quy định...",
                "structure": {"chapter": "Chương I", "article": "Điều 1"},
            },
            {
                "chunk_id": "SRC_A.pdf:hierarchical:0002",
                "strategy": "hierarchical",
                "source": "SRC_A.pdf",
                "page_start": 1,
                "page_end": 2,
                "text": "1. Khoản 1 quy định chi tiết phạm vi.",
                "structure": {"clause": "Khoản 1"},
            },
            {
                "chunk_id": "SRC_A.pdf:hierarchical:0010",
                "strategy": "hierarchical",
                "source": "SRC_A.pdf",
                "page_start": 2,
                "page_end": 2,
                "text": "Căn cứ quy định tại Điều 5 của Luật Các TCTD, việc thực hiện...",
                "structure": {"clause": "Khoản 2"},
            },
            {
                "chunk_id": "SRC_A.pdf:hierarchical:0003",
                "strategy": "hierarchical",
                "source": "SRC_A.pdf",
                "page_start": 2,
                "page_end": 2,
                "text": "Điều 2. Đối tượng áp dụng\nÁp dụng cho các TCTD...",
                "structure": {},
            },
            {
                "chunk_id": "SRC_B.pdf:hierarchical:0001",
                "strategy": "hierarchical",
                "source": "SRC_B.pdf",
                "page_start": 5,
                "page_end": 5,
                "text": "Nội dung không có tiêu đề ở đầu file...",
                "structure": {},
            },
        ]

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_01_metadata_precedence(self):
        children, parents = resolve_hierarchy([self.sample_chunks[0]], parent_max_chars=6000)
        c0 = children[0]
        self.assertEqual(c0["structural_path"]["article"], "Điều 1")
        self.assertEqual(c0["resolution_method"], "metadata")

    def test_02_heading_inferred_at_chunk_start(self):
        children, parents = resolve_hierarchy([self.sample_chunks[3]], parent_max_chars=6000)
        c3 = children[0]
        self.assertEqual(c3["structural_path"]["article"], "Điều 2")
        self.assertEqual(c3["resolution_method"], "heading_inferred")

    def test_03_carry_forward_within_same_source(self):
        # Chunks 0001 (Điều 1) -> 0002 (no article meta) -> 0002 should carry forward Điều 1
        children, parents = resolve_hierarchy(self.sample_chunks[:2], parent_max_chars=6000)
        c1 = children[1]
        self.assertEqual(c1["structural_path"]["article"], "Điều 1")
        self.assertEqual(c1["resolution_method"], "carried_forward")

    def test_04_no_carry_forward_across_sources(self):
        # SRC_A has Điều 2, then SRC_B starts without heading -> SRC_B should NOT carry forward Điều 2 from SRC_A
        children, parents = resolve_hierarchy(self.sample_chunks, parent_max_chars=6000)
        src_b_child = [c for c in children if c["source"] == "SRC_B.pdf"][0]
        self.assertEqual(src_b_child["structural_path"]["article"], "Document_Fallback")
        self.assertEqual(src_b_child["resolution_method"], "document_fallback")

    def test_05_inline_dieu_mention_not_heading(self):
        # Chunk 0010 contains "Căn cứ quy định tại Điều 5..." -> Should carry forward active article, NOT infer Điều 5
        children, parents = resolve_hierarchy(self.sample_chunks[:3], parent_max_chars=6000)
        c_10 = [c for c in children if c["child_id"] == "SRC_A.pdf:hierarchical:0010"][0]
        self.assertNotEqual(c_10["structural_path"]["article"], "Điều 5")
        self.assertEqual(c_10["structural_path"]["article"], "Điều 1")

    def test_06_conflict_sets_ambiguous_and_warning(self):
        conflicting_chunk = {
            "chunk_id": "SRC_C.pdf:hierarchical:0001",
            "strategy": "hierarchical",
            "source": "SRC_C.pdf",
            "page_start": 1,
            "page_end": 1,
            "text": "Điều 9. Tiêu đề text khác biệt\nNội dung...",
            "structure": {"article": "Điều 10"},
        }
        children, parents = resolve_hierarchy([conflicting_chunk], parent_max_chars=6000)
        c = children[0]
        self.assertTrue(c["ambiguous"])
        self.assertTrue(any("Xung đột" in w for w in c["warnings"]))

    def test_07_numeric_chunk_ordering(self):
        # Pass chunks out of order: 0010 before 0002 -> resolve_hierarchy should sort 0002 before 0010
        out_of_order = [self.sample_chunks[0], self.sample_chunks[2], self.sample_chunks[1]]
        children, parents = resolve_hierarchy(out_of_order, parent_max_chars=6000)
        src_a_cids = [c["child_id"] for c in children if c["source"] == "SRC_A.pdf"]
        self.assertEqual(src_a_cids, ["SRC_A.pdf:hierarchical:0001", "SRC_A.pdf:hierarchical:0002", "SRC_A.pdf:hierarchical:0010"])

    def test_08_stable_parent_id(self):
        children1, parents1 = resolve_hierarchy(self.sample_chunks, parent_max_chars=6000)
        children2, parents2 = resolve_hierarchy(self.sample_chunks, parent_max_chars=6000)
        p1_ids = [p["parent_id"] for p in parents1]
        p2_ids = [p["parent_id"] for p in parents2]
        self.assertEqual(p1_ids, p2_ids)

    def test_09_parent_split_at_child_boundary(self):
        # Two children of 100 chars each, parent_max_chars=150 -> should split into 2 windows
        chunks = [
            {
                "chunk_id": "SRC_D.pdf:hierarchical:0001",
                "strategy": "hierarchical",
                "source": "SRC_D.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Điều 1. " + "A" * 90,
                "structure": {"article": "Điều 1"},
            },
            {
                "chunk_id": "SRC_D.pdf:hierarchical:0002",
                "strategy": "hierarchical",
                "source": "SRC_D.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "B" * 90,
                "structure": {"article": "Điều 1"},
            },
        ]
        children, parents = resolve_hierarchy(chunks, parent_max_chars=120)
        self.assertEqual(len(parents), 2)
        self.assertEqual(parents[0]["window_index"], 1)
        self.assertEqual(parents[1]["window_index"], 2)

    def test_10_oversized_single_child_warning(self):
        oversized_chunk = {
            "chunk_id": "SRC_E.pdf:hierarchical:0001",
            "strategy": "hierarchical",
            "source": "SRC_E.pdf",
            "page_start": 1,
            "page_end": 1,
            "text": "Điều 1. " + "Z" * 1500,
            "structure": {"article": "Điều 1"},
        }
        children, parents = resolve_hierarchy([oversized_chunk], parent_max_chars=1000)
        self.assertEqual(len(parents), 1)
        self.assertTrue("oversized_single_child" in children[0]["warnings"])
        self.assertTrue("oversized_single_child" in parents[0]["warnings"])

    def test_11_every_child_mapped_to_one_parent(self):
        children, parents = resolve_hierarchy(self.sample_chunks, parent_max_chars=6000)
        parent_id_set = {p["parent_id"] for p in parents}
        for c in children:
            self.assertIsNotNone(c["parent_id"])
            self.assertIn(c["parent_id"], parent_id_set)

    def test_12_parent_pages_count_and_text_correctness(self):
        children, parents = resolve_hierarchy(self.sample_chunks[:2], parent_max_chars=6000)
        p = parents[0]
        self.assertEqual(p["page_start"], 1)
        self.assertEqual(p["page_end"], 2)
        self.assertEqual(len(p["child_ids"]), 2)
        self.assertIn(children[0]["text"], p["text"])
        self.assertIn(children[1]["text"], p["text"])

    def test_13_atomic_build_and_manifest_fingerprint(self):
        fixture_dir = Path(__file__).resolve().parent / "fixtures"
        res = build_and_save_hierarchy_store(
            input_dir=fixture_dir,
            strategy="hierarchical",
            store_dir=self.store_dir,
            config=self.config,
        )
        self.assertEqual(res["status"], "success")
        self.assertTrue((self.store_dir / "children.json").exists())
        self.assertTrue((self.store_dir / "parents.json").exists())
        self.assertTrue((self.store_dir / "manifest.json").exists())

    def test_14_status_is_strictly_read_only(self):
        # Call hierarchy_status on missing store -> should return store_exists False without creating dir
        non_existent_dir = Path(self.temp_dir.name) / "non_existent_store"
        st = hierarchy_status(store_dir=non_existent_dir)
        self.assertFalse(st["store_exists"])
        self.assertFalse(non_existent_dir.exists())


if __name__ == "__main__":
    unittest.main()
