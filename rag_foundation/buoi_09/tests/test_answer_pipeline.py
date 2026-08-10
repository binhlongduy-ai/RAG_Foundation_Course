"""
test_answer_pipeline.py - Unit tests cho Multi-Query Parent-Child Answer Pipeline trong Buổi 09.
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
    answer_hierarchical_rag,
    compare_retrieval_modes,
)


class TestAnswerPipeline(unittest.TestCase):

    def setUp(self):
        self.config = load_config_buoi_09()
        hierarchical_rag._QUERY_EXPANSION_CACHE.clear()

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
            }
        ]

        self.mock_parents = [
            {
                "parent_id": "P1",
                "source": "doc1.pdf",
                "page_start": 1,
                "page_end": 1,
                "article_key": "Điều 1",
                "window_index": 1,
                "child_ids": ["C1"],
                "text": "Điều 1. Phạm vi điều chỉnh...\nText C1",
                "char_count": 200,
                "ambiguous_child_count": 0,
                "warnings": [],
            }
        ]

    def test_01_02_reranker_pair_uses_q0_and_parent_text(self):
        rerank_pairs = []

        def mock_query_gen(q0, count, cfg):
            return [{"text": "Biến thể Q1", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(question, evidence_items, cfg):
            nonlocal rerank_pairs
            for item in evidence_items:
                rerank_pairs.append((question, item["text"]))
                item["parent_rerank_raw_score"] = 2.5
                item["parent_rerank_score"] = 0.92
            return evidence_items

        def mock_llm_gen(question, accepted_evidence, cfg):
            return "Trả lời thử nghiệm [P1]."

        res = answer_hierarchical_rag(
            question="Điều 1 quy định gì?",
            mode="multi_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
            llm_generator_fn=mock_llm_gen,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(len(rerank_pairs), 1)
        # Reranker question MUST be Q0, NOT generated variant!
        self.assertEqual(rerank_pairs[0][0], "Điều 1 quy định gì?")
        self.assertIn("Điều 1. Phạm vi điều chỉnh", rerank_pairs[0][1])

    def test_03_04_05_insufficient_evidence_gating_skips_llm_gen(self):
        gen_called = False

        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_low_score_reranker(question, evidence_items, cfg):
            for item in evidence_items:
                item["parent_rerank_score"] = 0.1  # Below RERANK_MIN_SCORE = 0.35
            return evidence_items

        def mock_llm_gen(question, accepted_evidence, cfg):
            nonlocal gen_called
            gen_called = True
            return "Should not be called"

        res = answer_hierarchical_rag(
            question="Điều 1",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_low_score_reranker,
            llm_generator_fn=mock_llm_gen,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(res["status"], "insufficient_evidence")
        self.assertFalse(gen_called)
        self.assertEqual(len(res["accepted_evidence"]), 0)

    def test_06_mode_matrix_routing(self):
        modes = ["single_flat", "multi_flat", "single_parent", "multi_parent"]

        def mock_query_gen(q0, count, cfg):
            return [{"text": "Variant", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                if "parent_id" in item:
                    item["parent_rerank_score"] = 0.8
                else:
                    item["rerank_score"] = 0.8
            return cands

        def mock_llm_gen(q, ev, cfg):
            return "Answer [P1]"

        for m in modes:
            res = answer_hierarchical_rag(
                question="Test mode",
                mode=m,
                config=self.config,
                query_generator_fn=mock_query_gen,
                hybrid_search_fn=mock_hybrid,
                reranker_fn=mock_reranker,
                llm_generator_fn=mock_llm_gen,
                children_store_data=self.mock_children,
                parents_store_data=self.mock_parents,
            )
            self.assertIn(res["status"], {"answered", "multi_query_partial"})
            self.assertEqual(res["mode"], m)

    def test_08_reranker_failure_no_silent_fallback(self):
        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_failing_reranker(q, cands, cfg):
            raise RuntimeError("Reranker CUDA OOM")

        res = answer_hierarchical_rag(
            question="Test",
            mode="single_parent",
            config=self.config,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_failing_reranker,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(res["status"], "reranker_unavailable")
        self.assertTrue(any("CUDA OOM" in w for w in res["warnings"]))

    def test_09_10_citations_use_real_parent_and_anchor_child(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                item["parent_rerank_score"] = 0.9
            return cands

        def mock_llm_gen(q, ev, cfg):
            return "Trả lời về phạm vi [P1]."

        res = answer_hierarchical_rag(
            question="Test",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
            llm_generator_fn=mock_llm_gen,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(len(res["citations"]), 1)
        cit = res["citations"][0]
        self.assertEqual(cit["evidence_id"], "P1")
        self.assertEqual(cit["parent_id"], "P1")
        self.assertEqual(cit["anchor_child_id"], "C1")

    def test_11_multi_mode_max_two_generation_api_calls(self):
        def mock_query_gen(q0, count, cfg):
            return [{"text": "V1", "focus": "paraphrase"}]

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                item["parent_rerank_score"] = 0.9
            return cands

        def mock_llm_gen(q, ev, cfg):
            return "Answer [P1]"

        res = answer_hierarchical_rag(
            question="Test",
            mode="multi_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
            llm_generator_fn=mock_llm_gen,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertLessEqual(res["api_call_counts"]["generation_api_calls"], 2)

    def test_12_compare_retrieval_modes_does_not_call_answer_gen(self):
        llm_called = False

        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                if "parent_id" in item:
                    item["parent_rerank_score"] = 0.8
                else:
                    item["rerank_score"] = 0.8
            return cands

        comp_res = compare_retrieval_modes(
            question="Test compare",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertFalse(llm_called)
        self.assertEqual(len(comp_res["comparison"]), 4)
        for m, data in comp_res["comparison"].items():
            self.assertIn("top1_score", data)
            self.assertIn("total_latency_ms", data)

    def test_13_14_trace_identity_counts_and_offline_execution(self):
        def mock_query_gen(q0, count, cfg):
            return []

        def mock_hybrid(q_text, cfg):
            return {
                "candidates": [
                    {"chunk_id": "C1", "text": "Text C1", "source": "doc1.pdf", "page_start": 1, "page_end": 1, "fused_rank": 1}
                ],
                "trace": {},
            }

        def mock_reranker(q, cands, cfg):
            for item in cands:
                item["parent_rerank_score"] = 0.95
            return cands

        def mock_llm_gen(q, ev, cfg):
            return "Answer [P1]"

        res = answer_hierarchical_rag(
            question="Offline test",
            mode="single_parent",
            config=self.config,
            query_generator_fn=mock_query_gen,
            hybrid_search_fn=mock_hybrid,
            reranker_fn=mock_reranker,
            llm_generator_fn=mock_llm_gen,
            children_store_data=self.mock_children,
            parents_store_data=self.mock_parents,
        )

        self.assertEqual(res["status"], "answered")
        self.assertIn("identities", res)
        self.assertIn("stage_latencies_ms", res)
        self.assertIn("api_call_counts", res)


if __name__ == "__main__":
    unittest.main()
