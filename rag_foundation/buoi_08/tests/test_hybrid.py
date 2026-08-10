"""
test_hybrid.py - Unit tests cho Reciprocal Rank Fusion (RRF) và Hybrid Retrieval trong Buổi 08.
"""

import json
import tempfile
import unittest
import sys
from pathlib import Path

BUOI_08_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_08_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_08_DIR))

from advanced_rag import (
    compute_rrf_fusion,
    search_hybrid_retrieval,
    prepare_semantic_command,
    load_config,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def mock_embed_fn(chunks, config):
    dim = config["GEMINI_EMBEDDING_DIM"]
    vectors = []
    for idx, c in enumerate(chunks):
        vec = [0.0] * dim
        vec[0] = float(idx + 1) / 10.0
        vec[1] = 1.0
        vectors.append(vec)
    return vectors


class TestHybridRRF(unittest.TestCase):

    def setUp(self):
        sample_path = FIXTURES_DIR / "chunks_advanced_sample.json"
        with open(sample_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chroma_path = Path(self.temp_dir.name) / "chroma"
        self.config = load_config()

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_01_rrf_formula_arithmetic(self):
        bm25_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0}
        ]
        semantic_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "semantic_rank": 2, "semantic_distance": 0.1}
        ]

        fused, stats = compute_rrf_fusion(bm25_cands, semantic_cands, rrf_k=60.0, rrf_bm25_weight=1.0, rrf_semantic_weight=1.0)

        self.assertEqual(len(fused), 1)
        expected_score = round(1.0 / 61.0 + 1.0 / 62.0, 6)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected_score, places=5)

    def test_02_candidate_overlap_no_duplicate(self):
        bm25_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0}
        ]
        semantic_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "semantic_rank": 1, "semantic_distance": 0.1}
        ]

        fused, stats = compute_rrf_fusion(bm25_cands, semantic_cands)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["matched_by"], ["bm25", "semantic"])
        self.assertEqual(stats["overlap_count"], 1)

    def test_03_bm25_only_candidate_retained(self):
        bm25_cands = [
            {"chunk_id": "CHK_BM25_ONLY", "text": "text bm25", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 4.0}
        ]
        semantic_cands = []

        fused, stats = compute_rrf_fusion(bm25_cands, semantic_cands)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["chunk_id"], "CHK_BM25_ONLY")
        self.assertIsNone(fused[0]["semantic_rank"])
        self.assertEqual(fused[0]["matched_by"], ["bm25"])

    def test_04_semantic_only_candidate_retained(self):
        bm25_cands = []
        semantic_cands = [
            {"chunk_id": "CHK_SEM_ONLY", "text": "text sem", "source": "s.pdf", "page_start": 1, "page_end": 1, "semantic_rank": 1, "semantic_distance": 0.2}
        ]

        fused, stats = compute_rrf_fusion(bm25_cands, semantic_cands)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["chunk_id"], "CHK_SEM_ONLY")
        self.assertIsNone(fused[0]["bm25_rank"])
        self.assertEqual(fused[0]["matched_by"], ["semantic"])

    def test_05_weight_zero_eliminates_branch_contribution(self):
        bm25_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0}
        ]
        semantic_cands = [
            {"chunk_id": "CHK_1", "text": "text1", "source": "s.pdf", "page_start": 1, "page_end": 1, "semantic_rank": 1, "semantic_distance": 0.1}
        ]

        fused_no_bm25, _ = compute_rrf_fusion(bm25_cands, semantic_cands, rrf_k=60.0, rrf_bm25_weight=0.0, rrf_semantic_weight=1.0)
        expected_score_sem_only = round(1.0 / (60.0 + 1.0), 6)
        self.assertEqual(fused_no_bm25[0]["rrf_score"], expected_score_sem_only)

    def test_06_tie_break_deterministic(self):
        bm25_cands = [
            {"chunk_id": "CHK_Z", "text": "text Z", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0},
            {"chunk_id": "CHK_A", "text": "text A", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0},
        ]
        semantic_cands = []

        fused, _ = compute_rrf_fusion(bm25_cands, semantic_cands)
        ids = [f["chunk_id"] for f in fused]
        self.assertEqual(ids, ["CHK_A", "CHK_Z"])

    def test_07_metadata_mismatch_fails(self):
        bm25_cands = [
            {"chunk_id": "CHK_1", "text": "text BM25", "source": "s.pdf", "page_start": 1, "page_end": 1, "bm25_rank": 1, "bm25_score": 5.0}
        ]
        semantic_cands = [
            {"chunk_id": "CHK_1", "text": "text DIFFERENT", "source": "s.pdf", "page_start": 1, "page_end": 1, "semantic_rank": 1, "semantic_distance": 0.1}
        ]

        with self.assertRaises(ValueError):
            compute_rrf_fusion(bm25_cands, semantic_cands)

    def test_08_trace_counts_correct(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        res = search_hybrid_retrieval(
            question="Điều 7 cơ cấu lại thời hạn trả nợ",
            strategy="hierarchical",
            bm25_candidates_k=5,
            semantic_candidates_k=5,
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        cands = res["candidates"]
        trace = res["trace"]

        self.assertEqual(trace["bm25_candidate_count"], 5)
        self.assertEqual(trace["semantic_candidate_count"], 5)
        self.assertEqual(trace["union_count"], len(cands))
        self.assertIn("latency_ms", trace)
        self.assertIn("bm25", trace["latency_ms"])
        self.assertIn("semantic", trace["latency_ms"])
        self.assertIn("fusion", trace["latency_ms"])
        self.assertIn("total", trace["latency_ms"])

    def test_09_10_no_reranker_or_generation(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        res = search_hybrid_retrieval(
            question="Cơ cấu nợ",
            strategy="hierarchical",
            bm25_candidates_k=3,
            semantic_candidates_k=3,
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        for cand in res["candidates"]:
            self.assertNotIn("rerank_score", cand)
            self.assertNotIn("rerank_rank", cand)
            self.assertNotIn("answer", cand)


if __name__ == "__main__":
    unittest.main()
