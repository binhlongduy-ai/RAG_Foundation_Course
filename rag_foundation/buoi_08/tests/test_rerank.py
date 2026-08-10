"""
test_rerank.py - Unit tests cho Multilingual Cross-Encoder Reranker trong Buổi 08.
"""

import math
import sys
import unittest
from pathlib import Path

BUOI_08_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_08_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_08_DIR))

import advanced_rag
from advanced_rag import (
    load_config,
    search_rerank_candidates,
    RerankerUnavailableError,
    get_reranker_model,
)


class TestReranker(unittest.TestCase):

    def setUp(self):
        self.config = load_config()
        self.dummy_fused = [
            {
                "chunk_id": f"CHK_{i:02d}",
                "text": f"text {i}",
                "source": "s.pdf",
                "page_start": 1,
                "page_end": 1,
                "fused_rank": i,
                "rrf_score": 1.0 / (60 + i),
            }
            for i in range(1, 26)
        ]

    def test_01_lazy_loading(self):
        self.assertIsNone(advanced_rag._RERANKER_MODEL)
        self.assertIsNone(advanced_rag._RERANKER_TOKENIZER)

    def test_02_03_pair_construction_and_batch_integrity(self):
        recorded_pairs = []

        def mock_reranker(pairs, cfg):
            nonlocal recorded_pairs
            recorded_pairs = pairs
            return [float(10 - idx) for idx in range(len(pairs))]

        res, trace = search_rerank_candidates(
            question="Điều 7",
            fused_candidates=self.dummy_fused,
            final_top_k=5,
            rerank_candidates_limit=10,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(len(recorded_pairs), 10)
        for pair in recorded_pairs:
            self.assertEqual(pair[0], "Điều 7")

        self.assertEqual(len(res), 5)

    def test_04_sigmoid_score_mathematics(self):
        raw_logits = [0.0, 2.0, -2.0]

        def mock_reranker(pairs, cfg):
            return raw_logits

        candidates = self.dummy_fused[:3]
        res, trace = search_rerank_candidates(
            question="q",
            fused_candidates=candidates,
            final_top_k=3,
            rerank_candidates_limit=3,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        by_raw = {r["rerank_raw_score"]: r["rerank_score"] for r in res}

        self.assertAlmostEqual(by_raw[0.0], 0.5, places=4)
        self.assertAlmostEqual(by_raw[2.0], 1.0 / (1.0 + math.exp(-2.0)), places=4)
        self.assertAlmostEqual(by_raw[-2.0], 1.0 / (1.0 + math.exp(2.0)), places=4)

    def test_05_06_sort_tie_break_and_rank_change(self):
        def mock_reranker(pairs, cfg):
            return [1.0, 0.0, 5.0]

        candidates = self.dummy_fused[:3]
        res, trace = search_rerank_candidates(
            question="q",
            fused_candidates=candidates,
            final_top_k=3,
            rerank_candidates_limit=3,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(res[0]["chunk_id"], "CHK_03")
        self.assertEqual(res[0]["rerank_rank"], 1)
        self.assertEqual(res[0]["fused_rank"], 3)
        self.assertEqual(res[0]["rank_change"], 2)

        self.assertEqual(res[1]["chunk_id"], "CHK_01")
        self.assertEqual(res[1]["rerank_rank"], 2)
        self.assertEqual(res[1]["fused_rank"], 1)
        self.assertEqual(res[1]["rank_change"], -1)

    def test_07_rerank_candidates_limit(self):
        called_count = 0

        def mock_reranker(pairs, cfg):
            nonlocal called_count
            called_count = len(pairs)
            return [1.0] * len(pairs)

        res, trace = search_rerank_candidates(
            question="q",
            fused_candidates=self.dummy_fused,
            final_top_k=5,
            rerank_candidates_limit=12,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(called_count, 12)
        self.assertEqual(trace["reranked_candidate_count"], 12)

    def test_08_final_top_k_bounds(self):
        def mock_reranker(pairs, cfg):
            return [1.0] * len(pairs)

        res, trace = search_rerank_candidates(
            question="q",
            fused_candidates=self.dummy_fused,
            final_top_k=4,
            rerank_candidates_limit=10,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(len(res), 4)

    def test_09_model_load_failure_raises_explicit_exception(self):
        bad_config = self.config.copy()
        bad_config["RERANK_DEVICE"] = "cuda"

        import torch
        if not torch.cuda.is_available():
            with self.assertRaises(RerankerUnavailableError):
                get_reranker_model(bad_config)

    def test_10_no_network_or_download_in_mock_test(self):
        def mock_reranker(pairs, cfg):
            return [1.0] * len(pairs)

        res, trace = search_rerank_candidates(
            question="q",
            fused_candidates=self.dummy_fused[:3],
            final_top_k=2,
            rerank_candidates_limit=3,
            config=self.config,
            reranker_fn=mock_reranker,
        )

        self.assertEqual(len(res), 2)
        self.assertIn("rerank_score", res[0])
        self.assertIn("rank_change", res[0])


if __name__ == "__main__":
    unittest.main()
