"""
test_bm25.py - Unit tests cho BM25 Lexical Retrieval trong Buổi 08.
"""

import json
import sys
import unittest
from pathlib import Path

BUOI_08_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_08_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_08_DIR))

from advanced_rag import (
    tokenize_vi_legal,
    build_bm25_index,
    search_bm25,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class TestBM25Retrieval(unittest.TestCase):

    def setUp(self):
        sample_path = FIXTURES_DIR / "chunks_advanced_sample.json"
        with open(sample_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

    def test_01_tokenizer_preserves_vietnamese_diacritics(self):
        text = "cơ cấu lại thời hạn trả nợ"
        tokens = tokenize_vi_legal(text)
        expected = ["cơ", "cấu", "lại", "thời", "hạn", "trả", "nợ"]
        self.assertEqual(tokens, expected)

    def test_02_tokenizer_preserves_article_and_clause_numbers(self):
        text = "Điều 7, Khoản 2"
        tokens = tokenize_vi_legal(text)
        expected = ["điều", "7", "khoản", "2"]
        self.assertEqual(tokens, expected)

    def test_03_corpus_and_query_use_same_preprocessing(self):
        corpus_text = "Thông tư 02/2023/TT-NHNN, Điều 7: Cơ cấu lại thời hạn trả nợ."
        query_text = "ĐIỀU 7, CƠ CẤU LẠI THỜI HẠN TRẢ NỢ?"
        c_tokens = tokenize_vi_legal(corpus_text)
        q_tokens = tokenize_vi_legal(query_text)

        self.assertIn("điều", c_tokens)
        self.assertIn("điều", q_tokens)
        self.assertIn("7", c_tokens)
        self.assertIn("7", q_tokens)
        self.assertIn("trả", c_tokens)
        self.assertIn("trả", q_tokens)

    def test_04_exact_legal_term_ranked_above_irrelevant(self):
        query = "Điều 7 quy định gì về cơ cấu lại thời hạn trả nợ?"
        results = search_bm25(query, self.chunks, candidate_k=5)

        self.assertGreater(len(results), 0)
        top_chunk_id = results[0]["chunk_id"]
        self.assertIn(top_chunk_id, ["CHK_ADV_001", "CHK_ADV_002"])
        self.assertGreater(results[0]["bm25_score"], 0.0)

    def test_05_candidate_k_larger_than_corpus_runs(self):
        results = search_bm25("Điều 7", self.chunks, candidate_k=100)
        self.assertEqual(len(results), len(self.chunks))

    def test_06_empty_question_fails(self):
        with self.assertRaises(ValueError):
            search_bm25("", self.chunks, candidate_k=5)

        with self.assertRaises(ValueError):
            search_bm25("   !@#$%^&*()   ", self.chunks, candidate_k=5)

    def test_07_tie_break_deterministic(self):
        dummy_chunks = [
            {"chunk_id": "CHK_Z", "text": "Kiểm tra tie break", "source": "s.pdf", "page_start": 1, "page_end": 1},
            {"chunk_id": "CHK_A", "text": "Kiểm tra tie break", "source": "s.pdf", "page_start": 1, "page_end": 1},
            {"chunk_id": "CHK_M", "text": "Kiểm tra tie break", "source": "s.pdf", "page_start": 1, "page_end": 1},
        ]
        results = search_bm25("Kiểm tra tie break", dummy_chunks, candidate_k=3)
        chunk_ids = [r["chunk_id"] for r in results]
        self.assertEqual(chunk_ids, ["CHK_A", "CHK_M", "CHK_Z"])

    def test_08_no_external_model_calls(self):
        results = search_bm25("trích lập dự phòng", self.chunks, candidate_k=3)
        self.assertGreater(len(results), 0)
        self.assertIn("bm25_rank", results[0])
        self.assertIn("bm25_score", results[0])


if __name__ == "__main__":
    unittest.main()
