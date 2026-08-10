"""
test_multi_query.py - Unit tests cho Multi-Query Expansion Generator trong Buổi 09.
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
    expand_question,
)


class TestMultiQueryGenerator(unittest.TestCase):

    def setUp(self):
        self.config = load_config_buoi_09()
        # Reset in-process cache before each test
        hierarchical_rag._QUERY_EXPANSION_CACHE.clear()

    def test_01_q0_always_first_and_preserves_text(self):
        def mock_gen(q0, count, cfg):
            return [{"text": "Biến thể 1 về điều kiện vay", "focus": "paraphrase"}]

        res = expand_question(
            question="Điều 7 quy định như thế nào về cơ cấu nợ?",
            config=self.config,
            query_generator_fn=mock_gen,
        )

        self.assertEqual(res["queries"][0]["query_id"], "Q0")
        self.assertEqual(res["queries"][0]["origin"], "original")
        self.assertEqual(res["queries"][0]["text"], "Điều 7 quy định như thế nào về cơ cấu nợ?")

    def test_02_strict_schema_validation(self):
        def mock_gen(q0, count, cfg):
            return [{"text": "Biến thể 1", "focus": "exact_legal_terms"}]

        res = expand_question(
            question="Cơ cấu nợ là gì?",
            config=self.config,
            query_generator_fn=mock_gen,
        )

        required_keys = {"status", "original_question", "queries", "model", "generation_latency_ms", "dropped_duplicate_count", "cache_hit"}
        self.assertTrue(required_keys.issubset(set(res.keys())))

        for q in res["queries"]:
            self.assertIn("query_id", q)
            self.assertIn("text", q)
            self.assertIn("origin", q)
            self.assertIn("focus", q)
            self.assertIn("weight", q)

    def test_03_nfc_trim_max_length(self):
        long_q = "A" * 350
        with self.assertRaises(ValueError):
            expand_question(long_q, config=self.config)

    def test_04_duplicate_removal_and_dropped_count(self):
        def mock_gen(q0, count, cfg):
            # Returns duplicate of Q0 and duplicate variants
            return [
                {"text": "Cơ cấu nợ là gì?", "focus": "paraphrase"},  # Duplicate of Q0
                {"text": "Biến thể A", "focus": "exact_legal_terms"},
                {"text": "Biến thể A", "focus": "exact_legal_terms"},  # Duplicate variant
            ]

        res = expand_question(
            question="Cơ cấu nợ là gì?",
            config=self.config,
            query_generator_fn=mock_gen,
        )

        self.assertEqual(len(res["queries"]), 2)  # Q0 + 1 unique variant
        self.assertEqual(res["dropped_duplicate_count"], 2)

    def test_05_06_legal_reference_preservation_and_no_invented_article(self):
        def mock_gen(q0, count, cfg):
            return [
                {"text": "Quy định tại Điều 7 về cơ cấu lại nợ", "focus": "exact_legal_terms"},
                {"text": "Quy định tại Điều 99 về cơ cấu nợ", "focus": "exact_legal_terms"},  # Invented Điều 99 -> should be dropped!
            ]

        res = expand_question(
            question="Điều 7 quy định gì về cơ cấu nợ?",
            config=self.config,
            query_generator_fn=mock_gen,
        )

        query_texts = [q["text"] for q in res["queries"]]
        self.assertIn("Quy định tại Điều 7 về cơ cấu lại nợ", query_texts)
        self.assertNotIn("Quy định tại Điều 99 về cơ cấu nợ", query_texts)

    def test_07_deterministic_query_ids(self):
        def mock_gen(q0, count, cfg):
            return [
                {"text": "Variant A", "focus": "paraphrase"},
                {"text": "Variant B", "focus": "missing_aspect"},
            ]

        res = expand_question(
            question="Cơ cấu nợ",
            config=self.config,
            query_generator_fn=mock_gen,
        )

        ids = [q["query_id"] for q in res["queries"]]
        self.assertEqual(ids, ["Q0", "Q1", "Q2"])

    def test_08_09_cache_hit_does_not_call_generator_again(self):
        call_count = 0

        def mock_gen(q0, count, cfg):
            nonlocal call_count
            call_count += 1
            return [{"text": "Variant A", "focus": "paraphrase"}]

        # Call 1
        res1 = expand_question("Cơ cấu nợ", config=self.config, query_generator_fn=mock_gen)
        self.assertFalse(res1["cache_hit"])
        self.assertEqual(call_count, 1)

        # Call 2 with same question -> Cache hit!
        res2 = expand_question("Cơ cấu nợ", config=self.config, query_generator_fn=mock_gen)
        self.assertTrue(res2["cache_hit"])
        self.assertEqual(call_count, 1)  # Generator call count MUST remain 1

    def test_10_api_failure_returns_explicit_status(self):
        def failing_gen(q0, count, cfg):
            raise RuntimeError("Gemini API connection timeout")

        res = expand_question("Cơ cấu nợ", config=self.config, query_generator_fn=failing_gen)
        self.assertEqual(res["status"], "query_generation_unavailable")
        self.assertTrue(any("timeout" in w for w in res["warnings"]))

    def test_11_no_network_access_in_test(self):
        def mock_gen(q0, count, cfg):
            return [{"text": "Offline variant", "focus": "paraphrase"}]

        res = expand_question("Cơ cấu nợ", config=self.config, query_generator_fn=mock_gen)
        self.assertEqual(res["status"], "ready")
        self.assertEqual(len(res["queries"]), 2)


if __name__ == "__main__":
    unittest.main()
