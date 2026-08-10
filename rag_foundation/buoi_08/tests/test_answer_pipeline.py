"""
test_answer_pipeline.py - Unit tests cho Advanced RAG Answer Pipeline & Compare trong Buổi 08.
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
    load_config,
    query_advanced_rag,
    compare_retrieval_modes,
    prepare_semantic_command,
    RerankerUnavailableError,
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


def mock_reranker_fn(pairs, config):
    return [float(10 - idx) for idx in range(len(pairs))]


class TestAnswerPipeline(unittest.TestCase):

    def setUp(self):
        sample_path = FIXTURES_DIR / "chunks_advanced_sample.json"
        with open(sample_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.chroma_path = Path(self.temp_dir.name) / "chroma"
        self.config = load_config()

        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

    def tearDown(self):
        try:
            self.temp_dir.cleanup()
        except Exception:
            pass

    def test_01_mode_gating_rules(self):
        def mock_gen(prompt, evidences, cfg):
            return "Trả lời câu hỏi [E1]."

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        self.assertEqual(res["status"], "answered")
        for ev in res["evidence"]:
            if ev["accepted"]:
                self.assertGreaterEqual(ev["rerank_score"], self.config["RERANK_MIN_SCORE"])

    def test_02_rejected_evidence_not_in_prompt(self):
        captured_prompt = ""

        def mock_gen(prompt, evidences, cfg):
            nonlocal captured_prompt
            captured_prompt = prompt
            return "Trả lời [E1]"

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        rejected_ids = [e["evidence_id"] for e in res["evidence"] if not e["accepted"]]
        for r_id in rejected_ids:
            self.assertNotIn(f"[{r_id}]", captured_prompt)

    def test_03_trace_counts_and_timings_complete(self):
        def mock_gen(prompt, evidences, cfg):
            return "Trả lời [E1]"

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        tr = res["trace"]
        required_trace_keys = {
            "bm25_candidates",
            "semantic_candidates",
            "overlap",
            "union",
            "reranked",
            "accepted",
            "generation_called",
            "latency_ms",
        }
        self.assertTrue(required_trace_keys.issubset(set(tr.keys())))
        required_latency_keys = {"bm25", "semantic", "fusion", "rerank", "generation", "total"}
        self.assertTrue(required_latency_keys.issubset(set(tr["latency_ms"].keys())))

    def test_04_citation_mapping_and_fake_label_warning(self):
        def mock_gen(prompt, evidences, cfg):
            return "Quy định tại [E1] và điều khoản phụ [E99]."

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        self.assertEqual(res["status"], "answered")
        self.assertIn("[Nguồn:", res["answer"])
        self.assertNotIn("[E99]", res["answer"])
        self.assertTrue(any("E99" in w for w in res["warnings"]))

    def test_05_generation_called_at_most_once(self):
        gen_calls = 0

        def mock_gen(prompt, evidences, cfg):
            nonlocal gen_calls
            gen_calls += 1
            return "Trả lời [E1]"

        query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        self.assertEqual(gen_calls, 1)

    def test_06_compare_does_not_call_generation(self):
        comp_res = compare_retrieval_modes(
            question="Cơ cấu nợ",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            reranker_fn=mock_reranker_fn,
        )

        self.assertIn("comparison_table", comp_res)
        self.assertIn("latencies_ms", comp_res)
        self.assertIn("mode_candidates", comp_res)
        self.assertEqual(len(comp_res["mode_candidates"]), 4)

    def test_07_reranker_unavailable_status(self):
        def failing_reranker(pairs, cfg):
            raise RerankerUnavailableError("Reranker model failed to load")

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=None,
            reranker_fn=failing_reranker,
        )

        self.assertEqual(res["status"], "reranker_unavailable")
        self.assertFalse(res["trace"]["generation_called"])

    def test_08_all_statuses_return_complete_schema(self):
        schema_keys = {"status", "mode", "question", "answer", "evidence", "citations", "warnings", "trace"}

        def mock_gen(prompt, evidences, cfg):
            return "Answer [E1]"

        res = query_advanced_rag(
            question="Cơ cấu nợ",
            mode="hybrid_rerank",
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
            generate_fn=mock_gen,
            reranker_fn=mock_reranker_fn,
        )

        self.assertTrue(schema_keys.issubset(set(res.keys())))


if __name__ == "__main__":
    unittest.main()
