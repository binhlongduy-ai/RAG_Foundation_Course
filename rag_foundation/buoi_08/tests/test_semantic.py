"""
test_semantic.py - Unit tests cho Semantic Candidate Retrieval trong Buổi 08.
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
    search_semantic_candidates,
    advanced_rag_status,
    prepare_semantic_command,
)
from rag import get_chroma_client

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


class TestSemanticRetrieval(unittest.TestCase):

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

    def test_01_semantic_candidates_top_k_count_and_order(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        results = search_semantic_candidates(
            question="Cơ cấu lại thời hạn trả nợ",
            strategy="hierarchical",
            candidate_k=5,
            config=self.config,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        self.assertEqual(len(results), 5)
        ranks = [r["semantic_rank"] for r in results]
        self.assertEqual(ranks, [1, 2, 3, 4, 5])

        distances = [r["semantic_distance"] for r in results]
        self.assertEqual(distances, sorted(distances))

    def test_02_metadata_is_complete(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        results = search_semantic_candidates(
            question="Cơ cấu lại thời hạn trả nợ",
            strategy="hierarchical",
            candidate_k=3,
            config=self.config,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        required_keys = {"chunk_id", "text", "source", "page_start", "page_end", "semantic_rank", "semantic_distance"}
        for item in results:
            self.assertTrue(required_keys.issubset(set(item.keys())))
            self.assertIsInstance(item["semantic_distance"], float)

    def test_03_collection_mismatch_blocked(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        mismatched_config = self.config.copy()
        mismatched_config["GEMINI_EMBEDDING_MODEL"] = "other-model-v2"

        with self.assertRaises(ValueError):
            search_semantic_candidates(
                question="Cơ cấu nợ",
                strategy="hierarchical",
                candidate_k=3,
                config=mismatched_config,
                chroma_path=self.chroma_path,
                embed_fn=mock_embed_fn,
            )

    def test_04_status_does_not_create_collection(self):
        empty_chroma = Path(self.temp_dir.name) / "empty_chroma"
        status_res = advanced_rag_status(
            strategy="hierarchical",
            config=self.config,
            input_dir=FIXTURES_DIR,
            chroma_path=empty_chroma,
        )

        self.assertFalse(status_res["semantic_collection_exists"])
        self.assertEqual(status_res["semantic_collection_count"], 0)

        client = get_chroma_client(empty_chroma)
        col_names = [c.name for c in client.list_collections()]
        self.assertNotIn(status_res["semantic_collection_name"], col_names)

    def test_05_missing_api_key_fails_without_fake_vector(self):
        no_key_config = self.config.copy()
        no_key_config["GEMINI_API_KEY"] = ""

        with self.assertRaises(ValueError):
            prepare_semantic_command(
                strategy="hierarchical",
                config=no_key_config,
                reset=True,
                input_dir=FIXTURES_DIR,
                chroma_path=self.chroma_path,
                embed_fn=None,
            )

    def test_06_no_generation_called(self):
        prepare_semantic_command(
            strategy="hierarchical",
            config=self.config,
            reset=True,
            input_dir=FIXTURES_DIR,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        results = search_semantic_candidates(
            question="Cơ cấu nợ",
            strategy="hierarchical",
            candidate_k=3,
            config=self.config,
            chroma_path=self.chroma_path,
            embed_fn=mock_embed_fn,
        )

        for res in results:
            self.assertNotIn("answer", res)
            self.assertNotIn("generation", res)


if __name__ == "__main__":
    unittest.main()
