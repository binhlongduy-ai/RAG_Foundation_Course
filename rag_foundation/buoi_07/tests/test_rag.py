"""
test_rag.py - Automated Unit Tests for Buổi 07 RAG Pipeline.
Offline tests using unittest, unittest.mock, and temporary directories.
"""

import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_foundation.buoi_07.rag import (
    ALLOWED_STRATEGIES,
    BASE_DIR,
    generate_embeddings,
    get_chroma_client,
    get_collection_name,
    index_command,
    load_chunks,
    load_config,
    query_command,
    status_command,
    validate_chunk,
    validate_vector,
)


class TestRAGPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.fixture_dir = BASE_DIR / "tests" / "fixtures"

        # Mock test config with 128 dimensions for fast deterministic tests
        self.test_config = {
            "GEMINI_API_KEY": "test_mock_api_key_12345",
            "GEMINI_EMBEDDING_MODEL": "gemini-embedding-2",
            "GEMINI_EMBEDDING_DIM": 128,
            "GEMINI_GENERATION_MODEL": "gemini-3.5-flash-lite",
            "DEFAULT_TOP_K": 5,
            "RAG_MAX_DISTANCE": 0.45,
        }

    def tearDown(self):
        try:
            shutil.rmtree(self.temp_dir)
        except Exception:
            pass

    def _deterministic_mock_embed(self, chunks, cfg):
        vectors = []
        for idx, c in enumerate(chunks):
            vec = [0.05] * cfg["GEMINI_EMBEDDING_DIM"]
            vec[0] = float(idx + 1) * 0.1
            vectors.append(vec)
        return vectors

    # -------------------------------------------------------------------------
    # LOADER & VALIDATOR TESTS (Cases 1-9, 38)
    # -------------------------------------------------------------------------

    def test_01_loader_reads_json_list(self):
        chunks, stats = load_chunks(input_dir=self.fixture_dir, strategy="hierarchical")
        self.assertIsInstance(chunks, list)
        self.assertGreater(len(chunks), 0)
        self.assertEqual(stats["files_read"], 1)

    def test_02_loader_reads_json_object_with_chunks(self):
        obj_file = self.temp_dir / "obj_chunks.json"
        data = {
            "metadata": "test",
            "chunks": [
                {
                    "chunk_id": "obj:hierarchical:001",
                    "strategy": "hierarchical",
                    "source": "test.pdf",
                    "page_start": 1,
                    "page_end": 1,
                    "text": "Nội dung object chunk",
                }
            ],
        }
        with open(obj_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        chunks, stats = load_chunks(input_dir=self.temp_dir, strategy="hierarchical")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["chunk_id"], "obj:hierarchical:001")

    def test_03_loader_filters_correct_strategy_only(self):
        chunks_h, _ = load_chunks(input_dir=self.fixture_dir, strategy="hierarchical")
        chunks_s, _ = load_chunks(input_dir=self.fixture_dir, strategy="semantic")
        chunks_f, _ = load_chunks(input_dir=self.fixture_dir, strategy="fixed-size")

        for c in chunks_h:
            self.assertEqual(c["strategy"], "hierarchical")
        for c in chunks_s:
            self.assertEqual(c["strategy"], "semantic")
        for c in chunks_f:
            self.assertEqual(c["strategy"], "fixed-size")

        self.assertEqual(len(chunks_h), 3)
        self.assertEqual(len(chunks_s), 1)
        self.assertEqual(len(chunks_f), 1)

    def test_04_missing_required_field_fails(self):
        bad_chunk = {
            "strategy": "hierarchical",
            "source": "test.pdf",
            "page_start": 1,
            "page_end": 1,
            "text": "Nội dung thiếu chunk_id",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_chunk(bad_chunk, "bad.json", 0)
        self.assertIn("Thiếu trường bắt buộc 'chunk_id'", str(ctx.exception))

    def test_05_field_wrong_type_fails(self):
        bad_chunk = {
            "chunk_id": 12345,  # int instead of str
            "strategy": "hierarchical",
            "source": "test.pdf",
            "page_start": 1,
            "page_end": 1,
            "text": "Nội dung",
        }
        with self.assertRaises(ValueError):
            validate_chunk(bad_chunk, "bad.json", 0)

    def test_06_boolean_page_number_fails(self):
        bad_chunk = {
            "chunk_id": "c1",
            "strategy": "hierarchical",
            "source": "test.pdf",
            "page_start": True,  # boolean NOT allowed
            "page_end": 1,
            "text": "Nội dung",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_chunk(bad_chunk, "bad.json", 0)
        self.assertIn("page_start", str(ctx.exception))

    def test_07_page_start_greater_than_page_end_fails(self):
        bad_chunk = {
            "chunk_id": "c1",
            "strategy": "hierarchical",
            "source": "test.pdf",
            "page_start": 5,
            "page_end": 2,  # page_start > page_end
            "text": "Nội dung",
        }
        with self.assertRaises(ValueError) as ctx:
            validate_chunk(bad_chunk, "bad.json", 0)
        self.assertIn("lớn hơn", str(ctx.exception))

    def test_08_empty_text_skipped_and_counted(self):
        empty_file = self.temp_dir / "empty_text.json"
        data = [
            {
                "chunk_id": "c1",
                "strategy": "hierarchical",
                "source": "test.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "   ",  # whitespace empty text
            }
        ]
        with open(empty_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        chunks, stats = load_chunks(input_dir=self.temp_dir, strategy="hierarchical")
        self.assertEqual(len(chunks), 0)
        self.assertEqual(stats["empty_text_skipped"], 1)

    def test_09_duplicate_chunk_id_fails(self):
        dup_file = self.temp_dir / "dup.json"
        data = [
            {
                "chunk_id": "dup_01",
                "strategy": "hierarchical",
                "source": "test.pdf",
                "page_start": 1,
                "page_end": 1,
                "text": "Nội dung 1",
            },
            {
                "chunk_id": "dup_01",  # duplicate!
                "strategy": "hierarchical",
                "source": "test.pdf",
                "page_start": 2,
                "page_end": 2,
                "text": "Nội dung 2",
            },
        ]
        with open(dup_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        with self.assertRaises(ValueError) as ctx:
            load_chunks(input_dir=self.temp_dir, strategy="hierarchical")
        self.assertIn("Trùng lặp 'chunk_id'", str(ctx.exception))

    def test_38_loader_blocks_non_dict_record(self):
        invalid_rec_file = self.temp_dir / "non_dict.json"
        data = ["string record instead of dict"]
        with open(invalid_rec_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

        with self.assertRaises(ValueError) as ctx:
            load_chunks(input_dir=self.temp_dir, strategy="hierarchical")
        self.assertIn("JSON object", str(ctx.exception))

    # -------------------------------------------------------------------------
    # VECTOR & EMBEDDING VALIDATION TESTS (Cases 15-20, 39)
    # -------------------------------------------------------------------------

    def test_15_embedding_returning_wrong_number_of_vectors_fails(self):
        def bad_embed_fn(chunks, cfg):
            return [[0.1] * cfg["GEMINI_EMBEDDING_DIM"]]  # 1 vector for 3 chunks

        chunks, _ = load_chunks(input_dir=self.fixture_dir, strategy="hierarchical")
        with self.assertRaises(ValueError):
            generate_embeddings(chunks, self.test_config, embed_fn=bad_embed_fn)

    def test_16_embedding_returning_empty_vector_fails(self):
        def bad_embed_fn(chunks, cfg):
            return [[] for _ in chunks]

        chunks, _ = load_chunks(input_dir=self.fixture_dir, strategy="hierarchical")
        with self.assertRaises(ValueError):
            generate_embeddings(chunks, self.test_config, embed_fn=bad_embed_fn)

    def test_17_embedding_returning_wrong_dimension_fails(self):
        def bad_embed_fn(chunks, cfg):
            return [[0.1] * 50 for _ in chunks]  # 50 instead of 128

        chunks, _ = load_chunks(input_dir=self.fixture_dir, strategy="hierarchical")
        with self.assertRaises(ValueError) as ctx:
            generate_embeddings(chunks, self.test_config, embed_fn=bad_embed_fn)
        self.assertIn("số chiều", str(ctx.exception))

    def test_18_embedding_with_nan_or_inf_fails(self):
        vec_nan = [0.1] * 128
        vec_nan[5] = float("nan")

        vec_inf = [0.1] * 128
        vec_inf[10] = float("inf")

        with self.assertRaises(ValueError) as ctx1:
            validate_vector(vec_nan, 128, "c_nan")
        self.assertIn("NaN", str(ctx1.exception))

        with self.assertRaises(ValueError) as ctx2:
            validate_vector(vec_inf, 128, "c_inf")
        self.assertIn("Infinity", str(ctx2.exception))

    def test_19_embedding_error_before_upsert_does_not_add_records(self):
        def failing_embed_fn(chunks, cfg):
            raise RuntimeError("API error")

        with self.assertRaises(RuntimeError):
            index_command(
                "hierarchical",
                self.test_config,
                reset=True,
                input_dir=self.fixture_dir,
                chroma_path=self.temp_dir,
                embed_fn=failing_embed_fn,
            )

        st = status_command("hierarchical", self.test_config, chroma_path=self.temp_dir)
        self.assertFalse(st["exists"])

    def test_20_missing_api_key_fails_clearly_without_fake_vector(self):
        no_key_config = dict(self.test_config)
        no_key_config["GEMINI_API_KEY"] = ""

        with self.assertRaises(ValueError) as ctx:
            index_command(
                "hierarchical",
                no_key_config,
                reset=True,
                input_dir=self.fixture_dir,
                chroma_path=self.temp_dir,
                embed_fn=None,  # No mock, test real key check
            )
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_39_embedding_validator_blocks_boolean_and_zero_vector(self):
        bool_vec = [0.1] * 128
        bool_vec[0] = True  # bool not allowed

        zero_vec = [0.0] * 128  # all zeros not allowed

        with self.assertRaises(ValueError) as ctx1:
            validate_vector(bool_vec, 128, "c_bool")
        self.assertIn("không hợp lệ", str(ctx1.exception))

        with self.assertRaises(ValueError) as ctx2:
            validate_vector(zero_vec, 128, "c_zero")
        self.assertIn("zero vector", str(ctx2.exception))

    # -------------------------------------------------------------------------
    # CHROMADB INDEX & COLLECTION IDENTITY TESTS (Cases 10-14, 40-42)
    # -------------------------------------------------------------------------

    def test_10_index_twice_is_idempotent(self):
        res1 = index_command(
            "hierarchical",
            self.test_config,
            reset=False,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )
        self.assertEqual(res1["indexed_chunks"], 3)
        self.assertEqual(res1["total_records_in_collection"], 3)

        # Run index second time without reset
        res2 = index_command(
            "hierarchical",
            self.test_config,
            reset=False,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )
        self.assertEqual(res2["total_records_in_collection"], 3)

    def test_11_metadata_citation_saved_completely(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )
        client = get_chroma_client(self.temp_dir)
        col_name = get_collection_name("hierarchical", self.test_config)
        col = client.get_collection(col_name, embedding_function=None)
        data = col.get()

        meta0 = data["metadatas"][0]
        self.assertIn("source", meta0)
        self.assertIn("strategy", meta0)
        self.assertIn("page_start", meta0)
        self.assertIn("page_end", meta0)
        self.assertIn("chunk_id", meta0)

    def test_12_collection_identity_changes_with_strategy(self):
        name_h = get_collection_name("hierarchical", self.test_config)
        name_s = get_collection_name("semantic", self.test_config)
        self.assertNotEqual(name_h, name_s)

    def test_13_collection_identity_changes_with_model_or_dim(self):
        cfg2 = dict(self.test_config)
        cfg2["GEMINI_EMBEDDING_DIM"] = 256
        name1 = get_collection_name("hierarchical", self.test_config)
        name2 = get_collection_name("hierarchical", cfg2)
        self.assertNotEqual(name1, name2)

    def test_14_query_blocks_collection_with_metadata_mismatch(self):
        # Index with dim=128
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        # Attempt to query using a mismatched config (dim=256)
        cfg_mismatch = dict(self.test_config)
        cfg_mismatch["GEMINI_EMBEDDING_DIM"] = 256
        with self.assertRaises(ValueError):
            query_command(
                "Test question",
                strategy="hierarchical",
                config=cfg_mismatch,
                chroma_path=self.temp_dir,
                embed_fn=self._deterministic_mock_embed,
            )

    def test_40_status_on_empty_storage_does_not_create_collection(self):
        client = get_chroma_client(self.temp_dir)
        self.assertEqual(len(client.list_collections()), 0)

        st = status_command("hierarchical", self.test_config, chroma_path=self.temp_dir)
        self.assertFalse(st["exists"])
        self.assertEqual(st["count"], 0)
        self.assertEqual(len(client.list_collections()), 0)

    def test_41_reset_with_failing_embedding_retains_old_collection(self):
        # First index successfully
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        # Second index with reset=True and failing embed_fn
        def failing_embed(chunks, cfg):
            raise RuntimeError("API Fail")

        with self.assertRaises(RuntimeError):
            index_command(
                "hierarchical",
                self.test_config,
                reset=True,
                input_dir=self.fixture_dir,
                chroma_path=self.temp_dir,
                embed_fn=failing_embed,
            )

        # Confirm old collection is retained with count 3
        st = status_command("hierarchical", self.test_config, chroma_path=self.temp_dir)
        self.assertTrue(st["exists"])
        self.assertEqual(st["count"], 3)

    def test_42_existing_collection_mismatch_blocked_before_upsert(self):
        # Create collection manually with wrong metadata
        client = get_chroma_client(self.temp_dir)
        col_name = get_collection_name("hierarchical", self.test_config)
        client.create_collection(
            name=col_name,
            metadata={"strategy": "hierarchical", "embedding_model": "old_model", "embedding_dim": 128},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

        with self.assertRaises(ValueError) as ctx:
            index_command(
                "hierarchical",
                self.test_config,
                reset=False,
                input_dir=self.fixture_dir,
                chroma_path=self.temp_dir,
                embed_fn=self._deterministic_mock_embed,
            )
        self.assertIn("không khớp", str(ctx.exception))

    # -------------------------------------------------------------------------
    # RETRIEVAL, GROUNDING & CITATION TESTS (Cases 21-37, 43-47)
    # -------------------------------------------------------------------------

    def test_21_22_23_retrieval_top_k_order_and_bounds(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        def mock_gen(prompt, evs, cfg):
            return "Trả lời [E1]"

        # Test top_k = 2
        res2 = query_command(
            "Cơ cấu?",
            strategy="hierarchical",
            top_k=2,
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )
        self.assertEqual(len(res2["evidence"]), 2)
        self.assertEqual(res2["evidence"][0]["evidence_id"], "E1")
        self.assertEqual(res2["evidence"][1]["evidence_id"], "E2")

        # Test top_k = 10 (greater than collection count 3)
        res10 = query_command(
            "Cơ cấu?",
            strategy="hierarchical",
            top_k=10,
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )
        self.assertEqual(len(res10["evidence"]), 3)

    def test_24_empty_question_fails(self):
        with self.assertRaises(ValueError):
            query_command("   ", strategy="hierarchical", config=self.test_config, chroma_path=self.temp_dir)

    def test_25_top_k_out_of_bounds_fails(self):
        with self.assertRaises(ValueError):
            query_command("Hỏi", top_k=0, strategy="hierarchical", config=self.test_config, chroma_path=self.temp_dir)

        with self.assertRaises(ValueError):
            query_command("Hỏi", top_k=50, strategy="hierarchical", config=self.test_config, chroma_path=self.temp_dir)

    def test_26_query_on_empty_collection_fails(self):
        # Create empty collection
        client = get_chroma_client(self.temp_dir)
        col_name = get_collection_name("hierarchical", self.test_config)
        client.create_collection(
            name=col_name,
            metadata={"strategy": "hierarchical", "embedding_model": "gemini-embedding-2", "embedding_dim": 128},
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

        with self.assertRaises(ValueError) as ctx:
            query_command(
                "Hỏi",
                strategy="hierarchical",
                config=self.test_config,
                chroma_path=self.temp_dir,
                embed_fn=self._deterministic_mock_embed,
            )
        self.assertIn("đang rỗng", str(ctx.exception))

    def test_27_evidence_exceeds_threshold_returns_insufficient_evidence(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        # Set max distance to negative so all evidences exceed threshold
        strict_cfg = dict(self.test_config)
        strict_cfg["RAG_MAX_DISTANCE"] = -1.0

        mock_gen_called = []

        def mock_gen(prompt, evs, cfg):
            mock_gen_called.append(True)
            return "Answer"

        res = query_command(
            "Hỏi",
            strategy="hierarchical",
            config=strict_cfg,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )

        self.assertEqual(res["status"], "insufficient_evidence")
        self.assertIn("Không tìm thấy đủ thông tin", res["answer"])
        self.assertEqual(len(mock_gen_called), 0)  # Generation NOT called!

    def test_28_29_30_31_44_grounding_prompt_construction(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        captured_prompt = []

        def mock_gen(prompt, evs, cfg):
            captured_prompt.append(prompt)
            return "Trả lời [E1]"

        query_command(
            "Q_UNIQUE_TEST_QUESTION",
            strategy="hierarchical",
            top_k=1,
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )

        prompt_str = captured_prompt[0]
        self.assertIn("Q_UNIQUE_TEST_QUESTION", prompt_str)  # Case 29
        self.assertIn("Phạm vi điều chỉnh", prompt_str)  # Case 30: retrieved chunk text
        self.assertNotIn("Điều 3. Điều kiện", prompt_str)  # Case 31: non-retrieved top1 chunk text
        self.assertIn("=== BEGIN EVIDENCE DATA ===", prompt_str)  # Delimiter check
        self.assertIn("dữ liệu tham khảo thô", prompt_str)  # Case 44: untrusted data instruction

    def test_32_33_34_35_45_citation_mapping_and_invalid_labels(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        def mock_gen(prompt, evs, cfg):
            return "Theo [E1] (trang 1) và theo [E2] (trang 2-3) và lại [E1], nhãn giả [E99]."

        res = query_command(
            "Cơ cấu?",
            strategy="hierarchical",
            top_k=2,
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )

        answer = res["answer"]
        citations = res["citations"]
        warnings = res["warnings"]

        # Single page citation format: tr. 1 (Case 32, 34)
        self.assertIn("[Nguồn: sample_doc_01.pdf, tr. 1, chunk: sample_doc_01:hierarchical:0001]", answer)

        # Multi-page range citation format: tr. 2-3 (Case 33)
        self.assertIn("[Nguồn: sample_doc_01.pdf, tr. 2-3, chunk: sample_doc_01:hierarchical:0002]", answer)

        # E99 removed and added to warnings (Case 35, 45)
        self.assertNotIn("[E99]", answer)
        self.assertGreater(len(warnings), 0)
        self.assertIn("E99", warnings[0])

        # Citations list deduplicated (Case 45)
        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0]["evidence_id"], "E1")
        self.assertEqual(citations[1]["evidence_id"], "E2")

    def test_36_46_generation_failure_or_empty_returns_retrieval_only(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        def failing_gen(prompt, evs, cfg):
            raise RuntimeError("LLM API Error")

        def empty_gen(prompt, evs, cfg):
            return "   "  # empty text

        res_fail = query_command(
            "Hỏi",
            strategy="hierarchical",
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=failing_gen,
        )

        self.assertEqual(res_fail["status"], "retrieval_only")
        self.assertIn("chưa thể tạo câu trả lời", res_fail["answer"])
        self.assertGreater(len(res_fail["evidence"]), 0)

        res_empty = query_command(
            "Hỏi",
            strategy="hierarchical",
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=empty_gen,
        )

        self.assertEqual(res_empty["status"], "retrieval_only")

    def test_37_result_structure_contains_all_8_fields(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        def mock_gen(prompt, evs, cfg):
            return "Answer [E1]"

        res = query_command(
            "Hỏi",
            strategy="hierarchical",
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen,
        )

        expected_keys = {
            "status",
            "answer",
            "evidence",
            "citations",
            "warnings",
            "collection",
            "strategy",
            "top_k",
        }
        self.assertEqual(set(res.keys()), expected_keys)

    def test_43_one_evidence_accepted_one_rejected_behavior(self):
        index_command(
            "hierarchical",
            self.test_config,
            reset=True,
            input_dir=self.fixture_dir,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
        )

        # Set RAG_MAX_DISTANCE such that first evidence is accepted, second is rejected
        cfg_custom = dict(self.test_config)
        # Vector distances from mock: E1 dist is lower than E2
        # Let's inspect distance values and set threshold in between
        query_res = query_command(
            "Hỏi",
            strategy="hierarchical",
            top_k=2,
            config=self.test_config,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=lambda p, evs, c: "Ans [E1]",
        )
        d1 = query_res["evidence"][0]["distance"]
        d2 = query_res["evidence"][1]["distance"]

        cfg_custom["RAG_MAX_DISTANCE"] = (d1 + d2) / 2.0

        captured_evidences = []

        def mock_gen_capture(prompt, evs, cfg):
            captured_evidences.extend(evs)
            return "Answer [E1]"

        res = query_command(
            "Hỏi",
            strategy="hierarchical",
            top_k=2,
            config=cfg_custom,
            chroma_path=self.temp_dir,
            embed_fn=self._deterministic_mock_embed,
            generate_fn=mock_gen_capture,
        )

        # All 2 retrieved evidences retained in result["evidence"]
        self.assertEqual(len(res["evidence"]), 2)
        self.assertTrue(res["evidence"][0]["accepted"])
        self.assertFalse(res["evidence"][1]["accepted"])

        # Prompt generation ONLY receives accepted evidence (len == 1)
        self.assertEqual(len(captured_evidences), 1)
        self.assertEqual(captured_evidences[0]["evidence_id"], "E1")

    def test_47_cwd_independence(self):
        # Verify load_config and path resolutions work regardless of os.getcwd()
        orig_cwd = os.getcwd()
        try:
            os.chdir(self.temp_dir)
            cfg = load_config()
            self.assertIn("GEMINI_EMBEDDING_MODEL", cfg)
        finally:
            os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
