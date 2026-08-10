"""
test_evaluator.py - Unit tests kiểm tra tính đúng đắn của các chỉ số đánh giá trong evaluate.py.
"""

import sys
import unittest
from pathlib import Path

BUOI_08_DIR = Path(__file__).resolve().parent.parent
if str(BUOI_08_DIR) not in sys.path:
    sys.path.insert(0, str(BUOI_08_DIR))

from evaluate import (
    compute_recall_at_k,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_p50_latency,
)


class TestEvaluatorMetrics(unittest.TestCase):

    def test_01_recall_at_k_perfect(self):
        gold = ["C1", "C2"]
        retrieved = ["C1", "C2", "C3", "C4"]
        recall = compute_recall_at_k(retrieved, gold, k=2)
        self.assertEqual(recall, 1.0)

    def test_02_recall_at_k_partial_and_zero(self):
        gold = ["C1", "C2"]
        retrieved = ["C3", "C1", "C4", "C5"]
        # Top 2 contains only C1 -> Recall@2 = 1/2 = 0.5
        self.assertEqual(compute_recall_at_k(retrieved, gold, k=2), 0.5)

        retrieved_none = ["C9", "C10"]
        self.assertEqual(compute_recall_at_k(retrieved_none, gold, k=2), 0.0)

    def test_03_mrr_at_k(self):
        gold = ["C1", "C2"]

        # First gold is C1 at rank 2 -> MRR = 1/2 = 0.5
        retrieved = ["C3", "C1", "C4", "C2"]
        self.assertEqual(compute_mrr_at_k(retrieved, gold, k=4), 0.5)

        # First gold is C1 at rank 1 -> MRR = 1.0
        self.assertEqual(compute_mrr_at_k(["C1", "C3"], gold, k=2), 1.0)

        # No gold in top 2 -> MRR = 0.0
        self.assertEqual(compute_mrr_at_k(["C3", "C4"], gold, k=2), 0.0)

    def test_04_ndcg_at_k_hand_calculated(self):
        gold = ["C1", "C2"]
        retrieved = ["C3", "C1", "C4", "C5", "C2"]

        # Hand calculation for top 5:
        # DCG@5 = 0/log2(2) + 1/log2(3) + 0/log2(4) + 0/log2(5) + 1/log2(6)
        # 1/log2(3) ≈ 0.63092975, 1/log2(6) ≈ 0.3868528
        # DCG@5 ≈ 1.01778255
        # IDCG@5 = 1/log2(2) + 1/log2(3) = 1.0 + 0.63092975 = 1.63092975
        # nDCG@5 = 1.01778255 / 1.63092975 ≈ 0.6240505
        ndcg = compute_ndcg_at_k(retrieved, gold, k=5)
        self.assertAlmostEqual(ndcg, 0.62405, places=4)

    def test_05_ndcg_perfect_and_zero(self):
        gold = ["C1"]
        self.assertEqual(compute_ndcg_at_k(["C1", "C2"], gold, k=2), 1.0)
        self.assertEqual(compute_ndcg_at_k(["C3", "C4"], gold, k=2), 0.0)

    def test_06_p50_latency(self):
        self.assertEqual(compute_p50_latency([10.0, 50.0, 20.0]), 20.0)
        self.assertEqual(compute_p50_latency([10.0, 20.0, 30.0, 40.0]), 25.0)
        self.assertEqual(compute_p50_latency([]), 0.0)


if __name__ == "__main__":
    unittest.main()
