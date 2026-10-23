import unittest

import torch

from utils.utils import select_student_weighted_pseudo_labels


class StudentWeightedCandidateTests(unittest.TestCase):
    def _select(self, conf, intra, inter, geometry, epoch=0, total_epochs=5, **kwargs):
        return select_student_weighted_pseudo_labels(
            torch.tensor(conf, dtype=torch.float32),
            intra,
            inter,
            torch.tensor(geometry, dtype=torch.float32),
            epoch,
            total_epochs,
            temperature=kwargs.pop("temperature", 1.0),
            **kwargs,
        )

    def test_singleton_intersection_preserves_singleton_label(self):
        result = self._select(
            [[0.05, 0.7, 0.2, 0.05]],
            [[1]],
            [[1, 2]],
            [[0.0, -1.0, 10.0, 0.0]],
            epoch=4,
        )
        targets, valid, singleton, supplemental, margin = result
        self.assertEqual(targets.tolist(), [1])
        self.assertTrue(valid.tolist() == [True])
        self.assertTrue(singleton.tolist() == [True])
        self.assertTrue(supplemental.tolist() == [False])
        self.assertEqual(margin.tolist(), [-1.0])

    def test_empty_intersection_is_discarded(self):
        result = self._select(
            [[0.05, 0.65, 0.30, 0.0]],
            [[1]],
            [[2]],
            [[0.0, 0.1, 0.9, 0.0]],
            epoch=4,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())
        self.assertFalse(result[2].any().item())
        self.assertFalse(result[3].any().item())
        self.assertEqual(result[4].tolist(), [-1.0])

    def test_empty_candidate_pool_abstains(self):
        result = self._select(
            [[0.8, 0.2, 0.0, 0.0]],
            [[]],
            [[]],
            [[0.0, 1.0, 0.0, 0.0]],
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())
        self.assertFalse(result[2].any().item())
        self.assertFalse(result[3].any().item())
        self.assertEqual(result[4].tolist(), [-1.0])

    def test_empty_intersection_does_not_affect_valid_row(self):
        result = self._select(
            [[0.8, 0.2, 0.0, 0.0], [0.1, 0.6, 0.3, 0.0]],
            [[], [1, 2]],
            [[], [1, 2]],
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.1, 0.9, 0.0]],
            epoch=4,
        )
        self.assertEqual(result[0].tolist(), [-1, 2])
        self.assertEqual(result[1].tolist(), [False, True])
        self.assertEqual(result[3].tolist(), [False, True])

    def test_novel_only_filter_discards_single_shared_novel_label(self):
        result = self._select(
            [[0.6, 0.3, 0.1, 0.0]],
            [[0, 2, 3]],
            [[0, 3, 4]],
            [[0.0, 0.0, 0.1, 0.9]],
            epoch=4,
            novel_only=True,
            no_known=2,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())

    def test_novel_only_keeps_shared_novel_candidates(self):
        result = self._select(
            [[0.05, 0.05, 0.35, 0.55]],
            [[0, 2, 3]],
            [[2, 3]],
            [[0.0, 0.0, 0.1, 0.9]],
            epoch=4,
            novel_only=True,
            no_known=2,
        )
        self.assertEqual(result[0].tolist(), [3])
        self.assertTrue(result[3].tolist() == [True])

    def test_tie_is_rejected_by_supplemental_margin_gate(self):
        result = self._select(
            [[0.5, 0.25, 0.25, 0.0]],
            [[1, 2]],
            [[1, 2]],
            [[0.0, 0.0, 0.0, 0.0]],
            epoch=0,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())

    def test_small_fused_margin_abstains_supplemental_row(self):
        result = self._select(
            [[0.50, 0.26, 0.24, 0.0]],
            [[1, 2]],
            [[1, 2]],
            [[0.0, 0.01, 0.0, 0.0]],
            epoch=0,
            min_margin=0.05,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())
        self.assertFalse(result[3].any().item())
        self.assertLess(result[4].item(), 0.05)

    def test_margin_equal_to_threshold_is_rejected(self):
        # At epoch zero the fused evidence is the normalized teacher mass.
        result = self._select(
            [[0.50, 0.275, 0.225]],
            [[1, 2]],
            [[1, 2]],
            [[0.0, 0.0, 0.0]],
            epoch=0,
            min_margin=0.100001,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())

    def test_clear_fused_margin_accepts_supplemental_row(self):
        result = self._select(
            [[0.05, 0.65, 0.30, 0.0]],
            [[1, 2]],
            [[1, 2]],
            [[0.0, 0.1, 0.9, 0.0]],
            epoch=4,
            min_margin=0.05,
        )
        self.assertEqual(result[0].tolist(), [2])
        self.assertTrue(result[1].tolist() == [True])
        self.assertTrue(result[3].tolist() == [True])

    def test_multi_overlap_uses_intersection_and_student_evidence(self):
        result = self._select(
            [[0.05, 0.10, 0.35, 0.45, 0.05]],
            [[1, 2, 3]],
            [[2, 3, 4]],
            [[0.0, 0.0, 0.1, 0.9, 10.0]],
            epoch=4,
            min_margin=0.05,
        )
        # Only the shared pool {2, 3} is eligible; class 4 is ignored because
        # it is supported by only one generator.
        self.assertEqual(result[0].tolist(), [3])
        self.assertTrue(result[3].tolist() == [True])

    def test_single_sided_candidate_is_discarded(self):
        result = self._select(
            [[0.05, 0.90, 0.05]],
            [[1]],
            [[]],
            [[0.0, -2.0, 10.0]],
            epoch=4,
            min_margin=100.0,
        )
        self.assertEqual(result[0].tolist(), [-1])
        self.assertFalse(result[1].any().item())
        self.assertFalse(result[3].any().item())

    def test_singleton_ignores_supplemental_margin_gate(self):
        result = self._select(
            [[0.1, 0.8, 0.1, 0.0]],
            [[1]],
            [[1]],
            [[0.0, -10.0, 10.0, 0.0]],
            epoch=0,
            min_margin=100.0,
        )
        self.assertEqual(result[0].tolist(), [1])
        self.assertTrue(result[1].tolist() == [True])
        self.assertTrue(result[2].tolist() == [True])


if __name__ == "__main__":
    unittest.main()
