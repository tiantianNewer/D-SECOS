import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import torch

from inspect_partial_low_rank import (
    history_append_layers,
    history_low_rank_stats,
    low_rank_stats,
    tensor_nbytes,
    write_log,
)


class PartialLowRankStatisticsTests(unittest.TestCase):
    def test_rank_one_matrix_has_exact_rank_one_reconstruction(self):
        left = torch.tensor([[1.0], [2.0], [-3.0], [4.0]])
        right = torch.tensor([[2.0, -1.0, 0.5]])
        stats = low_rank_stats(left @ right)

        self.assertEqual(stats["rank_90"], 1)
        self.assertEqual(stats["rank_95"], 1)
        self.assertEqual(stats["rank_99"], 1)
        self.assertAlmostEqual(stats["rank_energy"]["1"], 1.0, places=6)
        self.assertAlmostEqual(stats["rank_error"]["1"], 0.0, places=6)

    def test_rank_two_history_requires_two_components(self):
        source_a = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        source_b = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
        stats = history_low_rank_stats([source_a, source_b])

        self.assertIsNotNone(stats)
        self.assertEqual(stats["source_count"], 2)
        self.assertEqual(stats["rank_99"], 2)
        self.assertGreater(stats["rank_error"]["1"], 0.5)
        self.assertAlmostEqual(stats["rank_error"]["2"], 0.0, places=6)

    def test_fixed_partial_bytes_and_append_layers(self):
        shape = (78, 204, 768)
        self.assertEqual(tensor_nbytes(shape, torch.float32), 78 * 204 * 768 * 4)
        self.assertEqual(history_append_layers(depth=12, block_size=6), [0, 3, 6, 9])
        self.assertEqual(history_append_layers(depth=12, block_size=4), [0, 2, 4, 6, 8, 10])

    def test_storage_ratio_uses_full_shape_when_svd_is_sampled(self):
        matrix = torch.ones(4, 3)
        stats = low_rank_stats(matrix, storage_shape=(100, 3))

        self.assertEqual(stats["matrix_shape"], [4, 3])
        self.assertEqual(stats["storage_shape"], [100, 3])
        self.assertAlmostEqual(stats["rank_storage_ratio"]["1"], 103 / 300, places=6)

    def test_jsonl_log_has_metadata_layer_aggregation_and_summary(self):
        result = {
            "checkpoint": "checkpoint.pth.tar",
            "radio_checkpoint": "pretrained/c-radio_v3-b_half.pth.tar",
            "data_root": "cifar100",
            "split_file": "split.pkl",
            "pseudo_label_cache": "pseudo.pkl",
            "device": "cuda",
            "train_batch_size": 32,
            "input_metadata": {"student_branch": "mask_positive"},
            "student_input_batch": 78,
            "input_shape": [78, 3, 224, 224],
            "attnres_block_size": 6,
            "forward_mode": "eval + torch.inference_mode",
            "allocator_note": "theoretical bytes are separate",
            "history_append_layers": [0, 3, 6, 9],
            "max_svd_rows": 16,
            "seed": 25,
            "records": [{"layer": 0, "partial_bytes": 16}],
            "aggregation_records": [{"call_index": 0, "stage": "attention"}],
            "summary": {"partial_activation_compression_candidate": False},
        }
        with TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "log.txt"
            write_log(log_path, result)
            lines = [json.loads(line) for line in log_path.read_text().splitlines()]

        self.assertEqual([line["type"] for line in lines], [
            "run_metadata",
            "partial_layer",
            "attnres_aggregation",
            "summary",
        ])


if __name__ == "__main__":
    unittest.main()
