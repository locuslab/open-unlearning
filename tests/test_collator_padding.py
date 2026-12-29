"""Run with python tests/test_collator_padding.py."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.collators import DataCollatorForSupervisedDataset  # noqa: E402


class TestPadding(unittest.TestCase):
    def test_shared_pad_eos(self):
        tokenizer = SimpleNamespace(pad_token_id=2, eos_token_id=2)
        rows = [
            {
                "input_ids": torch.tensor(ids),
                "attention_mask": torch.ones(len(ids), dtype=torch.long),
                "labels": torch.tensor(ids),
            }
            for ids in ([4, 2, 5, 2], [6, 2])
        ]
        for side, short in [("left", [0, 0, 1, 1]), ("right", [1, 1, 0, 0])]:
            with self.subTest(side=side):
                collate = DataCollatorForSupervisedDataset(tokenizer, padding_side=side)
                batch = collate(rows)
                mask = batch["attention_mask"]
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(mask.tolist(), [[1, 1, 1, 1], short])
                self.assertTrue(torch.equal(mask, batch["labels"].ne(-100)))
                self.assertTrue(collate(rows[:1])["attention_mask"].all())

    def test_supplied_mask_in_nested_batch(self):
        collate = DataCollatorForSupervisedDataset(SimpleNamespace(pad_token_id=0))
        rows = [
            {
                "forget": {
                    "input_ids": torch.tensor([4, 5]),
                    "attention_mask": torch.tensor([0, 1]),
                }
            },
            {
                "forget": {
                    "input_ids": torch.tensor([3]),
                    "attention_mask": torch.tensor([1]),
                }
            },
        ]
        mask = collate(rows)["forget"]["attention_mask"]
        self.assertEqual(mask.tolist(), [[0, 1], [1, 0]])


if __name__ == "__main__":
    unittest.main()
