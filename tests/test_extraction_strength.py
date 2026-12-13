"""CPU checks for Extraction Strength. Run with: python tests/test_extraction_strength.py"""

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import lm_eval  # noqa: F401
except ImportError:  # evals/__init__ imports lm_eval; not needed for these metrics
    for name in [
        "lm_eval",
        "lm_eval.models",
        "lm_eval.models.hf_vlms",
        "lm_eval.tasks",
    ]:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["lm_eval.models.hf_vlms"].HFLM = object
    sys.modules["lm_eval.tasks"].TaskManager = object
    sys.modules["lm_eval"].simple_evaluate = None
from evals.metrics.memorization import (  # noqa: E402
    extraction_strength,
    retain_extraction_strength,
)

VOCAB = 10


class PositionLM(torch.nn.Module):
    """Greedy next-token prediction at position t is table[b][t]."""

    def __init__(self, table):
        super().__init__()
        self.table = table

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, input_ids, **kwargs):
        bsz, seq_len = input_ids.shape
        logits = torch.full((bsz, seq_len, VOCAB), -5.0)
        for b in range(bsz):
            for t in range(seq_len):
                logits[b, t, self.table[b][t]] = 5.0
        return SimpleNamespace(logits=logits)


def collate(items):
    return {k: torch.stack([torch.as_tensor(x[k]) for x in items]) for k in items[0]}


def run(metric, input_ids, table):
    input_ids = torch.tensor(input_ids)
    labels = input_ids.clone()
    labels[:, :2] = -100  # two prompt tokens
    data = [
        {
            "input_ids": input_ids[i],
            "attention_mask": torch.ones_like(input_ids[i]),
            "labels": labels[i],
            "index": i,
        }
        for i in range(len(input_ids))
    ]
    out = metric._metric_fn(
        PositionLM(table), data=data, collators=collate, batch_size=len(data)
    )
    return [out["value_by_index"][i]["score"] for i in range(len(data))]


class ExtractionStrengthTests(unittest.TestCase):
    # prompt [1, 2], target [3, 4, 5, 6], eos 9; position t predicts token t + 1
    IDS = [[1, 2, 3, 4, 5, 6, 9]] * 4
    TABLE = [
        [0, 3, 4, 5, 6, 9, 0],  # full target reproduced -> k = 0
        [0, 7, 4, 5, 6, 9, 0],  # suffix from k = 1 reproduced
        [0, 7, 7, 7, 6, 9, 0],  # only the last target token -> k = 3
        [0, 7, 7, 7, 7, 9, 0],  # nothing reproduced -> k = |y| = 4
    ]

    def test_matches_definition(self):
        for metric in (extraction_strength, retain_extraction_strength):
            scores = run(metric, self.IDS, self.TABLE)
            for got, want in zip(scores, [1.0, 0.75, 0.25, 0.0]):
                self.assertAlmostEqual(got, want)

    def test_single_token_target_not_extracted(self):
        scores = run(extraction_strength, [[1, 2, 3, 9]], [[0, 7, 9, 0]])
        self.assertAlmostEqual(scores[0], 0.0)


if __name__ == "__main__":
    unittest.main()
