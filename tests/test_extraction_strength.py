"""CPU checks for Extraction Strength. Run with: python tests/test_extraction_strength.py"""

import sys
import types
import unittest
import warnings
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
    exact_memorization,
    extraction_strength,
    retain_extraction_strength,
)

from evals.metrics.mia import GradNormAttack, MinKProbAttack  # noqa: E402
from evals.metrics.utils import tokenwise_logprobs, tokenwise_vocab_logprobs  # noqa: E402

VOCAB = 10


class PositionLM(torch.nn.Module):
    """Greedy next-token prediction at position t is table[b][t]."""

    def __init__(self, table):
        super().__init__()
        self.table = table
        # The tokenizer uses 9. Token 7 must still count as a real completion.
        self.config = SimpleNamespace(eos_token_id=7)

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
        PositionLM(table),
        tokenizer=SimpleNamespace(eos_token_id=9),
        data=data,
        collators=collate,
        batch_size=len(data),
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

    def test_final_prediction_counts_without_eos(self):
        ids = [[1, 2, 3, 4, 5, 6, 7]]
        preds = [[0, 3, 4, 5, 6, 1, 0]]
        self.assertEqual(run(extraction_strength, ids, preds), [0.0])
        self.assertAlmostEqual(run(exact_memorization, ids, preds)[0], 0.8)

    def test_requires_explicit_eos_token_id(self):
        model = PositionLM([[1, 2]])
        batch = {
            "input_ids": torch.tensor([[0, 1]]),
            "labels": torch.tensor([[-100, 1]]),
        }
        for helper in (tokenwise_logprobs, tokenwise_vocab_logprobs):
            with self.subTest(helper=helper.__name__), self.assertRaisesRegex(
                TypeError, "eos_token_id"
            ):
                helper(model, batch)
        for attack, kwargs in [(MinKProbAttack, {}), (GradNormAttack, {"p": 2})]:
            with self.subTest(attack=attack.__name__), self.assertRaisesRegex(
                TypeError, "eos_token_id"
            ):
                attack(model, [], collate, batch_size=1, **kwargs)

    def test_tokenwise_helpers_agree_on_shifted_labels(self):
        ids = torch.tensor(
            [
                [1, 3, 9, 4, 9, 9],  # internal EOS and trailing padding
                [1, 3, 4, 5, 8, 9],  # non-contiguous labels, no EOS
                [1, 2, 3, 4, 5, 9],  # single target with no EOS
                [1, 2, 3, 4, 5, 9],  # only EOS
            ]
        )
        labels = torch.tensor(
            [
                [-100, 3, 9, 4, 9, -100],
                [-100, 3, -100, 5, 8, -100],
                [-100, -100, -100, -100, 5, -100],
                [-100, -100, -100, -100, -100, 9],
            ]
        )
        model = PositionLM(ids.roll(-1, dims=1))
        batch = {"input_ids": ids, "labels": labels}
        values, targets = tokenwise_logprobs(
            model, batch, return_labels=True, eos_token_id=9
        )
        vocab, other = tokenwise_vocab_logprobs(
            model, batch, return_labels=True, eos_token_id=9
        )
        for i, expected in enumerate([[3, 9, 4], [3, 5, 8], [5], []]):
            self.assertEqual(targets[i].tolist(), expected)
            self.assertEqual(other[i].tolist(), expected)
            self.assertEqual(tuple(vocab[i].shape), (len(expected), VOCAB))
            self.assertEqual(vocab[i].argmax(-1).tolist(), expected)
            gathered = vocab[i].gather(1, targets[i][:, None]).squeeze(1)
            torch.testing.assert_close(values[i], gathered)

    def test_unpredictable_first_label(self):
        model = PositionLM([[3, 4, 0]])
        ids = torch.tensor([[2, 3, 4]])
        for helper in (tokenwise_logprobs, tokenwise_vocab_logprobs):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                scores, labels = helper(
                    model,
                    {"input_ids": ids, "labels": ids},
                    return_labels=True,
                    eos_token_id=9,
                )
            self.assertTrue(any("Index 0" in str(w.message) for w in caught))
            self.assertEqual(labels[0].tolist(), [3, 4])
            self.assertEqual(len(scores[0]), 2)

    def test_single_token_target_not_extracted(self):
        scores = run(extraction_strength, [[1, 2, 3, 9]], [[0, 7, 9, 0]])
        self.assertAlmostEqual(scores[0], 0.0)


if __name__ == "__main__":
    unittest.main()
