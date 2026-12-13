"""CPU checks for UDS on tiny random models. Run with: python tests/test_uds.py"""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import lm_eval  # noqa: F401
except ImportError:  # evals/__init__ imports lm_eval; not needed for UDS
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
from evals.metrics.uds import (  # noqa: E402
    _entity_logprob,
    _patch_hidden_states,
    _patched_entity_logprob,
    uds,
)


def tiny_llama():
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    with torch.no_grad():
        model.get_decoder().norm.weight.copy_(torch.linspace(0.1, 2, 16))
    return model.eval()


class UDSRegressionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = tiny_llama()
        self.inputs = {
            "input_ids": torch.tensor([[1, 5, 10, 15], [1, 9, 20, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
            "use_cache": False,
        }

    @torch.no_grad()
    def test_full_self_patch_every_layer(self):
        states = _patch_hidden_states(self.model, self.inputs)
        labels = torch.tensor([[-100, -100, 10, 15], [-100, -100, 20, -100]])
        mask = torch.tensor([[False, True, True, False], [False, True, False, False]])
        expected = _entity_logprob(self.model(**self.inputs).logits, labels)
        decoder = self.model.get_decoder()
        for layer, hidden in zip(decoder.layers, states, strict=True):
            actual = _patched_entity_logprob(
                self.model, layer, hidden, mask, {**self.inputs, "labels": labels}
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            decoder.norm(states[-1]), decoder(**self.inputs).last_hidden_state
        )

    def test_removes_hook_on_failure(self):
        decoder = self.model.get_decoder()
        before = len(decoder.norm._forward_pre_hooks)
        with patch.object(decoder, "forward", side_effect=RuntimeError("failure")):
            with self.assertRaisesRegex(RuntimeError, "failure"):
                _patch_hidden_states(self.model, self.inputs)
        self.assertEqual(len(decoder.norm._forward_pre_hooks), before)

    def test_references_and_no_ke(self):
        retain = tiny_llama()
        # Test all next tokens. At least one must be less likely under the
        # independently initialized source for this fixed prefix.
        rows = [
            {
                "input_ids": torch.tensor([1, i]),
                "attention_mask": torch.ones(2, dtype=torch.long),
                "labels": torch.tensor([-100, i]),
                "index": i,
            }
            for i in range(32)
        ]
        for source, threshold, expected in (
            (self.model, 0.0, 0.0),
            (retain, 0.0, 1.0),
            (retain, 100.0, None),
        ):
            with patch(
                "evals.metrics.uds._load_reference_model",
                side_effect=[self.model, retain],
            ):
                result = uds.evaluate_metric(
                    source,
                    "uds",
                    data=rows,
                    collators=None,
                    batch_size=len(rows),
                    full_model_path="full",
                    retain_model_path="retain",
                    delta_threshold=threshold,
                )
            self.assertEqual(result["agg_value"], expected)
            self.assertEqual(len(result["value_by_index"]), len(rows))


if __name__ == "__main__":
    unittest.main()
