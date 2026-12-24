"""CPU checks for WGA and SatImp setup. Run with: python tests/test_wga_satimp.py"""

import sys
import tempfile
import unittest
from pathlib import Path

from transformers import LlamaConfig, LlamaForCausalLM, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trainer.unlearn.BalDRO import DrSatImp, GroupSatImp  # noqa: E402
from trainer.unlearn.satimp import SatImp  # noqa: E402
from trainer.unlearn.wga import WGA  # noqa: E402


def tiny_model():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(config)


class ReferenceModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.args = TrainingArguments(
            output_dir=self.tmp.name, report_to=[], use_cpu=True
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_reference_model_with_nll_retain_loss(self):
        # The WGA and SatImp losses never read a reference model.
        cases = [
            (WGA, {}),
            (SatImp, {}),
            (DrSatImp, {"beta_dv_forget": 1.0, "beta_dv_retain": 1.0}),
            (GroupSatImp, {}),
        ]
        for trainer_class, kwargs in cases:
            with self.subTest(trainer_class=trainer_class.__name__):
                trainer = trainer_class(
                    model=tiny_model(),
                    args=self.args,
                    retain_loss_type="NLL",
                    **kwargs,
                )
                self.assertIsNone(trainer.ref_model)

    def test_reference_model_with_kl_retain_loss(self):
        for trainer_class in (WGA, SatImp):
            with self.subTest(trainer_class=trainer_class.__name__):
                trainer = trainer_class(
                    model=tiny_model(), args=self.args, retain_loss_type="KL"
                )
                self.assertIsNotNone(trainer.ref_model)


if __name__ == "__main__":
    unittest.main()
