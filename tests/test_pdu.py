"""CPU checks for the PDU forget loss. Run with: python tests/test_pdu.py"""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trainer.unlearn.pdu import PDU  # noqa: E402

VOCAB = 7


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(
            torch.randn(VOCAB, VOCAB, generator=torch.Generator().manual_seed(0))
        )

    def forward(self, input_ids, attention_mask, labels=None):
        logits = self.table[input_ids]
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].transpose(1, 2), labels[:, 1:], ignore_index=-100
            )
        return CausalLMOutput(loss=loss, logits=logits)


def make_trainer():
    trainer = PDU.__new__(PDU)
    trainer.model = TinyLM()
    trainer.gamma, trainer.alpha = 1.0, 0.0
    trainer.preferences = [1.0, 0.0]
    trainer.retain_loss_eps = 0.0
    trainer.primal_dual = False
    trainer.retain_loss_type = "NLL"
    trainer.loss_names = ["forget_loss", "retain_loss"]
    trainer.logged = []
    trainer.log = trainer.logged.append
    return trainer


class PDUForgetLossTests(unittest.TestCase):
    def test_forget_loss_uses_logits_that_predict_answer_tokens(self):
        trainer = make_trainer()
        # prompt [1, 2, 3], answer [4, 5] + eos 6, right padded with 0
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])
        labels = torch.tensor([[-100, -100, -100, 4, 5, 6, -100, -100]])
        inputs = {
            "forget": {
                "input_ids": ids,
                "attention_mask": (labels != -100) | (ids != 0),
                "labels": labels,
            },
            "retain": {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "labels": labels,
            },
        }
        trainer.compute_loss(trainer.model, inputs)

        # positions 2, 3 and 4 predict the labelled tokens 4, 5 and 6
        logits = trainer.model.table[ids[0, 2:5]].detach()
        expected = ((logits.max(-1).values - logits.mean(-1)) ** 2).mean()
        self.assertAlmostEqual(
            trainer.logged[0]["forget_loss"], expected.item(), places=5
        )


if __name__ == "__main__":
    unittest.main()
