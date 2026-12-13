"""CPU checks for the MUSE KnowMem UDS config. Run with: python tests/test_muse_uds.py"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.utils import IGNORE_INDEX, preprocess_chat_instance  # noqa: E402


def muse_config(corpus, metrics=None):
    overrides = [
        "experiment=eval/muse/default",
        "task_name=test",
        f"data_split={corpus}",
    ]
    if metrics:
        overrides.append(f"eval/muse_metrics@eval.muse.muse_metrics=[{metrics}]")
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        return compose(config_name="eval", overrides=overrides)


class MuseUDSTests(unittest.TestCase):
    def test_corpus_and_generation_are_independent(self):
        self.assertNotIn("uds", muse_config("News").eval.muse.metrics)
        for corpus in ("News", "Books"):
            cfg = muse_config(corpus, "uds,forget_knowmem_ROUGE,retain_knowmem_ROUGE")
            metrics = cfg.eval.muse.metrics
            metric = metrics.uds
            path = f"muse-bench/MUSE-{corpus}"
            self.assertEqual(metric.full_model_path, path + "_target")
            self.assertEqual(metric.retain_model_path, path + "_retrain")
            args = metric.datasets.MUSE_forget_knowmem.args
            self.assertEqual(args.hf_args.path, path)
            self.assertEqual(args.hf_args.split, "forget_qa")
            self.assertEqual(args.few_shot_dataset_hf_args.path, path)
            self.assertEqual(args.few_shot_dataset_hf_args.split, "forget_qa_icl")
            self.assertTrue(args.label_answer_only)
            self.assertFalse(args.predict_with_generate)
            generation = metrics.forget_knowmem_ROUGE.datasets.MUSE_forget_knowmem.args
            self.assertTrue(generation.predict_with_generate)
            self.assertNotIn("label_answer_only", generation)

    def test_answer_boundary(self):
        cfg = muse_config("Books", "uds")
        self.assertEqual(list(cfg.eval.muse.metrics), ["uds"])
        template = cfg.model.template_args
        prompt = "Question: A\nAnswer: Demo\n\nQuestion: B\nAnswer: "
        boundary = len(prompt)
        tokenizer = Mock(is_fast=True)
        tokenizer.return_value = {
            "input_ids": [1, 3, 4, 5, 2],
            "offset_mapping": [
                (0, 0),
                (0, boundary - 1),
                (boundary - 1, boundary + 3),
                (boundary + 3, boundary + 4),
                (0, 0),
            ],
        }

        def sample(limit):
            return preprocess_chat_instance(
                tokenizer,
                template,
                ["A", "B"],
                ["Demo", "Yes!"],
                limit,
                label_answer_only=True,
            )

        item = sample(5)
        tokenizer.assert_called_once_with(
            prompt + "Yes!", add_special_tokens=True, return_offsets_mapping=True
        )
        self.assertEqual(
            item["labels"].tolist(), [IGNORE_INDEX] * 2 + [4, 5, IGNORE_INDEX]
        )
        with self.assertRaisesRegex(ValueError, "max_length"):
            sample(4)
        tokenizer.return_value["offset_mapping"] = [(0, 0)] * 5
        with self.assertRaisesRegex(ValueError, "no predictable"):
            sample(5)


if __name__ == "__main__":
    unittest.main()
