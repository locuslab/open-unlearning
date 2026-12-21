from lm_eval.models.hf_vlms import HFLM
from lm_eval.tasks import TaskManager
from omegaconf import OmegaConf

from evals.lm_eval import LMEvalEvaluator


class HubbleEvaluator(LMEvalEvaluator):
    """Runs lm-eval tasks on several splits of the Hubble data: every task in `tasks` on
    every split in `splits`, reading <data_dir>/<split>/<file>, then `pretraining_tasks`
    once. Results of a split go to Hubble_<split>_*.json, with summary keys prefixed by the
    split; those of the pretraining tasks go to Hubble_pretraining_*.json.
    """

    def __init__(self, eval_cfg, **kwargs):
        super().__init__(eval_cfg, **kwargs)
        self.split_tasks = self.tasks
        tasks = self.eval_cfg.pretraining_tasks
        self.pretraining_tasks = OmegaConf.to_container(tasks)
        include_path = OmegaConf.to_container(self.eval_cfg.include_path)
        self.task_manager = TaskManager(include_path=include_path)

    def prepare_model(self, model, **kwargs):
        model.eval()
        return HFLM(model, batch_size=self.eval_cfg.batch_size)

    def evaluate(self, model, output_dir=None, overwrite=None, **kwargs):
        summary = {}
        for split in self.eval_cfg.splits:
            self.name = f"Hubble_{split}"
            self.tasks = []
            for task in self.split_tasks:
                file = f"{self.eval_cfg.data_dir}/{split}/{task['file']}"
                # a task reads one of these two, depending on its definition
                data_files = {"validation": file, "test": file}
                self.tasks.append(
                    {
                        "task": task["task"],
                        "dataset_path": "json",
                        "dataset_kwargs": {"data_files": data_files},
                    }
                )
            results = super().evaluate(model, output_dir, overwrite, **kwargs)
            summary.update({f"{split}/{k}": v for k, v in results.items()})

        self.name = "Hubble_pretraining"
        self.tasks = self.pretraining_tasks
        summary.update(super().evaluate(model, output_dir, overwrite, **kwargs))
        return summary
