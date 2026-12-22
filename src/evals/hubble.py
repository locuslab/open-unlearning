from lm_eval import simple_evaluate
from lm_eval.models.hf_vlms import HFLM
from lm_eval.tasks import TaskManager
from omegaconf import OmegaConf

from evals.base import Evaluator


class HubbleEvaluator(Evaluator):
    """Runs lm-eval tasks on the Hubble data: `tasks` on every split in `splits`, reading
    <data_dir>/<split>/<file>, then `pretraining_tasks`, reading <data_dir>/<file>.
    Returns one number per task, the metric named for it in the config.
    """

    def __init__(self, eval_cfg, **kwargs):
        self.name = "Hubble"
        self.eval_cfg = eval_cfg
        include_path = OmegaConf.to_container(eval_cfg.include_path)
        self.task_manager = TaskManager(include_path=include_path)

    def evaluate(self, model, output_dir=None, **kwargs):
        cfg = self.eval_cfg
        output_dir = output_dir or cfg.output_dir
        model.eval()
        model = HFLM(model, batch_size=cfg.batch_size)
        # name, tasks, folder with their files
        runs = [(split, cfg.tasks, f"{cfg.data_dir}/{split}") for split in cfg.splits]
        runs.append(("pretraining", cfg.pretraining_tasks, cfg.data_dir))

        summary = {}
        for name, tasks, folder in runs:
            requests = []
            for task in tasks:
                file = f"{folder}/{task.file}"
                # a task reads one of these two, depending on its definition
                dataset_kwargs = {"data_files": {"validation": file, "test": file}}
                dataset = {"dataset_path": "json", "dataset_kwargs": dataset_kwargs}
                requests.append({"task": task.task, **dataset})
            results = simple_evaluate(
                model, tasks=requests, task_manager=self.task_manager
            )
            # the output for every text
            self.save_logs(results["samples"], f"{output_dir}/Hubble_{name}_EVAL.json")
            for task in tasks:
                # keys are "<metric>,<filter>", for example "acc,none"
                metrics = results["results"][task.task].items()
                metrics = {key.split(",")[0]: value for key, value in metrics}
                summary[f"{name}/{task.task}"] = metrics[task.metric]
        self.save_logs(summary, f"{output_dir}/Hubble_SUMMARY.json")
        return summary
