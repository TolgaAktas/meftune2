"""Grade saved GSM8K responses with the filters and metrics shipped by lm-eval."""

import re
from dataclasses import dataclass, replace
from functools import cached_property
from importlib.metadata import version
from importlib.resources import files

from meftune.configuration.schema import DatasetConfig
from meftune.data_mixture.math500 import QuestionDataset


@dataclass
class GSM8KConfig(DatasetConfig):
    harness_task: str = "gsm8k"
    harness_version: str = "0.4.13"
    primary_filter: str = "strict-match"


class GSM8K(QuestionDataset):
    settings_type = GSM8KConfig
    grading_spec = "gsm8k"
    question_field = "question"

    @cached_property
    def task_config(self):
        import yaml

        s = self.settings
        if s.harness_task != "gsm8k" or version("lm-eval") != s.harness_version:
            raise ValueError("GSM8K task or installed lm-eval version does not match the dataset config")
        return yaml.safe_load(files("lm_eval").joinpath("tasks/gsm8k/gsm8k.yaml").read_text())

    def normalize(self, row):
        record = super().normalize(row)
        return replace(
            record, verifier={"document": {"question": record.problem, "answer": row.get("answer")}}
        )

    def render_inputs(self, record, *, training):
        from lm_eval.utils import apply_template

        if training:
            raise ValueError("GSM8K benchmark has no SFT demonstration")
        return apply_template(self.task_config["doc_to_text"], {"question": record.problem})

    def evaluation_examples(self, seed):
        from lm_eval.api.task import ConfigurableTask

        s = self.settings
        task = ConfigurableTask(
            config={
                **self.task_config,
                "dataset_path": s.dataset_path,
                "dataset_name": s.hf_subset,
                "test_split": s.hf_split,
                "dataset_kwargs": {**s.hf_kwargs, "revision": s.revision},
            }
        )
        task.set_fewshot_seed(seed)
        task.build_all_requests(rank=0, world_size=1)
        for instance in task.instances:
            prompt, options = instance.args
            yield self.normalize(instance.doc), prompt, options["until"]

    def reference_valid(self, verifier):
        doc = verifier.get("document") or {}
        answer = doc.get("answer")
        return (
            isinstance(doc.get("question"), str)
            and isinstance(answer, str)
            and "#### " in answer
            and bool(
                re.fullmatch(
                    r"\$?-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?\.?", answer.rsplit("#### ", 1)[1].strip()
                )
            )
        )

    def evaluate(self, records):
        from datasets import Dataset
        from lm_eval.api.instance import Instance
        from lm_eval.api.task import ConfigurableTask

        valid = [r for r in records if self.reference_valid(r.verifier)]
        results = {}
        if valid:
            docs = [r.verifier["document"] for r in valid]

            class SavedResponsesTask(ConfigurableTask):
                def download(self, dataset_kwargs=None, **kwargs):
                    # The native task needs a split schema and one example at initialization.
                    # All requests have already been generated, so no few-shot corpus is needed.
                    self.dataset = {"train": [], "test": Dataset.from_list(docs)}

            task = SavedResponsesTask(config=self.task_config)
            task._instances = [
                Instance("generate_until", doc, (), i, resps=[r.completion])
                for i, (r, doc) in enumerate(zip(valid, docs, strict=True))
            ]
            task.apply_filters()
            for record, instance in zip(valid, task.instances, strict=True):
                metrics = {
                    f"exact_match/{name}": float(
                        task.process_results(instance.doc, [response])["exact_match"]
                    )
                    for name, response in instance.filtered_resps.items()
                }
                primary = self.settings.primary_filter
                metrics["accuracy"] = metrics[f"exact_match/{primary}"]
                status = (
                    "unparseable_prediction" if instance.filtered_resps[primary] == "[invalid]" else "scored"
                )
                results[id(record)] = record.result(status, metrics)
        return [results.get(id(r)) or r.result("invalid_reference", {}) for r in records]
