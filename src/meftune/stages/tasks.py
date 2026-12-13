"""Resolve task bindings to keyed actor prompts, verifier inputs and source-owned grading."""

import json
from dataclasses import dataclass
from pathlib import Path

from hydra.utils import get_class

from meftune.artifacts.store import digest, encoded
from meftune.configuration.compose import adapter
from meftune.configuration.schema import DatasetConfig
from meftune.data_mixture.schema import NormalizedRecord, SourceRecord


@dataclass
class TaskItem:
    source_id: str
    sample_id: str
    problem_id: str
    prompt: list | str
    verifier: dict
    stop: list

    @property
    def key(self):
        return self.source_id, self.sample_id


def load_tasks(context, inputs, seed):
    adapters, items = {}, {}

    def register(name, settings):
        cfg = adapter(settings, DatasetConfig, "tasks")
        instance = get_class(cfg._target_)(cfg, context)
        if name in adapters and adapters[name].settings != cfg:
            raise ValueError("Conflicting task source " + name)
        adapters[name] = instance
        return instance

    def add(item):
        if item.key in items:
            raise ValueError(f"Duplicate evaluation item {item.key}")
        items[item.key] = item

    for bound in inputs.bindings.get("tasks", []):
        settings = bound["settings"]
        name = settings["dataset_path"] + "@" + digest(encoded(settings))[:12]
        data = register(name, settings)
        for row, prompt, until in data.evaluation_examples(seed):
            add(
                TaskItem(
                    name, row.sample_id, row.problem_id, prompt, row.verifier, until
                )
            )
    for ref in inputs.artifacts.get("tasks", []):
        import pyarrow.parquet as pq

        root = Path(ref.local_path)
        source_file = root / "sources.json"
        settings = json.loads(source_file.read_bytes()) if source_file.exists() else {}
        (file,) = root.glob("*.parquet")
        for batch in pq.ParquetFile(file).iter_batches(batch_size=128):
            for r in batch.to_pylist():
                name = r["source_id"]
                src = SourceRecord(**r["source"])
                if name not in adapters:
                    register(
                        name,
                        settings.get(
                            name,
                            {
                                "_target_": src.adapter,
                                "dataset_path": src.dataset_path,
                                "revision": src.revision,
                                "hf_subset": src.hf_subset,
                                "hf_split": src.split,
                                "supported_stages": ["evaluate"],
                            },
                        ),
                    )
                row = NormalizedRecord(
                    r["sample_id"],
                    r["problem_id"],
                    r["problem"],
                    src,
                    r["messages"] or [],
                    json.loads(r["verifier_json"]),
                )
                prompt = r["prompt"] or adapters[name].render_inputs(
                    row, training=False
                )
                add(
                    TaskItem(
                        name, row.sample_id, row.problem_id, prompt, row.verifier, []
                    )
                )
    if not items:
        raise ValueError("Evaluation task panel is empty")
    return items, adapters
