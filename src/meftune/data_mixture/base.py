"""Worker-side dataset contracts. Adapters own source semantics and evaluation."""

import unicodedata
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Generic, TypeVar

from meftune.artifacts.store import digest, encoded
from meftune.configuration.schema import ConfiguredAdapter, DatasetConfig
from meftune.data_mixture.schema import (
    EvaluationRecord,
    EvaluationResult,
    ExcludedRecord,
    NormalizedRecord,
)
from meftune.models.base import Renderer

Settings = TypeVar("Settings", bound=DatasetConfig)


class DatasetAdapter(ConfiguredAdapter, ABC, Generic[Settings]):
    settings: Settings
    grading_spec: str | None = None

    def load_source(self) -> Iterable[dict]:
        from datasets import load_dataset

        s = self.settings
        options = {"streaming": True, **s.hf_kwargs}
        return load_dataset(
            s.dataset_path, name=s.hf_subset, split=s.hf_split, revision=s.revision, **options
        )

    def problem_key(self, question: str) -> str:
        # Retain case, math symbols and TeX. Alternate solutions to the same question share a group.
        normalized = " ".join(unicodedata.normalize("NFC", question).split())
        return digest(normalized.encode())

    def sample_key(self, uid: str) -> str:
        s = self.settings
        origin = [s.dataset_path, s.hf_subset, s.hf_split, uid]
        if "data_files" in s.hf_kwargs:
            origin.append(s.hf_kwargs["data_files"])
        return digest(encoded(origin))

    @abstractmethod
    def normalize(self, row: dict) -> NormalizedRecord: ...

    @abstractmethod
    def render_inputs(self, record: NormalizedRecord, *, training: bool) -> list[dict[str, str]] | str: ...

    def evaluation_examples(self, seed):
        for raw in self.load_source():
            record = self.normalize(raw)
            yield record, self.render_inputs(record, training=False), []

    def reference_valid(self, verifier: dict) -> bool:
        raise ValueError("This dataset has no verification protocol")

    def prepare_sft_record(
        self, row: dict, renderer: Renderer, *, max_tokens: int | None
    ) -> NormalizedRecord:
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("Expected a positive SFT token limit")
        record = self.normalize(row)
        count = renderer.count_tokens(self.render_inputs(record, training=True))
        if max_tokens is not None and count > max_tokens:
            raise ExcludedRecord(record.source.uuid, "over_token_limit", rendered_token_count=count)
        return replace(record, rendered_token_count=count)

    @abstractmethod
    def evaluate(self, records: Sequence[EvaluationRecord]) -> Sequence[EvaluationResult]: ...


def evaluate_mixed(adapters, records: Sequence[EvaluationRecord]) -> list[EvaluationResult]:
    """Dispatch by the caller's frozen source binding and reassemble the original draw order."""

    def key(r):
        return r.source_id, r.sample_id, r.draw_id, r.checkpoint_id, r.decoding_profile

    batches = defaultdict(list)
    order = [key(r) for r in records]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate evaluation draw")
    for record in records:
        batches[record.source_id].append(record)
    results = {}
    for source, batch in batches.items():
        grades = adapters[source].evaluate(batch)
        graded = {key(r): r for r in grades}
        if len(grades) != len(batch) or graded.keys() != {key(r) for r in batch}:
            raise ValueError(f"Grader returned inconsistent draw IDs for {source}")
        results.update(graded)
    return [results[k] for k in order]
