"""Worker-side dataset contracts. Adapters own source semantics and evaluation."""

import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Generic, TypeVar

from meftune.artifacts.store import digest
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

    @abstractmethod
    def normalize(self, row: dict) -> NormalizedRecord: ...

    @abstractmethod
    def render_inputs(self, record: NormalizedRecord, *, training: bool) -> list[dict[str, str]]: ...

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
