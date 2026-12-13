"""Structured records cross the curation, training and verifier boundaries."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceRecord:
    adapter: str
    dataset_path: str
    revision: str | None
    hf_subset: str | None
    split: str
    uuid: str
    source: str
    dataset: str
    subset: str
    license: str
    url: str | None
    user_url: str | None
    username: str | None


@dataclass(frozen=True)
class NormalizedRecord:
    sample_id: str
    problem_id: str
    problem: str
    source: SourceRecord
    messages: list[dict[str, str]]
    verifier: dict
    rendered_token_count: int | None = None


@dataclass(frozen=True)
class EvaluationRecord:
    sample_id: str
    draw_id: str
    completion: str
    verifier: dict


@dataclass(frozen=True)
class EvaluationResult:
    sample_id: str
    draw_id: str
    status: str
    metrics: dict[str, float]


class ExcludedRecord(ValueError):
    def __init__(self, uuid, reason, *, rendered_token_count=None):
        super().__init__(f"{uuid}: {reason}")
        self.uuid = uuid
        self.reason = reason
        self.rendered_token_count = rendered_token_count
