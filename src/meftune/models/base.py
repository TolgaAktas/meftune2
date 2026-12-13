"""CPU model inputs used by curation, preparation and model workers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from meftune.artifacts.manifest import ArtifactRef
from meftune.artifacts.models import ResolvedModel, resolve_model
from meftune.artifacts.store import ArtifactError
from meftune.configuration.schema import ConfiguredAdapter, ModelConfig


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int
    role: str
    section: str  # control, content or reasoning


@dataclass(frozen=True)
class RenderedInput:
    text: str
    input_ids: list[int]
    spans: list[TokenSpan]


class Renderer(Protocol):
    def render(self, messages: list[dict[str, str]], *, generation: bool = False) -> RenderedInput: ...

    def count_tokens(self, messages: list[dict[str, str]] | str, *, generation: bool = False) -> int: ...


class ModelAdapter(ConfiguredAdapter, ABC):
    settings_type = ModelConfig

    def resolve(
        self, cache: Path, *, tokenizer_only=False, artifact: ArtifactRef | None = None
    ) -> ResolvedModel:
        native = self.settings.native
        if (
            self.settings.intent == "resume"
            and native
            and self.context
            and not tokenizer_only
            and (self.context.run_id, self.context.stage_id) != (native.run_id, native.stage_id)
        ):
            raise ArtifactError("Exact resume requires the original run and stage identity")
        return resolve_model(self.settings, cache, tokenizer_only=tokenizer_only, artifact=artifact)

    @abstractmethod
    def renderer(self, model: ResolvedModel) -> Renderer: ...
