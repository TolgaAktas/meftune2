"""Stage metadata for offline planning. Worker implementations can load backends lazily."""

from dataclasses import dataclass, field
from typing import Protocol

from meftune.configuration.schema import (
    RL,
    SFT,
    Curation,
    FixtureText,
    Inference,
    Preparation,
    StageConfig,
)


@dataclass(frozen=True)
class Port:
    kinds: tuple[str, ...]
    many: bool = False
    optional: bool = False


@dataclass(frozen=True)
class StageContract:
    schema: type[StageConfig]
    inputs: dict[str, Port]
    outputs: dict[str, str]
    role: str
    handler: str | None = None


model = Port(("model",))
tasks = Port(("dataset", "sft_data", "rl_data"), many=True)
training_outputs = {
    "final_model": "model",
    "checkpoint_index": "checkpoint_index",
    "metrics": "metrics",
}

STAGES = {
    "fixture_write": StageContract(
        FixtureText, {}, {"text": "text"}, "cpu", "meftune.stages.fixtures.WriteText"
    ),
    "fixture_read": StageContract(
        StageConfig,
        {"source": Port(("text",))},
        {"receipt": "receipt"},
        "cpu",
        "meftune.stages.fixtures.ReadText",
    ),
    "curate": StageContract(
        Curation,
        {
            "model": Port(("model",), optional=True),
            "mixtures": Port(("mixture",), many=True),
            "holdouts": Port(("dataset",), many=True, optional=True),
        },
        {},
        "cpu",
        "meftune.stages.curate.Curate",
    ),
    "prepare_sft": StageContract(
        Preparation,
        {"model": model, "data": Port(("sft_data",))},
        {},
        "cpu",
        "meftune.stages.prepare_sft.PrepareSFT",
    ),
    "sft": StageContract(
        SFT,
        {
            "model": model,
            "data": Port(("prepared_sft",)),
            "validation": Port(("prepared_sft",), optional=True),
        },
        training_outputs,
        "training",
        "meftune.stages.sft.SFTStageTrainer",
    ),
    "rl": StageContract(
        RL,
        {"model": model, "data": Port(("rl_data",))},
        {**training_outputs, "rollouts": "rollouts"},
        "learner",
    ),
    "infer": StageContract(
        Inference,
        {"models": Port(("model", "checkpoint_index"), many=True), "tasks": tasks},
        {"predictions": "predictions"},
        "inference",
        "meftune.stages.infer.Infer",
    ),
    "evaluate": StageContract(
        StageConfig,
        {"predictions": Port(("predictions", "rollouts")), "tasks": tasks},
        {"scores": "scores", "metrics": "metrics"},
        "cpu",
        "meftune.stages.evaluate.Evaluate",
    ),
}


@dataclass(frozen=True)
class ArtifactInput:
    kind: str
    manifest: str
    digest: str
    local_path: str


@dataclass(frozen=True)
class StageInputs:
    bindings: dict
    artifacts: dict[str, list[ArtifactInput]]


@dataclass(frozen=True)
class StageContext:
    run_id: str
    stage_id: str
    attempt_id: str
    workspace: str
    publication_fence: str
    stage: StageConfig
    required_outputs: tuple[str, ...] = ()
    store_root: str | None = None
    allocation_attempt: str | None = None
    recovery: dict | None = None
    spot_warnings: bool = False
    execution_profile: dict | None = None
    tracking_labels: dict | None = None


@dataclass(frozen=True)
class StageResult:
    outputs: dict
    counters: dict[str, float]
    public_files: dict[str, tuple[str, str]] = field(default_factory=dict)


class Stage(Protocol):
    def run(self, context: StageContext, inputs: StageInputs) -> StageResult: ...
