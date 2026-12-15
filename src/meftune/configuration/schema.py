"""Structured settings shared by config composition, planning and future workers."""

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING


@dataclass
class NativeRequirement:
    stage_kind: str = MISSING
    run_id: str = MISSING
    stage_id: str = MISSING
    compatibility_digest: str = MISSING


@dataclass
class ModelConfig:
    _target_: str = MISSING
    source: str = MISSING
    revision: str | None = None
    context_length: int = MISSING
    supported_stages: list[str] = MISSING
    intent: str = "initialize"
    manifest_digest: str | None = None
    local_files_only: bool = False
    native: NativeRequirement | None = None


@dataclass
class DatasetConfig:
    _target_: str = MISSING
    dataset_path: str = MISSING
    revision: str | None = None
    hf_split: str = MISSING
    hf_subset: str | None = None
    hf_kwargs: dict[str, Any] = field(default_factory=dict)
    supported_stages: list[str] = MISSING


class ConfiguredAdapter:
    """Adapters declare their settings on the CPU and receive execution context on a worker."""

    settings_type: type

    def __init__(self, settings, context):
        self.settings = settings
        self.context = context


@dataclass
class SourceConfig:
    member: str = MISSING
    weight: float = MISSING
    stages: list[str] = MISSING
    split: list[str] = MISSING
    stage_ratios: list[float] | None = None
    split_ratios: list[float] | None = None
    max_tokens_per_sample: int | None = None
    dataset_path: str | None = None
    revision: str | None = None
    hf_split: str | None = None
    hf_subset: str | None = None
    hf_kwargs: dict[str, Any] = field(default_factory=dict)
    selector: dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplingConfig:
    unit: str = MISSING
    replacement: bool = MISSING


@dataclass
class MixtureConfig:
    members: dict[str, Any] = MISSING
    sources: list[SourceConfig] = MISSING
    seed: int = MISSING
    sampling: SamplingConfig = MISSING
    max_tokens_per_sample: int | None = None
    max_samples: int | None = None
    max_total_tokens: int | None = None


@dataclass
class ExternalArtifact:
    kind: str = MISSING
    manifest: str = MISSING
    digest: str = MISSING


@dataclass
class Resources:
    queue: str = MISSING
    nodes: int = MISSING
    roles: dict[str, int] = field(default_factory=dict)


@dataclass
class StageConfig:
    id: str = MISSING
    kind: str = MISSING
    inputs: dict[str, Any] = MISSING
    resources: Resources = MISSING
    outputs: list[str] | None = None


@dataclass
class FixtureText(StageConfig):
    text: str = MISSING


@dataclass
class Curation(StageConfig):
    workers: int = 1
    problem_aliases: dict[str, str] = field(default_factory=dict)
    artifact_model_config: dict[str, Any] | None = None


@dataclass
class Preparation(StageConfig):
    split: str = MISSING
    workers: int = 1
    artifact_model_config: dict[str, Any] | None = None


@dataclass
class Region:
    tokens: str = MISSING


@dataclass
class Noise(Region):
    scheme: str = MISSING
    alpha: float = MISSING
    reference_length: int | None = None
    exclude_special_tokens: list[str] = MISSING
    exclude_template_controls: bool = MISSING


@dataclass
class Tying(Region):
    loss: str = MISSING
    weight: float = MISSING


@dataclass
class Objective:
    num_views: int = MISSING
    supervision: Region = MISSING
    noise: Noise = MISSING
    tying: Tying = MISSING


@dataclass
class SFT(StageConfig):
    length_bucket_updates: int = 0
    convergence_every_steps: int = 0
    convergence_panel_size: int = 64
    convergence_tolerance_nats: float = 0.01
    gradient_ratio: float | None = None
    calibration_batches: int = 8
    tracking_project: str = "meftune2"
    wandb_enabled: bool = True
    head_chunk_rows: int = 128
    attention_backend: str = "flash_attention_3"
    artifact_model_config: dict[str, Any] | None = None
    objective: Objective = MISSING
    # Passed through to the pinned backend when the SFT worker is built.
    sft_config: dict[str, Any] = MISSING
    checkpoints: dict[str, Any] = MISSING
    recipe_ref: str | None = None


@dataclass
class RL(StageConfig):
    max_prompt_length: int = MISSING
    max_response_length: int = MISSING
    learner_context_length: int = MISSING
    rollout_context_length: int = MISSING


@dataclass
class Greedy:
    enabled: bool = MISSING
    draws_per_prompt: int = MISSING


@dataclass
class Sampled:
    enabled: bool = MISSING
    temperatures: list[float] = MISSING
    top_p: float = MISSING
    draws_per_prompt: int = MISSING
    pass_at_k: list[int] = MISSING


@dataclass
class Decoding:
    greedy: Greedy = MISSING
    sampled: Sampled = MISSING


@dataclass
class Inference(StageConfig):
    max_new_tokens: int = 16384
    seed: int = 17
    fewshot_seed: int = 1234
    shard_size: int = 64
    engine_python: str | None = None
    rank_timeout_seconds: int = 86400
    max_num_seqs: int = 32
    gpu_memory_utilization: float = 0.85
    max_model_len: int | None = None
    attention_backend: str = "auto"
    dtype: str = "auto"
    use_cpu: bool = False
    decoding: Decoding = MISSING


@dataclass
class Tracking:
    project: str = MISSING
    enabled: bool = True
    name_prefix: str = ""
    name_suffixes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    evaluation_training_workspaces: list[str] = field(default_factory=list)

    def labels(self):
        return {key: getattr(self, key) for key in ("name_prefix", "name_suffixes", "tags") if getattr(self, key)}


@dataclass
class EC2Profile:
    instance_type: str = MISSING
    gpu_model: str = MISSING
    sft_attention: str = MISSING
    effective_batch_examples: int = MISSING
    inference_attention: str | None = None
    inference_dtype: str = "auto"


@dataclass
class Deployment:
    backend: str = "local"
    ec2: EC2Profile | None = None
    shared_root: str = "/fsx"
    image_release: str | None = None
    gpus_per_node: int = 8
    poll_seconds: float = 5.0
    spot_queue_url: str | None = None
    warning_grace_seconds: int = 75
    node_failure_retries: int = 3


@dataclass
class ExperimentConfig:
    run_root: str = MISSING
    artifact_root: str | None = None
    tracking: Tracking = MISSING
    deployment: Deployment = field(default_factory=Deployment)
    model: ModelConfig | None = None
    panel: DatasetConfig | None = None
    models: dict[str, ModelConfig] = field(default_factory=dict)
    datasets: dict[str, DatasetConfig] = field(default_factory=dict)
    mixtures: dict[str, MixtureConfig] = field(default_factory=dict)
    artifacts: dict[str, ExternalArtifact] = field(default_factory=dict)
    stages: list[StageConfig] = MISSING
