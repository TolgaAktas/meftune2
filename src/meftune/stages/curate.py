"""CPU curation stage. Publish named Parquets only after the winning attempt seals."""

from pathlib import Path

from hydra.utils import get_class

from meftune.artifacts.models import ResolvedModel
from meftune.configuration.compose import adapter, mixture
from meftune.configuration.schema import DatasetConfig, ModelConfig
from meftune.data_mixture.mixture import curate
from meftune.orchestration.contracts import StageResult


def renderer_for(context, inputs):
    if bindings := inputs.bindings.get("model"):
        cfg = adapter(bindings[0]["settings"], ModelConfig, "model")
        model = get_class(cfg._target_)(cfg, context)
        cache = Path(getattr(context, "allocation_attempt", None) or context.workspace).parents[3] / ".cache/models"
        snapshot = model.resolve(cache, tokenizer_only=True)
    elif artifacts := inputs.artifacts.get("model"):
        ref = artifacts[0]
        if not context.stage.artifact_model_config:
            raise ValueError("curate.artifact_model_config must identify the adapter for a model artifact")
        cfg = adapter(context.stage.artifact_model_config, ModelConfig, "artifact_model_config")
        model = get_class(cfg._target_)(cfg, context)
        snapshot = ResolvedModel(
            Path(ref.local_path), ref.manifest, None, ref.digest, "initialize", "tokenizer", None
        )
    else:
        return None, None
    return model.renderer(snapshot), {
        "adapter": cfg._target_,
        "source": snapshot.source,
        "revision": snapshot.revision,
        "digest": snapshot.digest,
    }


class Curate:
    def run(self, context, inputs):
        renderer, tokenizer = renderer_for(context, inputs)
        uris = context.stage.inputs["mixtures"]
        names = [
            uri.removeprefix("config://mixtures.") for uri in (uris if isinstance(uris, list) else [uris])
        ]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate mixture binding")
        mixes = {
            name: mixture(binding["settings"], name)
            for name, binding in zip(names, inputs.bindings["mixtures"], strict=True)
        }
        reserved = set()
        for binding in inputs.bindings.get("holdouts", []):
            cfg = adapter(binding["settings"], DatasetConfig, "holdouts")
            data = get_class(cfg._target_)(cfg, context)
            reserved.update(data.normalize(row).problem_id for row in data.load_source())
        workspace = Path(context.workspace)
        files, report = curate(
            mixes,
            workspace / "curated",
            renderer=renderer,
            tokenizer=tokenizer,
            holdouts=reserved,
            workers=context.stage.workers,
            context=context,
            problem_aliases=context.stage.problem_aliases,
        )
        for name in context.required_outputs:
            if name in files and report["destinations"][name]["rows"] == 0:
                raise ValueError(f"Required curated split {name} is empty")
        outputs = {name: path.parent.relative_to(workspace).as_posix() for name, path in files.items()}
        outputs["report"] = "curated/report"
        public = {name + ".parquet": (name, path.name) for name, path in files.items()}
        public.update({f: ("report", f) for f in ("curation.json", "exclusions.jsonl")})
        return StageResult(
            outputs, {name: details["rows"] for name, details in report["destinations"].items()}, public
        )
