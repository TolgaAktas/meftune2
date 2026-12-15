"""Build W&B display metadata independently of run IDs, groups and artifact paths."""

import re


def run_labels(options, role, *, model="", details=(), tags=(), role_label=None):
    model = model.rstrip("/").rsplit("/", 1)[-1]
    parts = (
        options.get("name_prefix", ""), model, *details, *options.get("name_suffixes", ()),
        role_label or role.replace("-", " ").title(),
    )
    generated = [f"role:{role}", *tags]
    if model:
        generated.append("model:" + model.lower())
    tags = dict.fromkeys(t.strip() for t in [*options.get("tags", ()), *generated] if t.strip())
    return {"name": " | ".join(p.strip() for p in parts if p.strip()), "tags": list(tags)}


def objective_labels(settings):
    if settings.get("recipe_ref"):
        return ["SFT from recipe"], ["method:recipe"]
    obj = settings.get("objective", {})
    if not obj:
        return ["SFT"], []
    noise, tie = obj["noise"], obj["tying"]
    ratio = settings.get("gradient_ratio")
    active_noise = noise["scheme"] != "none" and noise["alpha"] > 0
    tied = obj["num_views"] == 2 and tie["loss"] != "none" and (tie["weight"] if ratio is None else ratio) > 0
    if tied:
        method = "MEFTune"
    elif obj["num_views"] == 2:
        method = "Two-view CE"
    elif active_noise:
        method = "NEFTune" if noise["scheme"] == "neftune" else "Noisy SFT"
    else:
        method = "Plain SFT"
    details = [method]
    tags = ["method:" + method.lower().replace(" ", "-")]
    if active_noise:
        details.append(f"{noise['scheme']} α={noise['alpha']:g}")
        tags.append("noise:" + noise["scheme"])
    if tied:
        strength = f"r={ratio:g}" if ratio is not None else f"λ={tie['weight']:.6g}"
        details.append(f"{tie['loss']} {strength}")
        tags.append("tie:" + tie["loss"])
    return details, tags


def experiment_labels(options, role, stages, *, model="", deployment=None, stage_id="", attempt=""):
    details, tags = [], []
    for stage in stages:
        kind = stage["kind"]
        tags.append("stage:" + kind)
        if kind == "sft":
            parts, labels = objective_labels(stage.get("settings", {}))
            details.extend(parts)
            tags.extend(labels)
        elif kind == "rl":
            details.append("RLVR")
    if not details:
        details.extend(dict.fromkeys(s["kind"].replace("_", " ") for s in stages))
    hardware = (deployment or {}).get("ec2") or {}
    if hardware:
        tags.append("gpu:" + hardware["gpu_model"].lower())
        if any(s["kind"] == "sft" for s in stages):
            details.append(f"B{hardware['effective_batch_examples']}")
    role_label = None
    if role == "sft":
        role_label = "Training" if stage_id in ("", "fit") else f"Training ({stage_id})"
        generation = re.search(r"-r([1-9]\d*)$", attempt)
        if generation:
            role_label += f" (restart {generation[1]})"
    return run_labels(options, role, model=model, details=details, tags=tags, role_label=role_label)


def pipeline_labels(plan):
    bindings = plan.get("bindings", {})
    sources = []
    for stage in plan["stages"]:
        for port in ("model", "models"):
            value = stage.get("inputs", {}).get(port, [])
            for uri in value if isinstance(value, list) else [value]:
                binding = bindings.get(uri.removeprefix("config://"), {})
                source = binding.get("settings", {}).get("source")
                if binding.get("kind") == "model" and source and source not in sources:
                    sources.append(source)
    source = sources[0] if len(sources) == 1 else ""
    return experiment_labels(plan["tracking"], "pipeline", plan["stages"], model=source,
                             deployment=plan.get("deployment"))
