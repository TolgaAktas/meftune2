"""Display metadata for the experiment register, derived from the recorded fit."""
import math

from meftune.orchestration.run_labels import objective_labels


def training_arm(model, objective, tie_weight, global_batch):
    """Use the applied weight for fits that calibrated lambda at startup."""
    model = model.rsplit("/", 1)[-1]
    objective = {**objective, "tying": {**objective["tying"], "weight": tie_weight}}
    parts, _ = objective_labels({"objective": objective})
    method = parts[0]
    noise, tie = objective["noise"], objective["tying"]
    views = objective["num_views"]
    details = []
    if method == "MEFTune":
        loss = {"centered_logit_l2": "centered logit L2", "raw_logit_l2": "raw logit L2",
                "jsd": "JSD", "centered_cosine": "centered cosine"}.get(tie["loss"], tie["loss"])
        method += " " + loss
    if noise["scheme"] != "none" and noise["alpha"] > 0:
        scheme = "" if noise["scheme"] == "neftune" else noise["scheme"] + " "
        details.append(f"{scheme}α={noise['alpha']:g}")
    else:
        details.append("clean CE")
    if tie_weight and parts[0] == "MEFTune":
        details.append(f"λ={tie_weight:.6g}")
    view_label = "view" if views == 1 else "views"
    return f"{method} ({', '.join(details)})\n{model}, {views} {view_label}, batch {global_batch}"


def final_training_entropy(metric, final_step):
    """Read the trainer's token-weighted last interval; reject a stale observation."""
    if metric["step"] != final_step or metric["ce_tokens"] <= 0:
        raise ValueError("The entropy interval must end at the fit's final step and include supervised tokens")
    value = metric["entropy_nats"]
    if not math.isfinite(value) or not math.isclose(value, metric["entropy_sum"] / metric["ce_tokens"]):
        raise ValueError("Training entropy differs from the recorded sum per supervised token")
    return value
