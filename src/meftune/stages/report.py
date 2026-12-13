"""Paired seed/problem contrasts, expressed in percentage points."""

from collections import defaultdict

import numpy as np


def paired_report(
    rows, candidate, baselines, *, seed=17, replicates=10000, margin_pp=None
):
    cells = defaultdict(dict)
    for r in rows:
        key = (r["seed"], r["problem_id"])
        arm = r["arm"]
        if key in cells[arm]:
            raise ValueError(
                "Duplicate seed/group outcome; select one endpoint, profile and checkpoint per arm"
            )
        cells[arm][key] = r["accuracy"]
    gold = cells[candidate]
    if (
        not gold
        or not baselines
        or candidate in baselines
        or len(set(baselines)) != len(baselines)
    ):
        raise ValueError("Expected one candidate and distinct baselines")
    seeds = sorted({s for s, _ in gold})
    groups = sorted({g for _, g in gold})
    if len(gold) != len(seeds) * len(groups):
        raise ValueError("Incomplete seed-by-problem panel")
    out = []
    for ref in baselines:
        if cells[ref].keys() != gold.keys():
            raise ValueError("Missing paired outcome")
        d = 100 * np.array(
            [[gold[s, g] - cells[ref][s, g] for g in groups] for s in seeds]
        )
        if not np.isfinite(d).all():
            raise ValueError("Expected finite paired outcomes")
        rng = np.random.default_rng(seed)
        draws = np.empty(replicates)
        for i in range(replicates):
            si = rng.integers(len(seeds), size=len(seeds))
            gi = rng.integers(len(groups), size=len(groups))
            draws[i] = d[np.ix_(si, gi)].mean()
        mean = float(d.mean())
        lo, hi = np.quantile(draws, [0.025, 0.975]).tolist()
        lower = float(np.quantile(draws, 0.05))
        out.append(
            {
                "baseline": ref,
                "difference_pp": mean,
                "ci95_pp": [lo, hi],
                "lower_one_sided95_pp": lower,
                "noninferior": None if margin_pp is None else lower > -margin_pp,
                "seed_effects_pp": dict(
                    zip(seeds, d.mean(axis=1).tolist(), strict=True)
                ),
                "p_one_sided": float(
                    (1 + (draws - mean >= mean).sum()) / (replicates + 1)
                ),
            }
        )
    order = sorted(range(len(out)), key=lambda i: out[i]["p_one_sided"])
    last = 0.0
    for rank, i in enumerate(order):
        last = max(last, min(1.0, (len(out) - rank) * out[i]["p_one_sided"]))
        out[i]["p_holm"] = last
    return {
        "candidate": candidate,
        "seeds": len(seeds),
        "problems": len(groups),
        "replicates": replicates,
        "bootstrap_seed": seed,
        "margin_pp": margin_pp,
        "comparisons": out,
    }


def joined_scores(cohorts, endpoint, profile):
    import json
    from pathlib import Path

    if not endpoint:
        raise ValueError("--endpoint must select one source for the contrast")
    rows = []
    for arm, seed, path, checkpoint in cohorts:
        with Path(path).open() as stream:
            found = False
            for line in stream:
                item = json.loads(line)
                if (
                    item["source_id"],
                    item["checkpoint_id"],
                    item["decoding_profile"],
                ) != (endpoint, checkpoint, profile):
                    continue
                if item["status"] == "invalid_reference":
                    continue
                found = True
                rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "problem_id": item["problem_id"],
                        "accuracy": item["metrics"]["accuracy"],
                    }
                )
            if not found:
                raise ValueError(f"No eligible scores for {arm}/{seed}/{checkpoint}")
    return rows
