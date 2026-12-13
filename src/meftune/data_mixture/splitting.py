"""Deterministic group routing and capacity-aware largest-remainder allocation."""

import heapq
from fractions import Fraction

from meftune.artifacts.store import digest, encoded


def rank(seed, namespace, identity):
    return digest(encoded([seed, namespace, identity]))


def quotas(total, weights):
    """Hamilton allocation, breaking equal remainders by configuration order."""
    if not weights:
        return []
    ratios = [Fraction(str(w)) for w in weights]
    scale = sum(ratios)
    exact = [total * w / scale for w in ratios]
    result = [int(x) for x in exact]
    order = sorted(range(len(result)), key=lambda i: result[i] - exact[i])
    for i in order[: total - sum(result)]:
        result[i] += 1
    return result


def bounded_quotas(total, weights, capacities):
    assigned = [0] * len(weights)
    missing = min(total, sum(capacities))
    while missing:
        active = [i for i, cap in enumerate(capacities) if cap > assigned[i]]
        for i, count in zip(active, quotas(missing, [weights[i] for i in active]), strict=True):
            add = min(count, capacities[i] - assigned[i])
            assigned[i] += add
            missing -= add
    return assigned


def partition(keys, labels, ratios, seed, namespace):
    ordered = sorted(keys, key=lambda k: rank(seed, namespace, k))
    cursor = 0
    for label, count in zip(labels, quotas(len(ordered), ratios or [1]), strict=True):
        yield label, ordered[cursor : cursor + count]
        cursor += count


def group_destinations(groups, source, seed):
    """Draw stages first and use a separate permutation for splits within each stage."""
    assigned = {}
    for stage, group_ids in partition(groups, source.stages, source.stage_ratios, seed, "stage"):
        for split, ids in partition(group_ids, source.split, source.split_ratios, seed, ["split", stage]):
            assigned.update(dict.fromkeys(ids, (stage, split)))
    return assigned


def interleave(counts, weights):
    """Smoothly interleave the allotted slots so an early token cap still samples across sources."""
    heap = [(0.5 / weights[i], i, 0) for i, n in enumerate(counts) if n]
    heapq.heapify(heap)
    while heap:
        _, i, used = heapq.heappop(heap)
        yield i
        used += 1
        if used < counts[i]:
            heapq.heappush(heap, ((used + 0.5) / weights[i], i, used))


def select(mixture, pools, on_exclude):
    """Yield source and row, spilling exhausted quotas until a global budget is reached."""
    weights = [source.weight for source in mixture.sources]
    capacities = [sum(map(len, pool.values())) for pool in pools]
    goal = mixture.max_samples if mixture.max_samples is not None else sum(capacities)
    budget = mixture.max_total_tokens
    selected = 0
    while selected < goal and any(capacities):
        source_counts = bounded_quotas(goal - selected, weights, capacities)
        plans = []
        for i, (source, pool) in enumerate(zip(mixture.sources, pools, strict=True)):
            stage_counts = bounded_quotas(
                source_counts[i],
                source.stage_ratios or [1],
                [sum(len(pool[stage, split]) for split in source.split) for stage in source.stages],
            )
            counts = []
            for stage, count in zip(source.stages, stage_counts, strict=True):
                counts.extend(
                    bounded_quotas(
                        count, source.split_ratios or [1], [len(pool[stage, split]) for split in source.split]
                    )
                )
            destinations = [(s, p) for s in source.stages for p in source.split]
            ratios = [a * b for a in source.stage_ratios or [1] for b in source.split_ratios or [1]]
            plans.append((destinations, interleave(counts, ratios)))
        for i in interleave(source_counts, weights):
            destinations, slots = plans[i]
            destination = destinations[next(slots)]
            pool = pools[i][destination]
            while pool:
                row = pool.pop()
                capacities[i] -= 1
                if budget is not None and row.tokens > budget:
                    on_exclude(i, row, destination, "total_token_cap")
                    continue
                if budget is not None:
                    budget -= row.tokens
                selected += 1
                yield i, row, destination
                break
