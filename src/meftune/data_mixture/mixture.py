"""Curate all mixtures in one stage so a problem cannot cross a stage or split boundary."""

import hashlib
import json
import tempfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from itertools import islice
from pathlib import Path

from hydra.utils import get_class

from meftune.artifacts.store import digest, encoded, write_json
from meftune.configuration.schema import SourceConfig
from meftune.data_mixture.base import DatasetAdapter
from meftune.data_mixture.schema import ExcludedRecord, SourceRecord
from meftune.data_mixture.splitting import group_destinations, quotas, rank, select
from meftune.orchestration.plan import public_settings

Destination = tuple[str, str]


@dataclass(slots=True)
class Candidate:
    sample_id: str
    problem_id: str
    uuid: str
    offset: int
    size: int
    lengths: dict[str, int | None]
    traces: dict[str, str]
    tokens: int | None = None

    def read(self, spool):
        spool.seek(self.offset)
        return json.loads(zlib.decompress(spool.read(self.size)))


@dataclass
class SourcePool:
    name: str
    config: SourceConfig
    adapter: DatasetAdapter
    stats: dict
    destinations: dict[Destination, list[Candidate]]
    exclusion_log: object

    def exclude(self, uuid, reason, group=None, destination=None, tokens=None):
        self.stats["excluded"][reason] += 1
        event = {
            "source_id": self.name,
            "uuid": uuid,
            "problem_id": group,
            "destination": destination,
            "reason": reason,
            "rendered_token_count": tokens,
        }
        self.exclusion_log.write(encoded(event) + b"\n")


def make_source(mix, name, source, context, log):
    base = mix.members[source.member]
    overrides = {
        f: getattr(source, f)
        for f in ("dataset_path", "hf_split", "hf_subset", "revision")
        if getattr(source, f) is not None
    }
    if source.dataset_path and source.dataset_path != base.dataset_path:
        overrides["revision"] = source.revision
    settings = replace(base, **overrides, hf_kwargs={**base.hf_kwargs, **source.hf_kwargs})
    adapter = get_class(settings._target_)(settings, context)
    stats = {
        "settings": public_settings(asdict(settings)),
        "weight": source.weight,
        "max_tokens_per_sample": source.max_tokens_per_sample or mix.max_tokens_per_sample,
        "input_rows": 0,
        "excluded": Counter(),
        "selected": 0,
        "destinations": {},
    }
    return SourcePool(name, source, adapter, stats, defaultdict(list), log)


def process_row(raw, source, renderer):
    try:
        if any(raw.get(k) != v for k, v in source.config.selector.items()):
            raise ExcludedRecord(raw.get("uuid"), "selector")
        row = source.adapter.normalize(raw)
        projections, lengths, rejected = {}, {}, []
        for stage in source.config.stages:
            training = stage == "sft"
            prompt = source.adapter.render_inputs(row, training=training)
            count = renderer.count_tokens(prompt, generation=not training) if renderer else None
            cap = source.stats["max_tokens_per_sample"]
            if cap is not None and count > cap:
                rejected.append((stage, count))
            else:
                projections[stage], lengths[stage] = prompt, count
        return row, projections, lengths, rejected
    except ExcludedRecord as exc:
        return exc


def scan_source(source, spool, held, aliases, pool, workers, renderer):
    """Keep large text on disk; parsing/verifier calls with signal timeouts stay on the worker main thread."""
    groups = defaultdict(list)
    rows = iter(source.adapter.load_source())
    process = partial(process_row, source=source, renderer=renderer)
    seen = {}
    while batch := list(islice(rows, max(16, workers * 4))):
        for result in pool.map(process, batch) if pool else map(process, batch):
            source.stats["input_rows"] += 1
            if isinstance(result, ExcludedRecord):
                source.exclude(result.uuid, result.reason)
                continue
            row, projections, lengths, rejected = result
            group = aliases.get(row.problem_id, row.problem_id)
            uid = row.source.uuid
            if group in held:
                source.exclude(uid, "benchmark_overlap", group)
                continue
            for stage, count in rejected:
                source.exclude(uid, "over_token_limit", group, stage, count)
            for stage in ("rl", "evaluate"):
                if stage in lengths and not source.adapter.reference_valid(row.verifier):
                    source.exclude(uid, "invalid_reference", group, stage)
                    del lengths[stage]
            if not lengths:
                continue
            payload = encoded(
                {
                    "problem": row.problem,
                    "source": asdict(row.source),
                    "verifier_json": encoded(row.verifier).decode(),
                    "views": projections,
                }
            )
            fingerprint = digest(payload)
            if row.sample_id in seen:
                if seen[row.sample_id] != fingerprint:
                    raise ValueError(f"Conflicting records for sample {row.sample_id} in {source.name}")
                source.exclude(uid, "duplicate_sample", group)
                continue
            seen[row.sample_id] = fingerprint
            blob = zlib.compress(payload, level=1)
            pos = spool.tell()
            spool.write(blob)
            traces = {stage: digest(encoded(projections[stage])) for stage in lengths}
            groups[group].append(Candidate(row.sample_id, group, uid, pos, len(blob), lengths, traces))
    return groups


def route_source(source, groups, owners, seed):
    # A multi-trace group may contain a trace that is too long for only one of the requested stages.
    cfg = source.config
    feasible = defaultdict(list)
    ratios = dict(zip(cfg.stages, cfg.stage_ratios or [1], strict=True))
    for group, candidates in groups.items():
        stages = tuple(s for s in cfg.stages if any(s in r.lengths for r in candidates))
        feasible[stages].append(group)
    for stages, ids in feasible.items():
        choices = replace(cfg, stages=list(stages), stage_ratios=[ratios[s] for s in stages])
        for group, dest in group_destinations(ids, choices, seed).items():
            # Break ties within the same precedence class by frozen source order.
            priority = (dest[1] != "test", dest[1] == "train")
            if group not in owners or priority < owners[group][0]:
                owners[group] = priority, dest
            for row in groups[group]:
                if dest[0] in row.lengths:
                    row.tokens = row.lengths[dest[0]]
                    source.destinations[dest].append(row)
                else:
                    source.exclude(row.uuid, "group_stage_ineligible", group, dest)


def resolve_conflicts(source, owners, seen_ids, seen_traces, spool, seed):
    for dest, rows in source.destinations.items():
        eligible = []
        for row in sorted(rows, key=lambda r: r.sample_id):
            trace = (row.problem_id, dest, row.traces[dest[0]])
            if owners[row.problem_id][1] != dest:
                source.exclude(row.uuid, "destination_overlap", row.problem_id, dest)
            elif row.sample_id in seen_ids:
                source.exclude(row.uuid, "duplicate_sample", row.problem_id, dest)
            elif trace in seen_traces:
                source.exclude(row.uuid, "duplicate_trace", row.problem_id, dest)
            elif (
                dest[0] == "sft"
                and dest[1] != "train"
                and source.adapter.grading_spec
                and not source.adapter.reference_valid(json.loads(row.read(spool)["verifier_json"]))
            ):
                source.exclude(row.uuid, "invalid_reference", row.problem_id, dest)
            else:
                seen_ids.add(row.sample_id)
                seen_traces.add(trace)
                eligible.append(row)
        source.destinations[dest] = sorted(
            eligible, key=lambda r: rank(seed, "sample", r.sample_id), reverse=True
        )


def parquet_schema():
    import pyarrow as pa

    string = pa.string()
    return pa.schema(
        [
            *(
                (k, string)
                for k in (
                    "sample_id",
                    "problem_id",
                    "problem",
                    "source_id",
                    "mixture",
                    "member",
                    "stage",
                    "split",
                )
            ),
            ("source", pa.struct([(f.name, string) for f in fields(SourceRecord)])),
            (
                "messages",
                pa.list_(pa.struct([(k, string) for k in ("role", "content", "reasoning_content")])),
            ),
            ("prompt", string),
            ("verifier_json", string),
            ("rendered_token_count", pa.int64()),
        ]
    )


class SplitWriter:
    def __init__(self, output, dest, stack, measured):
        import pyarrow.parquet as pq

        stage, split = dest
        self.path = output / stage / split / (split + ".parquet")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = parquet_schema()
        self.writer = stack.enter_context(pq.ParquetWriter(self.path, self.schema, compression="zstd"))
        self.buffer = []
        self.groups = set()
        self.membership = hashlib.sha256()
        self.rows = 0
        self.tokens = 0 if measured else None

    def flush(self):
        import pyarrow as pa

        if self.buffer:
            self.writer.write_table(pa.Table.from_pylist(self.buffer, schema=self.schema))
            self.buffer.clear()

    def append(self, mixture, source, row, dest, spool):
        stage, split = dest
        payload = row.read(spool)
        view = payload.pop("views")[stage]
        self.buffer.append(
            {
                **payload,
                "sample_id": row.sample_id,
                "problem_id": row.problem_id,
                "source_id": source.name,
                "mixture": mixture,
                "member": source.config.member,
                "stage": stage,
                "split": split,
                "messages": view if isinstance(view, list) else None,
                "prompt": view if isinstance(view, str) else None,
                "rendered_token_count": row.tokens,
            }
        )
        if len(self.buffer) >= 64:
            self.flush()
        self.membership.update(encoded([source.name, row.sample_id, row.problem_id]) + b"\n")
        self.groups.add(row.problem_id)
        self.rows += 1
        source.stats["selected"] += 1
        stat = source.stats["destinations"].setdefault(
            "/".join(dest), {"rows": 0, "tokens": 0 if self.tokens is not None else None}
        )
        stat["rows"] += 1
        if self.tokens is not None:
            stat["tokens"] += row.tokens
            self.tokens += row.tokens

    def summary(self):
        return {
            "rows": self.rows,
            "tokens": self.tokens,
            "groups": len(self.groups),
            "membership_sha256": self.membership.hexdigest(),
        }


def write_mixture(name, mix, sources, writers, spool):
    pools = [s.destinations for s in sources]
    capacities = [sum(map(len, pool.values())) for pool in pools]
    goal = mix.max_samples if mix.max_samples is not None else sum(capacities)
    targets = quotas(goal, [s.weight for s in mix.sources])
    for source, target, available in zip(sources, targets, capacities, strict=True):
        source.stats.update(requested=target, available=available)

    def exclude(i, row, dest, reason):
        sources[i].exclude(row.uuid, reason, row.problem_id, dest, row.tokens)

    for i, row, dest in select(mix, pools, exclude):
        writers[dest].append(name, sources[i], row, dest, spool)
    for i, pool in enumerate(pools):
        for dest, left in pool.items():
            for row in left:
                exclude(i, row, dest, "sample_cap")
        stats = sources[i].stats
        stats["shortfall"] = max(0, stats["requested"] - stats["selected"])


def curate(
    mixtures,
    output: Path,
    *,
    renderer=None,
    tokenizer=None,
    holdouts=(),
    workers=1,
    context=None,
    problem_aliases=None,
):
    if workers < 1:
        raise ValueError("workers must be positive")
    aliases = problem_aliases or {}
    if set(aliases) & set(aliases.values()):
        raise ValueError("problem_aliases must point directly to canonical IDs")
    held = {aliases.get(k, k) for k in holdouts}
    report = {
        "schema_version": 1,
        "tokenizer": tokenizer,
        "sources": {},
        "mixtures": {},
        "holdout_groups": len(held),
        "problem_aliases": aliases,
    }
    report_dir = output / "report"
    report_dir.mkdir(parents=True)
    owners, writers = {}, {}
    sources = defaultdict(list)
    with ExitStack() as stack:
        spool = stack.enter_context(tempfile.TemporaryFile(dir=output))
        log = stack.enter_context((report_dir / "exclusions.jsonl").open("wb"))
        pool = stack.enter_context(ThreadPoolExecutor(workers)) if workers > 1 else None
        for name, mix in mixtures.items():
            report["mixtures"][name] = {
                "seed": mix.seed,
                "max_samples": mix.max_samples,
                "max_total_tokens": mix.max_total_tokens,
                "config_digest": digest(encoded(public_settings(asdict(mix)))),
            }
            for i, cfg in enumerate(mix.sources):
                source = make_source(mix, f"{name}/{i}/{cfg.member}", cfg, context, log)
                if renderer is None and (source.stats["max_tokens_per_sample"] or mix.max_total_tokens):
                    raise ValueError("Token budgets require a model renderer")
                sources[name].append(source)
                report["sources"][source.name] = source.stats
                groups = scan_source(source, spool, held, aliases, pool, workers, renderer)
                route_source(source, groups, owners, mix.seed)
                for dest in ((s, p) for s in cfg.stages for p in cfg.split):
                    if dest not in writers:
                        writers[dest] = SplitWriter(output, dest, stack, renderer is not None)
        spool.flush()
        seen_ids, seen_traces = set(), set()
        for name, mix in mixtures.items():
            for source in sources[name]:
                resolve_conflicts(source, owners, seen_ids, seen_traces, spool, mix.seed)
            write_mixture(name, mix, sources[name], writers, spool)
        for writer in writers.values():
            writer.flush()
            (writer.path.parent / "sources.json").write_bytes(
                encoded({k: v["settings"] for k, v in report["sources"].items()})
            )
        report["destinations"] = {"/".join(dest): writer.summary() for dest, writer in writers.items()}
    write_json(report_dir / "curation.json", report)
    return {"/".join(dest): writer.path for dest, writer in writers.items()}, report
