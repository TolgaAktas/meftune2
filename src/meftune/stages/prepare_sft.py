"""Prepare independent documents on CPU. The fit stage chooses CE scope and batching."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from meftune.artifacts.store import digest, encoded, write_json
from meftune.orchestration.contracts import StageResult
from meftune.stages.curate import renderer_for


def tokenize(row, renderer, template):
    messages = [
        {k: v for k, v in message.items() if v is not None}
        for message in row["messages"]
    ]
    rendered = renderer.render(messages)
    ids = rendered.input_ids
    if (
        row["rendered_token_count"] is not None
        and len(ids) != row["rendered_token_count"]
    ):
        raise ValueError(f"Curated token count changed for {row['sample_id']}")
    # Upstream's training template supplies actual generation boundaries, including turn terminators.
    masked = renderer.tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        chat_template=template,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    # A training-only template can render an older reasoning turn differently. Such a row
    # can still train with all-token CE. Never transfer its mask across different token IDs.
    assistant_mask = (
        list(map(bool, masked["assistant_masks"]))
        if ids == masked["input_ids"]
        else None
    )
    prompt = renderer.tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    first_completion = next(
        (
            i
            for i, (left, right) in enumerate(zip(ids, prompt, strict=False))
            if left != right
        ),
        min(len(ids), len(prompt)),
    )
    return {
        "sample_id": row["sample_id"],
        "problem_id": row["problem_id"],
        "source_id": row["source_id"],
        "input_ids": ids,
        "length": len(ids),
        "assistant_masks": assistant_mask,
        "completion_start": first_completion,
        "spans": [asdict(s) for s in rendered.spans],
        "labels": row.get("labels"),
    }


def prepared_schema():
    import pyarrow as pa

    return pa.schema(
        [
            ("sample_id", pa.string()),
            ("problem_id", pa.string()),
            ("source_id", pa.string()),
            ("input_ids", pa.list_(pa.int32())),
            ("length", pa.int32()),
            ("assistant_masks", pa.list_(pa.bool_())),
            ("completion_start", pa.int32()),
            (
                "spans",
                pa.list_(
                    pa.struct(
                        [
                            ("start", pa.int32()),
                            ("end", pa.int32()),
                            ("role", pa.string()),
                            ("section", pa.string()),
                        ]
                    )
                ),
            ),
            ("labels", pa.list_(pa.int32())),
        ]
    )


def _init_tokenizer(context, inputs, template):
    global _tokenize_document
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    renderer, _ = renderer_for(context, inputs)
    _tokenize_document = partial(tokenize, renderer=renderer, template=template)


def _worker_document(row):
    return _tokenize_document(row)


@contextmanager
def _document_mapper(workers, context, inputs, renderer, template):
    if workers == 1:
        process_row = partial(tokenize, renderer=renderer, template=template)
        yield partial(map, process_row)
        return
    # Transformers caches a mutable Jinja assistant-span tracker per process.
    # Concurrent renders in the same process can raise or mix boundaries across rows.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_tokenizer,
        initargs=(context, inputs, template),
    ) as pool:
        yield partial(pool.map, _worker_document)


class PrepareSFT:
    def run(self, context, inputs):
        import fcntl

        import pyarrow as pa
        import pyarrow.parquet as pq
        from trl.chat_template_utils import get_training_chat_template

        (ref,) = inputs.artifacts["data"]
        (source,) = Path(ref.local_path).glob("*.parquet")
        renderer, lineage = renderer_for(context, inputs)
        template = get_training_chat_template(
            renderer.tokenizer, require_prefix_preservation=False
        )
        from importlib.metadata import version

        key = digest(
            encoded(
                [
                    ref.digest,
                    lineage,
                    template,
                    version("trl"),
                    version("transformers"),
                    digest(Path(__file__).read_bytes()),
                ]
            )
        )
        workspace = Path(context.workspace)
        cache = Path(getattr(context, "allocation_attempt", None) or workspace).parents[3] / ".cache" / "prepared_sft"
        cache.mkdir(parents=True, exist_ok=True)
        cached = cache / key
        schema = prepared_schema()
        workers = context.stage.workers
        if workers < 1:
            raise ValueError("prepare_sft.workers must be positive")
        with (cache / (key + ".lock")).open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not cached.exists():
                with TemporaryDirectory(dir=cache) as tmp:
                    pending = Path(tmp) / "prepared"
                    pending.mkdir()
                    rows = 0
                    with (
                        _document_mapper(workers, context, inputs, renderer, template) as documents,
                        pq.ParquetWriter(
                            pending / "documents.parquet", schema, compression="zstd"
                        ) as writer,
                    ):
                        for batch in pq.ParquetFile(source).iter_batches(
                            batch_size=max(8, workers * 2)
                        ):
                            items = list(documents(batch.to_pylist()))
                            writer.write_table(
                                pa.Table.from_pylist(items, schema=schema)
                            )
                            rows += len(items)
                    if not rows:
                        raise ValueError("Empty SFT split")
                    write_json(
                        pending / "preparation.json",
                        {
                            "rows": rows,
                            "data_digest": ref.digest,
                            "tokenizer": lineage,
                            "cache_key": key,
                        },
                    )
                    pending.rename(cached)
        out = workspace / "prepared"
        out.mkdir()
        for item in cached.iterdir():
            os.link(item, out / item.name)
        rows = pq.ParquetFile(out / "documents.parquet").metadata.num_rows
        return StageResult({context.stage.split: "prepared"}, {"examples": rows})
