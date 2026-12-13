"""Publish the registered ordered memberships as ordinary typed SFT inputs, without re-sampling."""

import json
import sqlite3
import zlib
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from meftune.artifacts.manifest import capture_outputs, load_ref
from meftune.artifacts.publisher import StagePublisher
from meftune.artifacts.store import digest, encoded, measure, open_store, write_json
from meftune.configuration.compose import compose_experiment
from meftune.data_mixture.mixture import parquet_schema
from meftune.data_mixture.nemotron_sft_math_v4 import NemotronSFTMath
from meftune.orchestration.contracts import StageResult

HERE = Path(__file__).resolve().parent


def publish(source, store_root, membership, split):
    manifest = json.loads((HERE / "memberships/manifest.json").read_bytes())
    spec = manifest["splits"][membership]
    vp = HERE / "memberships" / (membership + ".parquet")
    if digest(vp.read_bytes()) != spec["sha256"]:
        raise ValueError("Roster digest mismatch")
    key = "registered/4b/" + spec["sha256"]
    store = open_store(store_root)
    pub = StagePublisher(store, key)
    pub.begin(spec["sha256"])
    committed = pub.recover(spec["sha256"])
    if committed:
        return load_ref(committed)[1]["outputs"]["data"]
    settings = compose_experiment("sft_only").mixtures["sft"].members["nemotron"]
    data = NemotronSFTMath(settings, None)
    membership_rows = pq.read_table(vp).to_pylist()
    wanted = {r["row_index"]: r for r in membership_rows}
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        out = work / "data"
        out.mkdir()
        db = sqlite3.connect(work / "rows.db")
        db.execute(
            "create table example(idx integer primary key,payload blob not null)"
        )
        index = 0
        for batch in pq.ParquetFile(source).iter_batches(batch_size=128):
            local = [i for i in range(batch.num_rows) if index + i in wanted]
            for pos, raw in zip(
                local,
                batch.take(pa.array(local, type=pa.int64())).to_pylist(),
                strict=True,
            ):
                roster = wanted[index + pos]
                record = data.normalize(raw)
                if (
                    record.source.uuid != roster["uuid"]
                    or raw["rendered_token_count"] != roster["tokens"]
                ):
                    raise ValueError(
                        "Registered example no longer matches length inventory"
                    )
                row = {
                    "sample_id": record.sample_id,
                    "problem_id": str(roster["group"]),
                    "source_id": "nemotron",
                    "problem": record.problem,
                    "source": asdict(record.source),
                    "member": "nemotron",
                    "mixture": "sft",
                    "stage": "sft",
                    "split": split,
                    "messages": record.messages,
                    "prompt": None,
                    "verifier_json": encoded(record.verifier).decode(),
                    "rendered_token_count": roster["tokens"],
                }
                db.execute(
                    "insert into example values (?,?)",
                    (index + pos, zlib.compress(encoded(row), 1)),
                )
            index += batch.num_rows
        schema = parquet_schema()
        with pq.ParquetWriter(
            out / (split + ".parquet"), schema, compression="zstd"
        ) as writer:
            for start in range(0, len(membership_rows), 64):
                rows = []
                for r in membership_rows[start : start + 64]:
                    (blob,) = db.execute(
                        "select payload from example where idx=?", (r["row_index"],)
                    ).fetchone()
                    rows.append(json.loads(zlib.decompress(blob)))
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        db.close()
        write_json(out / "sources.json", {"nemotron": asdict(settings)})
        outputs = {"data": "sft_data"}
        result = capture_outputs(
            work, outputs, StageResult({"data": "data"}, {"rows": len(wanted)})
        )
        ref = pub.publish(
            {"fence": spec["sha256"], "membership": membership}, work, outputs, result
        )
        return load_ref(ref)[1]["outputs"]["data"]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--store", default="run_artifacts/registered_inputs")
    parser.add_argument(
        "--bindings", type=Path, default=Path("run_artifacts/nemotron-4b-bindings.json")
    )
    parser.add_argument("--include-full", action="store_true")
    args = parser.parse_args()
    src = json.loads((HERE / "memberships/manifest.json").read_bytes())
    with args.source.open("rb") as stream:
        if measure(stream)[1] != src["source_sha256"]:
            raise ValueError("Length inventory digest mismatch")
    memberships = [("tune", "tune", "train"), ("dev", "development", "validation")]
    if args.include_full:
        memberships.append(("train", "full_sft", "train"))
    write_json(
        args.bindings,
        {k: publish(args.source, args.store, v, s) for k, v, s in memberships},
    )
