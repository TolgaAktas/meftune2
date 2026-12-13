"""Freeze membership IDs from the verified Nemotron length inventory before reading model scores."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from meftune.artifacts.store import measure
from meftune.data_mixture.math_grading import valid_reference
from meftune.data_mixture.splitting import rank

HERE = Path(__file__).resolve().parent
DAPO_START = "answer to the problem."
DAPO_END = 'Remember to put your answer on its own line after "Answer:".'


def read_questions(spec):
    paths = {
        k: hf_hub_download(repo, file, revision=rev, repo_type="dataset")
        for k, (repo, rev, file) in spec.items()
    }
    for q in pq.read_table(paths["gsm8k"], columns=["question"])[
        "question"
    ].to_pylist():
        yield "gsm8k", q
    with open(paths["math500"]) as f:
        for line in f:
            yield "math500", json.loads(line)["problem"]
    upstream = {
        spec[k][0]: pq.read_table(paths[k], columns=["prompt"])["prompt"]
        for k in ("dapo", "skywork")
    }
    with open(paths["nemotron_rl"]) as f:
        for line in f:
            row = json.loads(line)
            ph = row.get("_hf_question_placeholder")
            if ph:
                q = upstream[ph["dataset"]][int(ph["row"])].as_py()[0]["content"]
                if ph["dataset"] == spec["dapo"][0]:
                    q = q.split(DAPO_START, 1)[-1].rsplit(DAPO_END, 1)[0]
            else:
                lines = row["question"].strip().splitlines()
                # Strip only self-contained answer-format instructions at the boundaries.
                for end in (0, -1):
                    while len(lines) > 1 and (
                        not lines[end].strip()
                        or (r"\boxed{}" in lines[end] and len(lines[end]) < 180)
                    ):
                        lines.pop(end)
                q = "\n".join(lines)
            if not q.strip():
                raise ValueError(f"Empty restored prompt {row['uuid']}")
            yield "nemotron_rl_restored" if ph else "nemotron_rl_intact", q


def lexemes(text):
    return re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text).casefold())


class QuestionGroups:
    """Union exact text, source lineage and high-overlap word shingles before assigning any split."""

    def __init__(self):
        self.exact = {}
        self.anchors = defaultdict(list)
        self.shingles = []
        self.roots = []
        self.urls = {}
        self.edges = Counter()

    def find(self, i):
        while i != self.roots[i]:
            self.roots[i] = self.roots[self.roots[i]]
            i = self.roots[i]
        return i

    def link(self, i, j, reason):
        i, j = self.find(i), self.find(j)
        if i != j:
            self.roots[max(i, j)] = min(i, j)
            self.edges[reason] += 1

    def add(self, question, url=None):
        words = lexemes(question)
        key = sha256(" ".join(words).encode()).digest()
        i = self.exact.get(key)
        if i is None:
            i = len(self.roots)
            self.roots.append(i)
            self.exact[key] = i
            # Six bottom hashes retrieve candidates cheaply. Verify actual set overlap before merging.
            grams = {
                crc32(" ".join(words[n : n + 5]).encode())
                for n in range(len(words) - 4)
            }
            self.shingles.append(grams)
            if len(grams) >= 10:
                anchors = sorted(grams)[:6]
                candidates = {j for a in anchors for j in self.anchors[a]}
                for j in candidates:
                    other = self.shingles[j]
                    if min(len(grams), len(other)) >= 0.85 * max(
                        len(grams), len(other)
                    ):
                        common = len(grams & other)
                        if common >= 0.85 * (len(grams) + len(other) - common):
                            self.link(i, j, "shingle_jaccard_0.85")
                for a in anchors:
                    self.anchors[a].append(i)
        if url:
            # The StackExchange post ID survives slug edits and answer permalinks.
            url = re.sub(r"(math\.stackexchange\.com/questions/\d+).*", r"\1", url)
            self.link(i, self.urls.setdefault(url, i), "source_url")
        return i


def answer_class(gold):
    text = str(gold or "").strip().strip("$")
    if re.fullmatch(r"[-+]?\d+(?:[./]\d+)?", text):
        return "number"
    if len(text) > 150 or len(re.findall(r"\b[a-zA-Z]{4,}\b", text)) >= 5:
        return "long_or_text"
    return "expression"


def draw_panel(reps, seed, target, minimum):
    buckets = defaultdict(list)
    for row in reps:
        key = (min(3, row["tokens"] // 4096), answer_class(row["gold"]))
        buckets[key].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda r: rank(seed, "panel", r["uuid"]), reverse=True)
    rows = []
    gradeable = 0
    while buckets and (len(rows) < target or gradeable < minimum):
        for key in sorted(buckets):
            row = buckets[key].pop()
            valid = valid_reference(row["gold"])
            gradeable += valid
            rows.append({**row, "gradeable": valid, "answer_class": key[1]})
            if not buckets[key]:
                del buckets[key]
            if len(rows) >= target and gradeable >= minimum:
                break
    if gradeable < minimum:
        raise ValueError(f"Only {gradeable} gradeable problems")
    return rows


def write_split(path, rows):
    cols = ("row_index", "uuid", "group", "source", "tokens")
    if rows and "gradeable" in rows[0]:
        cols += ("gradeable", "answer_class")
    pq.write_table(
        pa.table({k: [r[k] for r in rows] for k in cols}), path, compression="zstd"
    )
    with path.open("rb") as f:
        size, digest = measure(f)
    return {
        "sha256": digest,
        "bytes": size,
        "rows": len(rows),
        "groups": len({r["group"] for r in rows}),
        "sources": dict(Counter(r["source"] for r in rows)),
        "tokens": sum(r["tokens"] for r in rows),
    }


def freeze(source, protocol, out):
    cfg = yaml.safe_load(protocol.read_text())
    with source.open("rb") as f:
        if measure(f)[1] != cfg["sft_source_digest"]:
            raise ValueError("Length-filtered source SHA-256 mismatch")
    groups = QuestionGroups()
    held = []
    references = Counter()
    for kind, question in read_questions(cfg["overlap_sources"]):
        held.append(groups.add(question))
        references[kind] += 1
    rows = []
    uuids = set()
    cols = [
        "uuid",
        "source",
        "problem",
        "url",
        "expected_answer",
        "rendered_token_count",
    ]
    for batch in pq.ParquetFile(source).iter_batches(columns=cols, batch_size=512):
        for x in batch.to_pylist():
            uid, count = x["uuid"], x["rendered_token_count"]
            if uid in uuids or not 0 < count <= cfg["length_limit"]:
                raise ValueError(f"Invalid eligible inventory at {uid}")
            uuids.add(uid)
            rows.append(
                {
                    "uuid": uid,
                    "group": groups.add(x["problem"], x["url"]),
                    "source": x["source"],
                    "tokens": count,
                    "row_index": len(rows),
                    "gold": x["expected_answer"],
                }
            )
    blocked = {groups.find(i) for i in held}
    for row in rows:
        row["group"] = groups.find(row["group"])
    seed = cfg["seed"]
    group_ids = sorted(
        {r["group"] for r in rows} - blocked, key=lambda g: rank(seed, "partition", g)
    )
    n_dev = round(len(group_ids) * cfg["holdout_fraction"])
    dev = set(group_ids[:n_dev])
    ordered = sorted(rows, key=lambda r: rank(seed, "order", r["uuid"]))
    train = [r for r in ordered if r["group"] not in dev and r["group"] not in blocked]
    if len(train) < cfg["tuning_samples"]:
        raise ValueError("Insufficient eligible training samples")
    tune = train[:cfg["tuning_samples"]]
    heldout = [r for r in ordered if r["group"] in dev]
    reps = {row["group"]: row for row in reversed(heldout)}
    panel = draw_panel(
        reps.values(), seed, cfg["panel_groups"], cfg["minimum_gradeable"]
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        splits = {
            k: write_split(staging / (k + ".parquet"), data)
            for k, data in [
                ("full_sft", ordered),
                ("train", train),
                ("tune", tune),
                ("holdout", heldout),
                ("development", panel),
                ("excluded_overlap", [r for r in rows if r["group"] in blocked]),
            ]
        }
        report = {
            "protocol_sha256": sha256(protocol.read_bytes()).hexdigest(),
            "source_sha256": cfg["sft_source_digest"],
            "splits": splits,
            "overlap_sources": dict(references),
            "merged_groups": dict(groups.edges),
            "development_eligible": sum(r["gradeable"] for r in panel),
            "search_sha256": sha256(
                (HERE.parents[1] / cfg["search_config"]).read_bytes()
            ).hexdigest(),
        }
        (staging / "manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        if (out / "manifest.json").exists() and (
            out / "manifest.json"
        ).read_bytes() != (staging / "manifest.json").read_bytes():
            raise ValueError(
                "Existing frozen membership differs. Use a new output directory."
            )
        for item in sorted(staging.iterdir(), key=lambda p: p.name == "manifest.json"):
            item.replace(out / item.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze(args.source, args.protocol, args.output), indent=2))
