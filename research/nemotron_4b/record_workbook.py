"""Append finalized SFT records, preserving all other workbook cells and native links."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree
from openpyxl import load_workbook

from research.nemotron_4b.workbook_metadata import final_training_entropy, training_arm
from research.nemotron_4b.workbook_summary import RECORDS, refresh_workbook


def record(bookpath, state_path, node, module_dir):
    state = json.loads(state_path.read_bytes())
    original = hashlib.sha256(bookpath.read_bytes()).digest()
    old = load_workbook(bookpath, data_only=True)
    records = old[RECORDS] if RECORDS in old else old["Evaluations"]
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    od = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ops = []
    positions = {"Training": old["Training"].max_row, "Evaluations": records.max_row}
    train_sheet = old["Training"]
    origins = {
        train_sheet.cell(i, 16).hyperlink.target: (
            i,
            train_sheet.cell(i, 2).value,
            train_sheet.cell(i, 17).value,
        )
        for i in range(7, train_sheet.max_row + 1)
        if train_sheet.cell(i, 16).hyperlink
    }
    finals = {
        url: (train_sheet.cell(i, 9).value, train_sheet.cell(i, 15).value)
        for url, (i, _, _) in origins.items()
    }

    def recorded_step(sheet, i, default):
        value = sheet.cell(i, 13).value
        return default if value is None else value

    def checkpoint_metadata(event, url):
        _fit_row, _, entropy = origins[url]
        final_step, final_ck = finals[url]
        step = event.get("step", final_step)
        ck = event.get("checkpoint", final_ck if step == final_step else None)
        if not ck or not isinstance(step, int) or step < 0:
            raise ValueError("Missing checkpoint identity for " + url)
        if step == final_step and not ck.startswith(final_ck):
            raise ValueError("Evaluation belongs to another checkpoint: " + url)
        return step, ck, entropy if step == final_step else event.get("training_entropy")

    for run in state["runs"]:
        if not run.get("evaluation_posted"):
            continue
        obj = run["objective"]
        training = run["training"]
        dist = run["distributed"]
        label = training_arm(run["model"], obj, training["tie_weight"], dist["global_batch"])
        entropy = final_training_entropy(run["last_metrics"], training["step"])
        url = run["wandb"]
        ck = run["checkpoint"]
        (ep,) = run["evaluation"]
        if (
            ep["checkpoint_id"] != ck
            or ep["draws"] != 512
            or ep["eligible"] != 287
            or ep["decoding_profile"] != "greedy"
        ):
            raise ValueError("Unexpected evaluation population or checkpoint: " + run["run"])
        candidates = {
            "Training": [
                label,
                dist["global_batch"],
                dist["microbatch"],
                dist["accumulation"],
                obj["num_views"],
                obj["noise"]["alpha"],
                training["tie_weight"],
                training["step"],
                training["examples"],
                run["seed"],
                training["validation_nll"],
                training["train_runtime"] / 60,
                training["gpu_hours"],
                ck[:16],
                "W&B",
                entropy,
            ],
            "Evaluations": [
                label,
                "Nemotron dev",
                "Math-Verify",
                "Eligible references",
                16384,
                int(ep["correct"]),
                ep["eligible"],
                None,
                "W&B",
                "512 prompts. 225 references excluded.",
            ],
        }
        for name, values in candidates.items():
            linkcol = 16 if name == "Training" else 10
            sheet = train_sheet if name == "Training" else records
            if any(
                sheet.cell(i, linkcol).hyperlink
                and sheet.cell(i, linkcol).hyperlink.target == url
                and (
                    name == "Training"
                    or sheet.cell(i, 4).value == "Math-Verify"
                    and sheet.cell(i, 6).value == 16384
                    and recorded_step(sheet, i, training["step"]) == training["step"]
                )
                for i in range(7, sheet.max_row + 1)
            ):
                continue
            positions[name] += 1
            if name == "Training":
                origins[url] = (positions[name], label, entropy)
                finals[url] = (training["step"], ck)
            ops.append(
                {
                    "sheet": name,
                    "row": positions[name],
                    "values": values,
                    "url": url,
                    "step": training["step"],
                    "checkpoint": ck,
                    "entropy": entropy,
                }
            )
    for grade in state.get("judges", []):
        sheet = records
        output_cap = grade.get("student_max_output_tokens", 16384)
        step, ck, entropy = checkpoint_metadata(grade, grade["wandb"])
        _fit_row, label, _ = origins[grade["wandb"]]
        for population, correct, count in sorted(
            grade["populations"], key=lambda group: group[0] != "Final answer present"
        ):
            if any(
                sheet.cell(i, 10).hyperlink
                and sheet.cell(i, 10).hyperlink.target == grade["wandb"]
                and sheet.cell(i, 4).value == grade["scorer"]
                and sheet.cell(i, 5).value == population
                and sheet.cell(i, 6).value == output_cap
                and recorded_step(sheet, i, finals[grade["wandb"]][0]) == step
                for i in range(7, sheet.max_row + 1)
            ):
                continue
            positions["Evaluations"] += 1
            note = {
                "All prompts": "Missing final answers count as incorrect.",
                "Eligible references": "Same 287 questions as the symbolic scorer.",
                "Final answer present": "Conditional on an extracted final answer.",
            }[population]
            ops.append(
                {
                    "sheet": "Evaluations",
                    "row": positions["Evaluations"],
                    "url": grade["wandb"],
                    "step": step,
                    "checkpoint": ck,
                    "entropy": entropy,
                    "values": [
                        label,
                        "Nemotron dev",
                        grade["scorer"],
                        population,
                        output_cap,
                        correct,
                        count,
                        None,
                        "W&B",
                        note,
                    ],
                }
            )
    for result in state.get("public", []):
        owner, runid = result["run"].rsplit("/", 1)
        url = "https://forge.coreweave.com/wandb/" + owner + "/runs/" + runid
        _train_row, label, entropy = origins[url]
        step, ck, entropy = checkpoint_metadata(result, url)
        sheet = records
        for e in result["metrics"]:
            if e["checkpoint_id"] != result["checkpoint"] or e["decoding_profile"] != "greedy":
                raise ValueError("Unexpected public benchmark lineage")
            if e["source_id"] == "gsm8k" and e["draws"] == 1319:
                rows = [
                    ("GSM8K", "Strict numeric", e["correct"]),
                    ("GSM8K", "Flexible numeric", e["flexible_numeric_correct"]),
                ]
            elif e["source_id"] == "math500" and e["draws"] == 500:
                rows = [("MATH-500", "Boxed Math-Verify", e["correct"])]
            else:
                raise ValueError("Unexpected public test split")
            for benchmark, scorer, correct in rows:
                if any(
                    sheet.cell(i, 10).hyperlink
                    and sheet.cell(i, 10).hyperlink.target == url
                    and sheet.cell(i, 3).value == benchmark
                    and sheet.cell(i, 4).value == scorer
                    and sheet.cell(i, 6).value == 16384
                    and recorded_step(sheet, i, finals[url][0]) == step
                    for i in range(7, sheet.max_row + 1)
                ):
                    continue
                positions["Evaluations"] += 1
                ops.append(
                    {
                        "sheet": "Evaluations",
                        "row": positions["Evaluations"],
                        "url": url,
                        "step": step,
                        "checkpoint": ck,
                        "entropy": entropy,
                        "values": [
                            label,
                            benchmark,
                            scorer,
                            "Full test set",
                            16384,
                            correct,
                            e["draws"],
                            None,
                            "W&B",
                            "Zero-shot chat. Grade the final section only.",
                        ],
                    }
                )
    old.close()
    if not ops:
        if RECORDS not in old.sheetnames:
            refresh_workbook(bookpath, node, module_dir)
        return
    with tempfile.TemporaryDirectory(dir=bookpath.parent) as tmp:
        tmp = Path(tmp)
        input_json = tmp / "changes.json"
        input_json.write_text(json.dumps(ops))
        subprocess.run(
            [node, "--input-type=module", "-", input_json, tmp / "rows.xlsx"],
            cwd=module_dir,
            input=Path(__file__).with_name("workbook_rows.mjs").read_bytes(),
            check=True,
            capture_output=True,
        )
        with ZipFile(bookpath) as f:
            parts = {n: f.read(n) for n in f.namelist()}
        with ZipFile(tmp / "rows.xlsx") as donor:
            strings = []
            if "xl/sharedStrings.xml" in donor.namelist():
                strings = [
                    "".join(i.itertext()) for i in etree.fromstring(donor.read("xl/sharedStrings.xml"))
                ]
            for index, name in enumerate(["Evaluations", "Training"], 1):
                changes = [r for r in ops if r["sheet"] == name]
                if not changes:
                    continue
                path = f"xl/worksheets/sheet{index}.xml"
                relpath = f"xl/worksheets/_rels/sheet{index}.xml.rels"
                given = etree.fromstring(donor.read(path))
                root = etree.fromstring(parts[path])
                rels = etree.fromstring(parts[relpath])
                data = root.find(f"{{{ns}}}sheetData")
                links = root.find(f"{{{ns}}}hyperlinks")
                # The tracked workbook uses standard rows. Copy its own styles and preserve the entire original package.
                for change in changes:
                    row = change["row"]
                    authored = given.find(f".//{{{ns}}}row[@r='{row}']")
                    new = deepcopy(authored)
                    prev = data[-1]
                    if int(prev.get("r")) != row - 1:
                        raise ValueError("Unexpected table extension")
                    new.attrib.update(dict(prev.attrib))
                    new.set("r", str(row))
                    styles = {c.get("r").rstrip("0123456789"): c.get("s") for c in prev}
                    for cell in new:
                        col = cell.get("r").rstrip("0123456789")
                        if styles.get(col):
                            cell.set("s", styles[col])
                        if cell.get("t") == "s":
                            v = cell.find(f"{{{ns}}}v")
                            v.text = strings[int(v.text)]
                            cell.set("t", "str")
                    data.append(new)
                    cell = ("J" if name == "Evaluations" else "P") + str(row)
                    rid = f"rQueue{cell}"
                    etree.SubElement(links, f"{{{ns}}}hyperlink", {"ref": cell, f"{{{od}}}id": rid})
                    etree.SubElement(
                        rels,
                        f"{{{rel}}}Relationship",
                        Id=rid,
                        Type=od + "/hyperlink",
                        Target=change["url"],
                        TargetMode="External",
                    )
                parts[path] = etree.tostring(root, encoding="UTF-8", xml_declaration=True)
                parts[relpath] = etree.tostring(rels, encoding="UTF-8", xml_declaration=True)
        candidate = tmp / "verify.xlsx"
        with ZipFile(candidate, "w", ZIP_DEFLATED) as f:
            for n, b in parts.items():
                f.writestr(n, b)
        check = load_workbook(candidate, data_only=True)
        for op in ops:
            n = op["row"]
            s = check[RECORDS if op["sheet"] == "Evaluations" and RECORDS in check else op["sheet"]]
            assert s.cell(n, 2).value == op["values"][0]
            assert s.cell(n, 12 if op["sheet"] == "Evaluations" else 17).value == (
                op["entropy"] if op["entropy"] is not None else "n/a"
            )
            if op["sheet"] == "Evaluations":
                correct, total = op["values"][5:7]
                if total:
                    assert abs(s.cell(n, 9).value - correct / total) < 1e-12
                else:
                    assert s.cell(n, 9).value == "n.a."
            assert s.cell(n, 10 if op["sheet"] == "Evaluations" else 16).hyperlink.target == op["url"]
        check.close()
        refresh_workbook(candidate, node, module_dir)
        if hashlib.sha256(bookpath.read_bytes()).digest() != original:
            raise RuntimeError("Workbook changed during update")
        os.replace(candidate, bookpath)
    print("Recorded", len(ops), "new rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("state", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--module-dir", type=Path, default=Path.cwd(), help="Directory with @oai/artifact-tool installed"
    )
    parser.add_argument("--lock", type=Path, help="Shared publication lock used by the active queue")
    args = parser.parse_args()
    with (args.lock or args.workbook.with_suffix(".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record(args.workbook.resolve(), args.state, args.node, args.module_dir.resolve())


if __name__ == "__main__":
    main()
