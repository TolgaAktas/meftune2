"""Publish one comparison row per training run and checkpoint step."""

import hashlib
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string, get_column_letter

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
ODREL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKGREL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
TYPES = "{http://schemas.openxmlformats.org/package/2006/content-types}"
RECORDS = "Evaluation records"
SHEET = "xl/worksheets/sheet4.xml"
SCRIPT = Path(__file__).with_suffix(".mjs")


def comparison_data(wb):
    records = wb[RECORDS] if RECORDS in wb else wb["Evaluations"]
    training = wb["Training"]
    fits = {training[f"P{i}"].hyperlink.target: i for i in range(7, training.max_row + 1)}
    measured = {}
    protocols = {}
    for i in range(7, records.max_row + 1):
        row = [c.value for c in records[i]]
        url = records[f"J{i}"].hyperlink.target
        fit = fits.get(url)
        step = records[f"M{i}"].value
        if step is None:
            if fit is None and not row[1].startswith("Base model"):
                raise ValueError(f"Cannot identify checkpoint for evaluation row {i}")
            step = training[f"I{fit}"].value if fit else 0
        entropy = row[11] if isinstance(row[11], (float, int)) else None
        ck = records[f"N{i}"].value
        if ck is None and fit and training[f"I{fit}"].value == step:
            ck = training[f"O{fit}"].value
        item = measured.setdefault(
            (url, step),
            {"arm": row[1], "url": url, "step": step, "entropy": entropy, "checkpoint": ck, "scores": {}},
        )
        if (
            ck
            and item["checkpoint"]
            and not (ck.startswith(item["checkpoint"]) or item["checkpoint"].startswith(ck))
        ):
            raise ValueError(f"Different checkpoints share {url} at step {step}")
        if item["entropy"] != entropy or item["arm"] != row[1]:
            raise ValueError(f"Inconsistent training metadata for {url} at step {step}")
        protocol = (row[2], row[3], row[4], row[5])
        protocols[protocol] = None
        counts = (row[6], row[7])
        if not 0 <= counts[0] <= counts[1] or item["scores"].setdefault(protocol, counts) != counts:
            raise ValueError(f"Inconsistent counts for {url} at step {step}: {protocol}")

    for item in measured.values():
        scores = item["scores"]
        for (panel, scorer, population, cap), (_, answered) in list(scores.items()):
            all_prompts = scores.get((panel, scorer, "All prompts", cap))
            if population == "Final answer present" and all_prompts is not None:
                key = (panel, "Answer coverage", "All prompts", cap)
                counts = (answered, all_prompts[1])
                if scores.setdefault(key, counts) != counts:
                    raise ValueError(f"Judges disagree on answer coverage for {item['url']}")
                protocols[key] = None

    # Put the three primary benchmarks together, before alternate scorers and populations.
    priority = {
        ("Nemotron dev", "Fable 5.2, xhigh", "Final answer present"): 0,
        ("Nemotron dev", "Answer coverage", "All prompts"): 1,
        ("GSM8K", "Flexible numeric", "Full test set"): 2,
        ("MATH-500", "Boxed Math-Verify", "Full test set"): 3,
        ("GSM8K", "Strict numeric", "Full test set"): 4,
    }
    keys = sorted(protocols, key=lambda p: (p[3], priority.get(p[:3], 5), p[:3]))
    checkpoints = [{**item, "counts": [item["scores"].get(k) for k in keys]} for item in measured.values()]
    for item in checkpoints:
        del item["scores"]
    return {"protocols": keys, "checkpoints": checkpoints}


def xml(element):
    return ET.tostring(element, encoding="UTF-8", xml_declaration=True)


def install_sheet(parts, donor, payload):
    """Keep original styles, links and other worksheets when installing the authored view."""
    workbook = ET.fromstring(parts["xl/workbook.xml"])
    sheets = workbook.find(MAIN + "sheets")
    if not any(s.get("name") == RECORDS for s in sheets):
        # Append the hidden source tab last so existing Training / Calibration local indices stay stable.
        source = next(s for s in sheets if s.get("name") == "Evaluations")
        sheets.remove(source)
        source.set("name", RECORDS)
        source.set("state", "hidden")
        sheets.append(source)
        sheets.insert(
            0,
            ET.Element(
                MAIN + "sheet", name="Evaluations", sheetId="4", attrib={"{" + ODREL + "}id": "rEvaluations"}
            ),
        )
        parts["xl/workbook.xml"] = xml(workbook)
        rels = ET.fromstring(parts["xl/_rels/workbook.xml.rels"])
        ET.SubElement(
            rels, PKGREL + "Relationship", Id="rEvaluations", Type=ODREL + "/worksheet", Target="/" + SHEET
        )
        parts["xl/_rels/workbook.xml.rels"] = xml(rels)
        types = ET.fromstring(parts["[Content_Types].xml"])
        ET.SubElement(
            types,
            TYPES + "Override",
            PartName="/" + SHEET,
            ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
        )
        parts["[Content_Types].xml"] = xml(types)

    view = ET.fromstring(donor.read("xl/worksheets/sheet1.xml"))
    raw = ET.fromstring(parts["xl/worksheets/sheet1.xml"])
    style = lambda addr: raw.find(f".//{MAIN}c[@r='{addr}']").get("s")
    styles = {
        k: style(a)
        for k, a in {
            "title": "B2",
            "note": "B5",
            "header": "B6",
            "arm": "B7",
            "link": "J7",
            "pct": "I7",
            "integer": "H7",
        }.items()
    }
    # Use the header's font and fill with wrapping for scorer and population on separate lines.
    sx = ET.fromstring(parts["xl/styles.xml"])
    xf = sx.find(MAIN + "cellXfs")
    head = deepcopy(xf[int(styles["header"])])
    head.find(MAIN + "alignment").set("wrapText", "1")
    idx = next((i for i, candidate in enumerate(xf) if xml(candidate) == xml(head)), None)
    if idx is None:
        idx = len(xf)
        xf.append(head)
        xf.set("count", str(len(xf)))
        parts["xl/styles.xml"] = xml(sx)
    styles["wrap"] = str(idx)
    training = ET.fromstring(parts["xl/worksheets/sheet2.xml"])
    styles["entropy"] = training.find(f".//{MAIN}c[@r='Q7']").get("s")
    strings = ["".join(si.itertext()) for si in ET.fromstring(donor.read("xl/sharedStrings.xml"))]
    count_start = 6 + len(payload["protocols"])
    for cell in view.iter(MAIN + "c"):
        addr = cell.get("r")
        col = column_index_from_string(addr.rstrip("0123456789"))
        row = int(addr[len(get_column_letter(col)) :])
        if cell.get("t") == "s":
            value = cell.find(MAIN + "v")
            value.text = strings[int(value.text)]
            cell.set("t", "str")
        if row < 7:
            fmt = {2: "title", 3: "note", 5: "header", 6: "wrap"}.get(row, "note")
        else:
            fmt = {2: "arm", 3: "integer", 4: "entropy", 5: "link"}.get(
                col, "pct" if col < count_start else "integer"
            )
        cell.set("s", styles[fmt])
    sv = view.find(MAIN + "sheetViews")
    if sv is not None:
        view.remove(sv)
    pos = next(
        i for i, item in enumerate(view) if ET.QName(item).localname in {"sheetFormatPr", "cols", "sheetData"}
    )
    sv = deepcopy(raw.find(MAIN + "sheetViews"))
    pane = sv.find(".//" + MAIN + "pane")
    pane.attrib.update({"xSplit": "2", "ySplit": "6", "topLeftCell": "C7", "activePane": "bottomRight"})
    view.insert(pos, sv)
    links = ET.Element(MAIN + "hyperlinks")
    rels = ET.Element(PKGREL + "Relationships", nsmap={None: PKGREL[1:-1]})
    for row, item in enumerate(payload["checkpoints"], 7):
        rid = f"rRun{row}"
        ET.SubElement(links, MAIN + "hyperlink", ref=f"E{row}", attrib={"{" + ODREL + "}id": rid})
        ET.SubElement(
            rels,
            PKGREL + "Relationship",
            Id=rid,
            Type=ODREL + "/hyperlink",
            Target=item["url"],
            TargetMode="External",
        )
    view.insert(list(view).index(view.find(MAIN + "sheetData")) + 1, links)
    parts[SHEET] = xml(view)
    parts["xl/worksheets/_rels/sheet4.xml.rels"] = xml(rels)


def refresh_workbook(path, node, module_dir):
    """Caller holds the publication lock. Replace the workbook only after verifying the grouped scores."""
    path = Path(path)
    original = hashlib.sha256(path.read_bytes()).digest()
    wb = load_workbook(path, data_only=True)
    payload = comparison_data(wb)
    wb.close()
    with TemporaryDirectory(dir=path.parent) as tmp:
        tmp = Path(tmp)
        data = tmp / "metrics.json"
        data.write_text(json.dumps(payload))
        donor = tmp / "view.xlsx"
        subprocess.run(
            [node, "--input-type=module", "-", data, donor],
            input=SCRIPT.read_bytes(),
            cwd=module_dir,
            check=True,
            capture_output=True,
        )
        with ZipFile(path) as f:
            parts = {name: f.read(name) for name in f.namelist()}
        with ZipFile(donor) as f:
            install_sheet(parts, f, payload)
        dest = tmp / "ready.xlsx"
        with ZipFile(dest, "w", ZIP_DEFLATED) as f:
            for name, content in parts.items():
                f.writestr(name, content)
        wb = load_workbook(dest, data_only=True)
        overview = wb["Evaluations"]
        assert wb.worksheets[0] == overview and wb[RECORDS].sheet_state == "hidden"
        assert overview.max_row == 6 + len(payload["checkpoints"])
        for i, item in enumerate(payload["checkpoints"], 7):
            assert overview[f"E{i}"].hyperlink.target == item["url"]
            assert overview[f"D{i}"].value == (item["entropy"] if item["entropy"] is not None else "n/a")
            for j, counts in enumerate(item["counts"], 6):
                expected = None if counts is None else (counts[0] / counts[1] if counts[1] else "n.a.")
                assert overview.cell(i, j).value == expected
        wb.close()
        if hashlib.sha256(path.read_bytes()).digest() != original:
            raise RuntimeError("Workbook changed during publication")
        os.replace(dest, path)
