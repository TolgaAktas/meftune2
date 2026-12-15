"""Replay missing Minerva reference parses against saved final answers on CPU."""

import argparse
import json
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from math_verify import LatexExtractionConfig, parse, verify


def label_format(text):
    if r"\begin{" in text:
        return "latex_environment"
    if re.search(r"\\(?:text|mbox|hbox)\s*\{", text):
        return "math_and_prose"
    if re.fullmatch(r"[A-Za-z][A-Za-z -]*[.!?]?", text):
        return "plain_text"
    return "bare_math"


def parse_missing_reference(text):
    """Try a math delimiter and purely typographic edits. Abstain on compound answers."""
    if label_format(text) != "bare_math" or "$" in text:
        return []
    if re.search(r"\\(?:qquad|approx|sim|cong|subseteq|mid|pm|to)(?![a-zA-Z])", text):
        return []
    # Q\!\big(x\big) can be converted to q*x, changing a function into a factor.
    if re.search(r"[A-Za-z]\\!\\(?:big|Big|left)", text):
        return []
    # Keep internal spacing (e.g. between a function name and its argument).
    text = re.sub(r"^(?:\\[,;:!]\s*)+|(?:\s*\\[,;:!])+$", "", text).strip()
    text = re.sub(r"\\(?:displaystyle|textstyle|[bB]igg?[lrm]?)(?![a-zA-Z])", "", text)
    return parse(
        "$" + text + "$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def read_scores(path):
    with path.open() as source:
        records = [json.loads(line) for line in source]
    scores = {row["sample_id"]: row for row in records}
    if len(records) != len(scores):
        raise ValueError(f"Duplicate sample IDs in {path}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Baseline scores.jsonl with saved verdicts")
    parser.add_argument("--compare", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    versions = {name: version(name) for name in ("math-verify", "antlr4-python3-runtime")}
    if versions != {"math-verify": "0.9.0", "antlr4-python3-runtime": "4.11.0"}:
        parser.error(f"Minerva replay requires Math-Verify 0.9.0 and ANTLR 4.11.0, found {versions}")

    baseline = read_scores(args.baseline)
    formats = Counter()
    rows, recovered = {}, {}
    for line, (sid, row) in enumerate(baseline.items(), 1):
        gold = row["expected_answer"].strip()
        if not row["predicted_answer"] or parse(gold):
            continue
        kind = label_format(gold)
        formats[kind] += 1
        result = parse_missing_reference(gold)
        rows[sid] = {
            "baseline_line": line, "reference": gold, "format": kind,
            "parsed_expression": [str(x) for x in result], "comparisons": {},
        }
        if result:
            recovered[sid] = result

    arms = {}
    for path in [args.baseline, *args.compare]:
        scores = baseline if path == args.baseline else read_scores(path)
        if scores.keys() != baseline.keys():
            raise ValueError(f"Prompt IDs differ in {path}")
        added = Counter()
        for sid, gold in recovered.items():
            row = scores[sid]
            if row["expected_answer"] != baseline[sid]["expected_answer"]:
                raise ValueError(f"Reference differs for {sid} in {path}")
            if not isinstance(row["correct"], bool):
                raise TypeError(f"Missing boolean verdict for {sid} in {path}")
            answer = row["predicted_answer"]
            matched = bool(answer and verify(gold, parse(answer)))
            rows[sid]["comparisons"][str(path)] = {
                "answered": bool(answer), "matched": matched, "judge_correct": row["correct"],
            }
            if answer:
                added["answered"] += 1
                if matched:
                    added["new_matches"] += 1
                    added["judge_agrees" if row["correct"] else "judge_disagrees"] += 1
                elif row["correct"]:
                    added["still_missed_by_verifier"] += 1
        arms[str(path)] = dict(added)
    summary = {
        "baseline": str(args.baseline), "versions": versions, "formats": dict(formats),
        "empty_raw_references_among_baseline_answers": len(rows),
        "recovered_references": len(recovered), "replayed_on_same_labels": arms,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
