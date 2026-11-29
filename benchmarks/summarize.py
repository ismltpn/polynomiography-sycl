#!/usr/bin/env python3
"""Summarize measured CLI rows, keeping kernel and host timings separate."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def artifact(folder, relative):
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Artifact outside result directory: {relative}")
    return path


def read_json(folder, value):
    return value if isinstance(value, dict) else json.loads(artifact(folder, value).read_text())


def read_rows(folder, case):
    path = artifact(folder, case["csv"])
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"run", "backend", "compute_ms", "solve_ms"}
        required |= {"degree", "points", "max_relative_error"} if case["kind"] == "evaluation" else {"wall_ms", "color_ms"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing measurement columns: {path}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Duplicate measurement columns: {path}")
        rows = list(reader)
    if "csv_case_id" in case:
        rows = [row for row in rows if row.get("case_id") == case["csv_case_id"]]
    if not rows:
        raise ValueError(f"No measurements: {path}")
    indices = []
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed measurement row: {path}")
        if row["backend"] != case["backend"]:
            raise ValueError(f"Backend differs from manifest: {path}")
        for key, value in row.items():
            if key == "case_id" or (value == "" and key not in required):
                continue
            if key in {"backend", "evaluation", "layout"}:
                if key in case and str(case[key]) != value:
                    raise ValueError(f"{key} differs from manifest: {path}")
                continue
            number = float(value)
            if not math.isfinite(number) or (key != "checksum" and number < 0):
                raise ValueError(f"Invalid {key}: {path}")
            if key in {"run", "threads", "degree", "points"} and not number.is_integer():
                raise ValueError(f"Non-integer {key}: {path}")
        for key in ("threads", "degree"):
            if row.get(key) not in {None, ""} and key in case and int(row[key]) != case[key]:
                raise ValueError(f"{key} differs from manifest: {path}")
        if row.get("points") not in {None, ""} and int(row["points"]) != case["width"] * case["height"]:
            raise ValueError(f"Point count differs from manifest: {path}")
        if row.get("reused_samples", "") not in {"", "0", "1"}:
            raise ValueError(f"Invalid reuse flag: {path}")
        indices.append(int(row["run"]))
    if indices != list(range(len(rows))) or len(rows) != case["repeats"]:
        raise ValueError(f"Missing or repeated runs: {path}")
    return rows


def summarize(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    results = {}
    for case in manifest["cases"]:
        if case["id"] in results:
            raise ValueError(f"Duplicate case: {case['id']}")
        rows = read_rows(folder, case)
        metrics = {}
        for key in rows[0]:
            if not (key.endswith("_ms") or key.endswith("_bytes") or key == "max_relative_error"):
                continue
            values = [float(row[key]) for row in rows if row[key] != ""]
            if values and len(values) != len(rows):
                raise ValueError(f"Partially missing {key}: {case['id']}")
            if values:
                metrics[key] = {"n": len(values), "median": statistics.median(values),
                                "min": min(values), "max": max(values),
                                "mean": statistics.mean(values),
                                "stdev": statistics.stdev(values) if len(values) > 1 else 0}
        results[case["id"]] = {"metrics": metrics, "samples": len(rows),
                               "reuse_states": sorted({int(row["reused_samples"]) for row in rows
                                                       if row.get("reused_samples") not in {None, ""}})}
    return {"schema_version": 1, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    (args.directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Summarized {len(result['cases'])} cases")


if __name__ == "__main__":
    main()
