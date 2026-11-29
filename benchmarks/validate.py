#!/usr/bin/env python3
"""Check result provenance and equivalent render variants; report CPU/GPU image differences."""

import argparse
import hashlib
import json
from pathlib import Path

from summarize import artifact, read_json, read_rows, summarize


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = summarize(folder)
    comparisons, warnings, image_groups, cross_device = [], [], {}, {}
    for relative, expected in manifest.get("sha256", {}).items():
        if digest(artifact(folder, relative)) != expected:
            raise ValueError(f"Artifact changed: {relative}")
    for case in manifest["cases"]:
        for relative, expected in case["sha256"].items():
            if digest(artifact(folder, relative)) != expected:
                raise ValueError(f"Artifact changed: {relative}")
        rows = read_rows(folder, case)
        if case["kind"] == "evaluation" and max(float(row["max_relative_error"]) for row in rows) > 1e-10:
            raise ValueError(f"Evaluation tolerance exceeded: {case['id']}")
        metadata = read_json(folder, case["metadata"])
        for key in ("source_commit", "binary_sha256", "library_sha256"):
            if not case.get(key):
                raise ValueError(f"Missing {key}: {case['id']}")
        if metadata["source_commit"] != case["source_commit"]:
            raise ValueError(f"Source differs from manifest: {case['id']}")
        if case.get("reuse") and summary["cases"][case["id"]]["reuse_states"] != [1]:
            if manifest.get("historical"):
                warnings.append(f"{case['id']}: allocation and reuse are mixed in historical measurements")
            else:
                raise ValueError(f"Measured buffer was not reused; increase warmups: {case['id']}")
        if not case.get("image"):
            continue
        from PIL import Image
        with Image.open(artifact(folder, case["image"])) as image:
            if image.size != (case["width"], case["height"]):
                raise ValueError(f"Image dimensions differ from manifest: {case['id']}")
            pixels = image.convert("RGBA").tobytes()
        scene = read_json(folder, case["scene"])
        scene_key = json.dumps(scene, sort_keys=True)
        group = (scene_key, case["evaluation"], case["backend"], case["threads"])
        pixel_hash = hashlib.sha256(pixels).hexdigest()
        if group in image_groups and image_groups[group] != pixel_hash:
            raise ValueError(f"Layout/reuse changed the image: {case['id']}")
        image_groups[group] = pixel_hash
        if case["variant"] == "soa-reuse" and case["threads"] == 1:
            cross_device.setdefault(group[:2], {})[case["backend"]] = (case["id"], case["image"])
    for devices in cross_device.values():
        if "cpu" in devices and "gpu" in devices:
            cpu_id, cpu_path = devices["cpu"]
            gpu_id, gpu_path = devices["gpu"]
            with Image.open(artifact(folder, cpu_path)) as image:
                cpu = image.convert("RGBA").tobytes()
            with Image.open(artifact(folder, gpu_path)) as image:
                gpu = image.convert("RGBA").tobytes()
            different = sum(cpu[i:i + 4] != gpu[i:i + 4] for i in range(0, len(cpu), 4))
            comparisons.append({"cpu": cpu_id, "gpu": gpu_id, "different_pixels": different,
                                "total_pixels": len(cpu) // 4})
    return {"validated_cases": len(manifest["cases"]), "cpu_gpu_images": comparisons,
            "warnings": warnings,
            "scope": "Artifact integrity and recorded checks; image equality is not an independent numerical proof."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    result = validate(args.directory)
    (args.directory / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validated {result['validated_cases']} cases; {len(result['warnings'])} historical protocol warnings")


if __name__ == "__main__":
    main()
