#!/usr/bin/env python3
"""Run fixed scenes through an already built CLI, preserving each command and result."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from summarize import summarize
from validate import digest, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METHODS = ["newton", "halley", "secant", "steffensen", "muller", "inverse_quadratic"]


def git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def cases(args):
    base = json.loads((HERE / "scenes/newton.json").read_text())
    evaluation = json.loads((HERE / "scenes/evaluation.json").read_text())
    result = {}

    def add(kind, scene, variant, backend, threads, **extra):
        degree = len(scene["coefficients"]) - 1
        label = f"degree{degree}" if kind == "evaluation" else scene["method"]
        case_id = f"{kind}-{label}-{scene['width']}-{variant}-{backend}{threads}"
        result[case_id] = {"id": case_id, "kind": kind, "variant": variant, "backend": backend,
                           "threads": threads, "method": scene["method"], "width": scene["width"],
                           "height": scene["height"], "degree": degree, "scene_config": scene, **extra}

    for backend in args.backends:
        for threads in args.threads if backend == "cpu" else [1]:
            if args.suite in {"all", "render"}:
                for size in args.sizes:
                    scene = {**base, "width": size, "height": size}
                    add("render", scene, "soa-reuse", backend, threads, layout="soa", reuse=True, evaluation="horner")
                for method in METHODS[1:]:
                    scene = {**base, "width": args.sizes[0], "height": args.sizes[0], "method": method}
                    add("render", scene, "soa-reuse", backend, threads, layout="soa", reuse=True, evaluation="horner")
            if args.suite in {"all", "layout"}:
                for size in args.sizes:
                    scene = {**base, "width": size, "height": size}
                    for layout, reuse in [("aos", False), ("soa", False), ("soa", True)]:
                        variant = f"{layout}-{'reuse' if reuse else 'fresh'}"
                        add("render", scene, variant, backend, threads, layout=layout, reuse=reuse, evaluation="horner")
                    if args.baseline_binary:
                        for layout in ["aos", "soa"]:
                            add("render", scene, f"baseline-{layout}", backend, threads,
                                layout=layout, reuse=False, evaluation="horner", baseline=True)
            if args.suite in {"all", "evaluation"}:
                for degree in args.degrees:
                    scene = {**evaluation, "width": args.sizes[0], "height": args.sizes[0],
                             "coefficients": [(-1.0) ** i / (i + 1) for i in range(degree + 1)]}
                    for method in ["direct", "horner"]:
                        add("evaluation", scene, method, backend, threads, layout="aos", evaluation=method)
    return sorted(result.values(), key=lambda case: case["backend"] == "gpu")


def execute(command, binary, folder, label, timeout, selector):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(binary.parent) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    if selector:
        env["ONEAPI_DEVICE_SELECTOR"] = selector
    record = {"command": [str(value) for value in command], "selector": env.get("ONEAPI_DEVICE_SELECTOR"),
              "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        result = subprocess.run(record["command"], env=env, capture_output=True, text=True, timeout=timeout)
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
    except subprocess.TimeoutExpired:
        record.update(returncode="timeout", stderr=f"Process exceeded {timeout}s; no retry performed")
    (folder / f"{label}.command.json").write_text(json.dumps(record, indent=2) + "\n")
    if record["returncode"] != 0:
        detail = (record.get("stdout", "") + record.get("stderr", "")).strip()
        raise RuntimeError(f"{label} failed: {detail}; see command record")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/PolynomiographyCli")
    parser.add_argument("--baseline-binary", type=Path, help="Optional older CLI for the historical AoS/SoA paths")
    parser.add_argument("--output", type=Path, help="New directory; existing paths are rejected")
    parser.add_argument("--suite", choices=["all", "render", "evaluation", "layout"], default="all")
    parser.add_argument("--backends", nargs="+", choices=["cpu", "gpu"], default=["cpu"])
    parser.add_argument("--threads", type=int, nargs="+", default=sorted({1, min(6, os.cpu_count() or 1)}))
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--degrees", type=int, nargs="+", default=[3, 8, 16, 32, 64])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--selector", default="level_zero:gpu")
    args = parser.parse_args()
    if not 2 <= args.warmup <= 10 or not 1 <= args.repeats <= 20:
        parser.error("Use 2..10 warmups and 1..20 repeats; two warmups are needed for the buffer pool")
    if any(size < 1 or size > 4096 for size in args.sizes) or any(d < 1 or d > 127 for d in args.degrees):
        parser.error("Sizes must be 1..4096 and degrees 1..127")
    if any(t < 1 for t in args.threads) or args.timeout <= 0:
        parser.error("Threads and timeout must be positive")
    args.binary = args.binary.resolve()
    if args.baseline_binary:
        args.baseline_binary = args.baseline_binary.resolve()
        if args.suite not in {"all", "layout"}:
            parser.error("--baseline-binary applies to the layout suite")
    plan = cases(args)
    binaries = {"current": args.binary}
    if args.baseline_binary:
        binaries["baseline"] = args.baseline_binary
    binary_info = {}
    for label, binary in binaries.items():
        library = binary.parent / "libPolynomiographyCore.so"
        if not binary.is_file() or not os.access(binary, os.X_OK) or not library.is_file():
            parser.error(f"Expected executable and sibling libPolynomiographyCore.so: {binary}")
        binary_info[label] = {"path": str(binary), "sha256": digest(binary), "library_sha256": digest(library)}
    for case in plan:
        iterations = 3 if case["kind"] == "evaluation" else case["scene_config"]["iterations"]
        work = case["width"] * case["height"] * max(1, case["degree"]) * iterations
        if work > 4_000_000_000 or work * (args.warmup + args.repeats) > 16_000_000_000:
            parser.error(f"{case['id']} exceeds CLI work limits; reduce size or repeats")
    folder = args.output or HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "historical": False, "status": "running",
                "created_at": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
                "processor": platform.processor(), "python": sys.version, "binaries": binary_info,
                "checkout": {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain"),
                             "submodules": git("submodule", "status")},
                "tools_sha256": {p.name: digest(p) for p in HERE.glob("*.py")},
                "protocol": {"warmup": args.warmup, "repeats": args.repeats,
                             "render_metric": "wall_ms includes coloring; excludes queue creation, files and OpenGL",
                             "evaluation_metrics": ["solve_ms", "kernel_ms", "compute_ms"],
                             "execution": "Sequential CPU then GPU; no automatic retries"}, "cases": []}

    def save():
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    checked = set()
    try:
        for case in plan:
            label = "baseline" if case.get("baseline") else "current"
            binary = binaries[label]
            if case["backend"] == "gpu" and label not in checked:
                for layout in ["aos", "soa"]:
                    for evaluation in ["direct", "horner"]:
                        command = [binary, "check-gpu", "--layout", layout, "--evaluation", evaluation]
                        execute(command, binary, folder, f"preflight-{label}-{layout}-{evaluation}", args.timeout, args.selector)
                checked.add(label)
            scene = case.pop("scene_config")
            case.update(scene=f"{case['id']}.json", csv=f"{case['id']}.csv", repeats=args.repeats, warmup=args.warmup)
            (folder / case["scene"]).write_text(json.dumps(scene, indent=2) + "\n")
            command = [binary, "evaluate" if case["kind"] == "evaluation" else "benchmark",
                       "--scene", folder / case["scene"], "--backend", case["backend"],
                       "--threads", str(case["threads"]), "--layout", case["layout"],
                       "--evaluation", case["evaluation"], "--warmup", str(args.warmup),
                       "--repeats", str(args.repeats), "--output", folder / case["csv"]]
            if case["kind"] == "render" and not case.get("baseline"):
                command += ["--reuse", "1" if case["reuse"] else "0"]
            print(case["id"], flush=True)
            execute(command, binary, folder, case["id"], args.timeout,
                    args.selector if case["backend"] == "gpu" else None)
            case["metadata"] = case["csv"] + (".run.json" if case["kind"] == "evaluation" else ".png.run.json")
            metadata = json.loads((folder / case["metadata"]).read_text())
            case.update(source_commit=metadata["source_commit"], binary_sha256=binary_info[label]["sha256"],
                        library_sha256=binary_info[label]["library_sha256"])
            files = [case["scene"], case["csv"], case["metadata"], f"{case['id']}.command.json"]
            if case["kind"] == "render":
                case["image"] = case["csv"] + ".png"
                files.append(case["image"])
            case["sha256"] = {name: digest(folder / name) for name in files}
            manifest["cases"].append(case)
            save()
        result = validate(folder)
        (folder / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
        (folder / "summary.json").write_text(json.dumps(summarize(folder), indent=2) + "\n")
        manifest["status"] = "complete"
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        save()
        raise
    save()
    print(f"Results: {folder}")


if __name__ == "__main__":
    main()
