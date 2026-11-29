#!/usr/bin/env python3
"""Plot recorded CPU/GPU timings with min/max ranges, without rerunning experiments."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize import read_json, summarize
from validate import validate


def plot(folder, output):
    validate(folder)
    cases = json.loads((folder / "manifest.json").read_text())["cases"]
    stats = summarize(folder)["cases"]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(output / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(output / name)

    def series(ax, selected, metric, x_value, label, style="-", color=None):
        selected = sorted((case for case in selected if metric in stats[case["id"]]["metrics"]), key=x_value)
        if not selected:
            return
        x = [x_value(case) for case in selected]
        values = [stats[case["id"]]["metrics"][metric] for case in selected]
        line, = ax.plot(x, [value["median"] for value in values], style, marker="o", label=label, color=color)
        ax.fill_between(x, [value["min"] for value in values], [value["max"] for value in values],
                        color=line.get_color(), alpha=0.12)

    def label(backend, threads):
        return "GPU" if backend == "gpu" else f"CPU, {threads} thread(s)"

    renders = [case for case in cases if case["kind"] == "render" and
               read_json(folder, case["scene"])["coloring"] == "gradient"]
    devices = sorted({(case["backend"], case["threads"]) for case in cases})
    colors = {device: plt.get_cmap("tab10")(i % 10) for i, device in enumerate(devices)}
    newton = [case for case in renders if case["method"] == "newton"]
    if any(case["variant"] == "soa-reuse" for case in newton):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        for ax, metric, title in zip(axes, ["compute_ms", "wall_ms"], ["Numerical computation", "Render including host coloring"]):
            for backend, threads in devices:
                selected = [case for case in newton if case["variant"] == "soa-reuse" and
                            (case["backend"], case["threads"]) == (backend, threads)]
                series(ax, selected, metric, lambda case: case["width"] * case["height"], label(backend, threads),
                       color=colors[(backend, threads)])
            ax.set(xscale="log", yscale="log", xlabel="Pixels", ylabel="Time (ms)", title=title)
            ax.grid(alpha=0.2)
        axes[0].legend()
        save(fig, "render-resolution.png")

    evaluations = [case for case in cases if case["kind"] == "evaluation"]
    if evaluations:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
        for ax, metric, title in zip(axes, ["solve_ms", "kernel_ms", "compute_ms"],
                                     ["Evaluation and submission/wait", "Device kernel only", "Including allocation and result copy"]):
            for backend, threads in devices:
                for evaluation, style in [("direct", "--"), ("horner", "-")]:
                    selected = [case for case in evaluations if case["evaluation"] == evaluation and
                                (case["backend"], case["threads"]) == (backend, threads)]
                    series(ax, selected, metric, lambda case: case["degree"],
                           f"{label(backend, threads)}: {evaluation}", style, colors[(backend, threads)])
            ax.set(yscale="log", xlabel="Polynomial degree", ylabel="Time (ms)", title=title)
            ax.set_xticks(sorted({case["degree"] for case in evaluations}))
            ax.grid(alpha=0.2)
            if ax.lines:
                ax.legend(fontsize=8)
        save(fig, "evaluation-comparison.png")

    if len({case["variant"] for case in newton}) > 1:
        device = ("gpu", 1) if ("gpu", 1) in devices else devices[0]
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        for variant in ["baseline-aos", "baseline-soa", "aos-fresh", "soa-fresh", "soa-reuse"]:
            selected = [case for case in newton if case["variant"] == variant and
                        (case["backend"], case["threads"]) == device]
            series(ax, selected, "wall_ms", lambda case: case["width"] * case["height"], variant)
        ax.set(xscale="log", yscale="log", xlabel="Pixels", ylabel="Render time (ms)",
               title=f"Layout and lifetime: {label(*device)}")
        ax.grid(alpha=0.2)
        ax.legend()
        save(fig, "layout-comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output or args.directory / "plots")


if __name__ == "__main__":
    main()
