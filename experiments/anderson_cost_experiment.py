from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpr_benchmark as base


PROJECT = base.PROJECT

METHODS = [
    base.Method("base", "HPR-LP", "halpern"),
    base.Method(
        "full5",
        "AA full m=5",
        restart_mode="anderson_guarded",
        anderson_memory=5,
        anderson_damping=1.0,
    ),
    base.Method(
        "pred3",
        "AA predicted m=3",
        restart_mode="anderson_predicted",
        anderson_memory=3,
        anderson_damping=1.0,
    ),
    base.Method(
        "pred5",
        "AA predicted m=5",
        restart_mode="anderson_predicted",
        anderson_memory=5,
        anderson_damping=1.0,
    ),
    base.Method(
        "pred8",
        "AA predicted m=8",
        restart_mode="anderson_predicted",
        anderson_memory=8,
        anderson_damping=1.0,
    ),
]


def summarize(results: pd.DataFrame, phase: str) -> pd.DataFrame:
    n = 12 if phase == "pilot" else 64
    w = results.pivot(index="instance_id", columns="method", values="iter_8")
    maps = results.pivot(index="instance_id", columns="method", values="restart_map_calls")
    rows = []
    for method in METHODS:
        name = method.name
        block = results[results.method == name]
        ratio = w[name] / w.base
        effective = (w[name] + maps[name]) / (w.base + maps.base)
        rows.append(
            {
                "method": name,
                "label": method.label,
                "n": n,
                "solved": int((block.final_residual <= 1e-8).sum()),
                "median_ratio": float(ratio.median()),
                "mean_ratio": float(ratio.mean()),
                "geomean_ratio": float(np.exp(np.log(ratio).mean())),
                "median_effective": float(effective.median()),
                "mean_effective": float(effective.mean()),
                "wins": int((ratio < 1).sum()),
                "ties": int((ratio == 1).sum()),
                "losses": int((ratio > 1).sum()),
                "extra_maps": float(block.restart_map_calls.mean()),
                "anderson_selected": float(block.anderson_selected.mean()),
            }
        )
    return pd.DataFrame(rows)


def plot_results(summary: pd.DataFrame, output: Path) -> None:
    block = summary[summary.method != "base"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(block))
    width = 0.38
    ax.bar(x - width / 2, block.median_ratio, width, label="outer iterations", color="#2a9d8f")
    ax.bar(
        x + width / 2,
        block.median_effective,
        width,
        label="iterations + restart maps",
        color="#bc4749",
    )
    ax.axhline(1.0, color="black", linewidth=1.0)
    ax.set_xticks(x, block.label, rotation=18, ha="right")
    ax.set_ylabel("Median ratio to HPR-LP")
    ax.set_title("Low-cost Anderson restart acceleration")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def write_report(output_dir: Path, summary: pd.DataFrame, phase: str) -> None:
    n = 12 if phase == "pilot" else 64
    best = summary[summary.method != "base"].sort_values("mean_ratio").iloc[0]
    lines = [
        "# Low-cost Anderson restart acceleration",
        "",
        "The full Anderson version computes F at both the current restart anchor and the AA candidate. "
        "The predicted version reuses the existing current residual and evaluates only the AA candidate; "
        "candidate acceptance uses the least-squares residual prediction.",
        "",
        f"- Phase: {phase}.",
        f"- Instances: {n}.",
        "- Restart check interval: 20.",
        "- Primary metric: outer iterations to KKT `1e-8`.",
        "- Effective work adds restart-candidate map calls to outer iterations.",
        "",
        "| Method | Solved | Median iter ratio | Mean iter ratio | Geomean ratio | Mean effective ratio | Extra maps |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row.label} | {int(row.solved)}/{n} | {row.median_ratio:.4f} | "
            f"{row.mean_ratio:.4f} | {row.geomean_ratio:.4f} | "
            f"{row.mean_effective:.4f} | {row.extra_maps:.1f} |"
        )
    lines.extend(
        [
            "",
            f"The best candidate by mean iteration ratio was `{best.label}`.",
            "",
            "A low-cost candidate is retained only if it reproduces full Anderson's iteration counts "
            "while reducing restart-map evaluations and keeping the effective ratio near or below one.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "holdout"), required=True)
    parser.add_argument("--max-iter", type=int, default=20_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "experiments" / "results_anderson_cost",
    )
    args = parser.parse_args()
    base.CHECK_ITER = 20
    if args.phase == "pilot":
        seeds = (0, 1, 2)
        sizes = ("small",)
        split = "pilot"
    else:
        seeds = tuple(range(1000, 1008))
        sizes = ("small", "medium")
        split = "holdout"

    output_dir = args.output / args.phase
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(base.FAMILIES) * len(sizes) * len(seeds) * len(METHODS)
    done = 0
    started = time.perf_counter()
    for family in base.FAMILIES:
        for size_name in sizes:
            for seed in seeds:
                model, metadata = base.make_instance(family, size_name, seed)
                for method in METHODS:
                    row = base.run_one(
                        model, metadata, method, args.max_iter, split
                    )
                    rows.append(row)
                    done += 1
                    if done % len(METHODS) == 0 or done == total:
                        print(
                            f"[{done}/{total}] {metadata['instance_id']} "
                            f"I8={row['iter_8']} status={row['status']} "
                            f"elapsed={time.perf_counter()-started:.1f}s",
                            flush=True,
                        )

    results = pd.DataFrame(rows)
    summary = summarize(results, args.phase)
    results.to_csv(output_dir / "raw_results.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "phase": args.phase,
                "check_interval": 20,
                "max_iter": args.max_iter,
                "torch": torch.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    write_report(output_dir, summary, args.phase)
    if args.phase == "holdout":
        plot_results(summary, output_dir / "anderson_cost_ratio.png")
    print(f"Finished low-cost Anderson {args.phase}; artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
