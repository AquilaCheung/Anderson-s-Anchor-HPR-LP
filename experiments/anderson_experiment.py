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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpr_benchmark as base


PROJECT = base.PROJECT

METHODS = [
    base.Method("base", "HPR-LP", "halpern"),
    base.Method(
        "aa1g5",
        "AA-I guarded m=5",
        restart_mode="anderson_guarded",
        anderson_memory=5,
        anderson_damping=1.0,
    ),
]


def summarize(results: pd.DataFrame, phase: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = int(results["instance_id"].nunique())
    pivot = results.pivot(index="instance_id", columns="method", values="iter_8")
    work = results.pivot(index="instance_id", columns="method", values="restart_map_calls")
    rows = []
    pairs = []
    for method in METHODS:
        name = method.name
        block = results[results.method == name]
        iteration_ratio = pivot[name] / pivot["base"]
        effective = pivot[name] + work[name]
        base_effective = pivot["base"] + work["base"]
        effective_ratio = effective / base_effective
        rows.append(
            {
                "method": name,
                "label": method.label,
                "n": n,
                "solved": int((block.final_residual <= 1e-8).sum()),
                "median_iter_ratio": float(iteration_ratio.median()),
                "mean_iter_ratio": float(iteration_ratio.mean()),
                "median_effective_ratio": float(effective_ratio.median()),
                "mean_effective_ratio": float(effective_ratio.mean()),
                "wins": int((iteration_ratio < 1).sum()),
                "ties": int((iteration_ratio == 1).sum()),
                "losses": int((iteration_ratio > 1).sum()),
                "anderson_selected": float(block.anderson_selected.mean()),
                "extra_maps": float(block.restart_map_calls.mean()),
            }
        )
        if name == "base":
            p_value = 1.0
            ci_low = ci_high = 1.0
        else:
            rng = np.random.default_rng(base.stable_seed(name, phase, "anderson"))
            logs = np.log(np.maximum(iteration_ratio.to_numpy(float), 1.0))
            boot = np.array(
                [
                    np.median(rng.choice(logs, size=logs.size, replace=True))
                    for _ in range(5000)
                ]
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            ci_low, ci_high = math.exp(float(low)), math.exp(float(high))
            try:
                p_value = float(
                    stats.wilcoxon(
                        iteration_ratio.to_numpy(float),
                        alternative="two-sided",
                        zero_method="wilcox",
                    ).pvalue
                )
            except ValueError:
                p_value = 1.0
        pairs.append(
            {
                "method": name,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": p_value,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def plot_results(summary: pd.DataFrame, output: Path) -> None:
    block = summary[summary.method != "base"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(block))
    width = 0.38
    ax.bar(
        x - width / 2,
        block.median_iter_ratio,
        width,
        label="outer iterations",
        color="#2a9d8f",
    )
    ax.bar(
        x + width / 2,
        block.median_effective_ratio,
        width,
        label="iterations + restart map calls",
        color="#bc4749",
    )
    ax.axhline(1.0, color="black", linewidth=1.0)
    ax.set_xticks(x, block.label, rotation=20, ha="right")
    ax.set_ylabel("Median ratio to HPR-LP")
    ax.set_title("Anderson restart acceleration on held-out instances")
    plotted = np.concatenate(
        [
            block.median_iter_ratio.to_numpy(float),
            block.median_effective_ratio.to_numpy(float),
        ]
    )
    ax.set_ylim(float(plotted.min()) - 0.012, float(plotted.max()) + 0.012)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    phase: str,
) -> None:
    n = int(summary["n"].iloc[0])
    pi = paired.set_index("method")
    best = summary[summary.method != "base"].sort_values("median_iter_ratio").iloc[0]
    lines = [
        "# Anderson restart acceleration",
        "",
        "Anderson candidates are built at restart checkpoints from primal-dual residual "
        "differences. The guarded version accepts a candidate only when its fixed-point "
        "residual is smaller than the current restart candidate.",
        "",
        f"- Phase: {phase}.",
        f"- Instances: {n}.",
        "- Restart check interval: 20.",
        "- Primary metric: outer iterations to KKT `1e-8`.",
        "- Effective-work diagnostic: outer iterations plus restart candidate map evaluations.",
        "",
        "| Method | Solved | Median iter ratio | Mean iter ratio | Median effective ratio | Mean effective ratio | Wins/Ties/Losses |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row.label} | {int(row.solved)}/{n} | {row.median_iter_ratio:.4f} | "
            f"{row.mean_iter_ratio:.4f} | {row.median_effective_ratio:.4f} | "
            f"{row.mean_effective_ratio:.4f} | "
            f"{int(row.wins)}/{int(row.ties)}/{int(row.losses)} |"
        )
    lines.extend(
        [
            "",
            f"The best non-baseline method by outer iterations was `{best.label}` with "
            f"median ratio `{best.median_iter_ratio:.4f}`, mean ratio "
            f"`{best.mean_iter_ratio:.4f}`, and mean effective ratio "
            f"`{best.mean_effective_ratio:.4f}`.",
            "",
            "A candidate is a genuine work improvement only if the effective ratio is also below 1.",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("pilot", "holdout"), required=True)
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1000,
        help="First seed of an eight-seed holdout batch.",
    )
    parser.add_argument("--max-iter", type=int, default=20_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "experiments" / "results_anderson",
    )
    args = parser.parse_args()
    base.CHECK_ITER = 20

    if args.phase == "pilot":
        seeds = (0, 1, 2)
        sizes = ("small",)
        split = "pilot"
    else:
        seeds = tuple(range(args.seed_start, args.seed_start + 8))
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
    summary, paired = summarize(results, args.phase)
    results.to_csv(output_dir / "raw_results.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_vs_base.csv", index=False)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "phase": args.phase,
                "seed_start": args.seed_start if args.phase == "holdout" else None,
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
    write_report(output_dir, summary, paired, args.phase)
    if args.phase == "holdout":
        plot_results(summary, output_dir / "anderson_median_ratio.png")
    print(f"Finished Anderson {args.phase}; artifacts written to {output_dir}")


if __name__ == "__main__":
    main()
