from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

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
        "aa1g5",
        "AA-I guarded m=5",
        restart_mode="anderson_guarded",
        anderson_memory=5,
        anderson_damping=1.0,
    ),
]


def build_comparison(results: pd.DataFrame, max_iter: int) -> pd.DataFrame:
    iterations = results.pivot(index="instance_id", columns="method", values="iter_8")
    mappings = results.pivot(
        index="instance_id", columns="method", values="restart_map_calls"
    )
    residuals = results.pivot(
        index="instance_id", columns="method", values="final_residual"
    )
    metadata = results.drop_duplicates("instance_id").set_index("instance_id")
    both_solved = (
        (residuals["base"] <= 1e-8)
        & (residuals["aa1g5"] <= 1e-8)
    )
    comparison = pd.DataFrame(
        {
            "family": metadata.loc[iterations.index, "family"],
            "size": metadata.loc[iterations.index, "size"],
            "seed": metadata.loc[iterations.index, "seed"],
            "base_iterations": iterations["base"].astype(int),
            "aa_iterations": iterations["aa1g5"].astype(int),
            "base_solved": residuals["base"] <= 1e-8,
            "aa_solved": residuals["aa1g5"] <= 1e-8,
            "both_solved": both_solved,
            "base_maps": mappings["base"].astype(int),
            "aa_maps": mappings["aa1g5"].astype(int),
        }
    )
    comparison["iteration_ratio"] = (
        comparison["aa_iterations"] / comparison["base_iterations"]
    )
    comparison["saving_fraction"] = 1.0 - comparison["iteration_ratio"]
    return comparison


def summarize(comparison: pd.DataFrame, max_iter: int) -> dict:
    complete = comparison[comparison["both_solved"]].copy()
    ratios = complete["iteration_ratio"]
    saving = complete["saving_fraction"]

    # Summaries over nested saving tiers use the same per-instance ratios.
    def block(frame: pd.DataFrame) -> dict:
        if frame.empty:
            return {"count": 0}
        ratio = frame["iteration_ratio"]
        return {
            "count": int(len(frame)),
            "mean_iteration_ratio": float(ratio.mean()),
            "median_iteration_ratio": float(ratio.median()),
            "geomean_iteration_ratio": float(np.exp(np.log(ratio).mean())),
            "mean_saving_percent": float(100.0 * frame["saving_fraction"].mean()),
            "median_saving_percent": float(100.0 * frame["saving_fraction"].median()),
            "wins": int((ratio < 1.0).sum()),
            "ties": int((ratio == 1.0).sum()),
            "losses": int((ratio > 1.0).sum()),
            "at_least_10pct_saving": int((ratio <= 0.90).sum()),
            "at_least_20pct_saving": int((ratio <= 0.80).sum()),
            "at_least_33pct_saving": int((ratio <= 2.0 / 3.0).sum()),
            "at_least_40pct_saving": int((ratio <= 0.60).sum()),
        }

    hardest_count = max(1, int(round(0.1 * len(complete))))
    hardest = complete.nlargest(hardest_count, "base_iterations")
    correlation = complete[["base_iterations", "saving_fraction"]].corr(
        method="spearman"
    ).iloc[0, 1]
    return {
        "instances": int(len(comparison)),
        "max_iter": int(max_iter),
        "base_solved": int(comparison["base_solved"].sum()),
        "aa_solved": int(comparison["aa_solved"].sum()),
        "both_solved": int(comparison["both_solved"].sum()),
        "base_absolute_mean_iterations": float(comparison["base_iterations"].mean()),
        "aa_absolute_mean_iterations": float(comparison["aa_iterations"].mean()),
        "mean_saving_percent": float(100.0 * saving.mean())
        if len(complete)
        else None,
        "all_complete_pairs": block(complete),
        "small": block(complete[complete["size"] == "small"]),
        "medium": block(complete[complete["size"] == "medium"]),
        "hardest_decile_by_base_iterations": block(hardest),
        "spearman_baseline_iterations_vs_saving": float(correlation),
        "mean_aa_mappings": float(complete["aa_maps"].mean())
        if len(complete)
        else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--seed-count", type=int, default=128)
    parser.add_argument("--max-iter", type=int, default=1_000_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "experiments" / "results_hybrid_256",
    )
    args = parser.parse_args()

    family = next(item for item in base.FAMILIES if item.name == "hybrid")
    seeds = tuple(range(args.seed_start, args.seed_start + args.seed_count))
    sizes = ("small", "medium")
    rows = []
    total = len(sizes) * len(seeds) * len(METHODS)
    done = 0
    started = time.perf_counter()
    base.CHECK_ITER = 20

    for seed in seeds:
        for size_name in sizes:
            model, metadata = base.make_instance(family, size_name, seed)
            for method in METHODS:
                row = base.run_one(model, metadata, method, args.max_iter, "new_hybrid")
                rows.append(row)
                done += 1
                if done % (len(METHODS) * 8) == 0 or done == total:
                    print(
                        f"[{done}/{total}] {metadata['instance_id']} "
                        f"{method.name} I8={row['iter_8']} "
                        f"status={row['status']} elapsed={time.perf_counter()-started:.1f}s",
                        flush=True,
                    )

    results = pd.DataFrame(rows)
    comparison = build_comparison(results, args.max_iter)
    summary = summarize(comparison, args.max_iter)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "raw_results.csv", index=False)
    comparison.to_csv(args.output / "instance_comparison.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (args.output / "run_metadata.json").write_text(
        json.dumps(
            {
                "family": "hybrid",
                "seed_start": args.seed_start,
                "seed_count": args.seed_count,
                "seeds": f"{args.seed_start}-{args.seed_start + args.seed_count - 1}",
                "sizes": list(sizes),
                "max_iter": args.max_iter,
                "check_interval": 20,
                "torch": torch.__version__,
                "scipy": scipy.__version__,
                "platform": platform.platform(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Hybrid experiment written to {args.output}")


if __name__ == "__main__":
    main()
