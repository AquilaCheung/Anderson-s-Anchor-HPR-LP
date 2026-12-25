from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT / "experiments" / "results_report_final" / "main_192_raw.csv"


def summarize(results: pd.DataFrame) -> dict:
    iterations = results.pivot(index="instance_id", columns="method", values="iter_8")
    residuals = results.pivot(
        index="instance_id", columns="method", values="final_residual"
    )
    mappings = results.pivot(
        index="instance_id", columns="method", values="restart_map_calls"
    )
    ratio = iterations["aa1g5"] / iterations["base"]
    return {
        "instances": int(len(iterations)),
        "base_solved": int((residuals["base"] <= 1e-8).sum()),
        "aa_solved": int((residuals["aa1g5"] <= 1e-8).sum()),
        "base_absolute_median": float(iterations["base"].median()),
        "aa_absolute_median": float(iterations["aa1g5"].median()),
        "base_absolute_mean": float(iterations["base"].mean()),
        "aa_absolute_mean": float(iterations["aa1g5"].mean()),
        "paired_median_ratio": float(ratio.median()),
        "paired_mean_ratio": float(ratio.mean()),
        "paired_geomean_ratio": float(np.exp(np.log(ratio).mean())),
        "wins": int((ratio < 1.0).sum()),
        "ties": int((ratio == 1.0).sum()),
        "losses": int((ratio > 1.0).sum()),
        "mean_aa_mappings": float(mappings["aa1g5"].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "experiments" / "results_report_final",
    )
    args = parser.parse_args()
    results = pd.read_csv(args.input)
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "main_192_raw.csv", index=False)
    (args.output_dir / "main_192_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
