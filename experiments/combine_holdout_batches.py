from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anderson_experiment as experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Holdout directories, each containing raw_results.csv.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frames = []
    sources = []
    for directory in args.inputs:
        frame = pd.read_csv(directory / "raw_results.csv")
        if frame["method"].nunique() != len(experiment.METHODS):
            raise ValueError(f"Unexpected methods in {directory}")
        frames.append(frame)
        sources.append(str(directory.resolve()))

    results = pd.concat(frames, ignore_index=True)
    duplicates = results.duplicated(["instance_id", "method"], keep=False)
    if duplicates.any():
        sample = results.loc[duplicates, ["instance_id", "method"]].head()
        raise ValueError(f"Duplicate instance/method rows:\n{sample}")
    if results["instance_id"].nunique() != 192:
        raise ValueError(
            f"Expected 192 unique instances, got {results['instance_id'].nunique()}"
        )

    summary, paired = experiment.summarize(results, "holdout")
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "raw_results.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    paired.to_csv(args.output / "paired_vs_base.csv", index=False)
    (args.output / "batch_sources.json").write_text(
        json.dumps({"source_directories": sources}, indent=2),
        encoding="utf-8",
    )
    experiment.write_report(
        args.output,
        summary,
        paired,
        "holdout-combined",
    )
    experiment.plot_results(
        summary,
        args.output / "anderson_median_ratio.png",
    )
    print(summary.to_string(index=False))
    print(f"Combined results written to {args.output}")


if __name__ == "__main__":
    main()
