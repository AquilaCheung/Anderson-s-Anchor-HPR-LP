from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpr_benchmark as base


PROJECT = base.PROJECT
DEFAULT_RAW = PROJECT / "experiments" / "results_hybrid_256" / "raw_results.csv"
DEFAULT_OUTPUT = (
    PROJECT / "experiments" / "results_hybrid_256" / "profile_summary.json"
)


def profile_summary(raw: pd.DataFrame) -> dict:
    iterations = raw.pivot(index="instance_id", columns="method", values="iter_8")
    accepted = (
        raw[raw["method"] == "aa1g5"]
        .set_index("instance_id")
        .loc[iterations.index]
    )
    frame = pd.DataFrame(
        {
            "size": accepted["size"],
            "seed": accepted["seed"],
            "base_iterations": iterations["base"],
            "aa_iterations": iterations["aa1g5"],
            "iteration_ratio": iterations["aa1g5"] / iterations["base"],
            "saving_fraction": 1.0
            - iterations["aa1g5"] / iterations["base"],
            "accepted": accepted["anderson_selected"],
            "restarts": accepted["restarts"],
        }
    )
    family = next(item for item in base.FAMILIES if item.name == "hybrid")
    structural = []
    for instance_id, row in frame.iterrows():
        # Recreate the matrix only for structural diagnostics; solver results are read above.
        model, _ = base.make_instance(family, row["size"], int(row["seed"]))
        stub = model._lpstub
        matrix = csr_matrix(
            (stub.avals, (stub.arows, stub.acols)),
            shape=(stub.ncon, stub.nvar),
        ).toarray()
        singular = np.linalg.svd(matrix, compute_uv=False)
        row_norm = np.linalg.norm(matrix, axis=1)
        condition = (
            np.inf if singular[-1] == 0.0 else singular[0] / singular[-1]
        )
        row_contrast = (
            np.inf if row_norm.min() == 0.0 else row_norm.max() / row_norm.min()
        )
        structural.append(
            {
                "instance_id": instance_id,
                "condition_number": condition,
                "row_scale_contrast": row_contrast,
                "frobenius_norm": np.linalg.norm(matrix),
            }
        )
    frame = frame.join(pd.DataFrame(structural).set_index("instance_id"))

    def tier(mask: pd.Series) -> dict:
        group = frame[mask]
        opportunities = group["restarts"] - 5
        return {
            "instances": int(len(group)),
            "medium_percent": float(100.0 * (group["size"] == "medium").mean()),
            "median_base_iterations": float(group["base_iterations"].median()),
            "mean_accepted": float(group["accepted"].mean()),
            "mean_acceptance_rate_after_warmup": float(
                (group["accepted"] / opportunities).mean()
            ),
            "mean_restarts": float(group["restarts"].mean()),
            "median_condition_number": float(group["condition_number"].median()),
            "median_row_scale_contrast": float(
                group["row_scale_contrast"].median()
            ),
            "median_frobenius_norm": float(group["frobenius_norm"].median()),
        }

    top = frame[frame["iteration_ratio"] <= 2.0 / 3.0]
    slower = frame[frame["iteration_ratio"] > 1.0]
    return {
        "all": tier(frame["iteration_ratio"] <= np.inf),
        "at_least_10pct": tier(frame["iteration_ratio"] <= 0.90),
        "at_least_20pct": tier(frame["iteration_ratio"] <= 0.80),
        "at_least_33pct": tier(frame["iteration_ratio"] <= 2.0 / 3.0),
        "at_least_40pct": tier(frame["iteration_ratio"] <= 0.60),
        "top_instance_acceptance_range": [
            int(top["accepted"].min()),
            int(top["accepted"].max()),
        ],
        "top_instance_restart_mean": float(top["restarts"].mean()),
        "slower_instances": int(len(slower)),
        "slower_mean_accepted": float(slower["accepted"].mean()),
        "spearman_saving_vs_accepted": float(
            frame["saving_fraction"].corr(frame["accepted"], method="spearman")
        ),
        "spearman_saving_vs_log_condition": float(
            frame["saving_fraction"].corr(
                np.log10(frame["condition_number"]),
                method="spearman",
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    raw = pd.read_csv(args.input)
    summary = profile_summary(raw)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
