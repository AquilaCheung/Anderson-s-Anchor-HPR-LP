from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=1_000_000)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT / "experiments" / "results_report_final",
    )
    args = parser.parse_args()

    # This seed is the slow hybrid instance reported in the convergence-tail table.
    family = next(item for item in base.FAMILIES if item.name == "hybrid")
    model, metadata = base.make_instance(family, "medium", 1003)
    base.CHECK_ITER = 20
    rows = [
        base.run_one(model, metadata, method, args.max_iter, "report")
        for method in METHODS
    ]
    results = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "tail_results.csv", index=False)
    print(
        results[
            [
                "method",
                "iter_8",
                "final_residual",
                "restart_map_calls",
                "elapsed_sec",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
