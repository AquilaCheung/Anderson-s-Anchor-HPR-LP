from __future__ import annotations

import contextlib
import io
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


PROJECT = Path(__file__).resolve().parents[1]
HPR_ROOT = (
    PROJECT
    if (PROJECT / "src").is_dir()
    else PROJECT / "upstream" / "HPR-LP-Python"
)
sys.path.insert(0, str(HPR_ROOT))

from src.model_api import Model, Parameters  # noqa: E402


TOLS = (1e-4, 1e-6, 1e-8)
CHECK_ITER = 20


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    restart_mode: str = "halpern"
    anderson_memory: int = 5
    anderson_damping: float = 1.0


@dataclass(frozen=True)
class Family:
    name: str
    alpha: float
    row_fraction: float
    col_fraction: float
    dependence: float


FAMILIES = [
    Family("baseline", 0.5, 0.00, 0.00, 0.95),
    Family("ill_scaled", 1.0, 0.00, 0.00, 0.95),
    Family("near_dependent", 0.5, 0.01, 0.10, 0.95),
    Family("hybrid", 1.0, 0.01, 0.10, 0.95),
]


def stable_seed(*parts: Any) -> int:
    value = 2166136261
    for byte in "|".join(map(str, parts)).encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def make_instance(
    family: Family,
    size_name: str,
    seed: int,
) -> tuple[Model, dict[str, Any]]:
    dimensions = {
        "small": (40, 120, 0.080),
        "medium": (80, 200, 0.040),
    }
    m, n, density = dimensions[size_name]
    rng = np.random.default_rng(stable_seed(family.name, size_name, seed))
    A0 = sparse.random(
        m,
        n,
        density=density,
        format="csr",
        random_state=rng,
        data_rvs=lambda k: rng.standard_normal(k),
    )
    A0.sum_duplicates()
    A0.eliminate_zeros()

    matrix = A0.tolil(copy=True)
    row_count = max(1, int(family.row_fraction * m))
    col_count = max(1, int(family.col_fraction * n))
    rows = rng.choice(m, size=row_count, replace=False)
    cols = rng.choice(n, size=col_count, replace=False)
    for idx, row in enumerate(rows):
        donor = int(rows[(idx + 1) % row_count])
        matrix[row, :] = family.dependence * matrix[donor, :] + (
            1.0 - family.dependence
        ) * matrix[row, :]
    for idx, col in enumerate(cols):
        donor = int(cols[(idx + 1) % col_count])
        matrix[:, col] = family.dependence * matrix[:, donor] + (
            1.0 - family.dependence
        ) * matrix[:, col]
    A0 = matrix.tocsr()

    half_range = family.alpha / 2.0
    row_scale = 10.0 ** rng.uniform(-half_range, half_range, size=m)
    col_scale = 10.0 ** rng.uniform(-half_range, half_range, size=n)
    A = (sparse.diags(row_scale) @ A0 @ sparse.diags(col_scale)).tocsr()
    z_feasible = rng.uniform(-0.5, 0.5, size=n)
    x_feasible = z_feasible / col_scale
    b = row_scale * (A0 @ z_feasible)
    lower = -0.6 / col_scale
    upper = 0.6 / col_scale
    objective = rng.standard_normal(n) / np.sqrt(np.maximum(col_scale, 1e-12))
    model = Model.from_arrays(A=A, AL=b, AU=b, l=lower, u=upper, c=objective)
    metadata = {
        "instance_id": f"{family.name}-{size_name}-{seed}",
        "family": family.name,
        "size": size_name,
        "seed": seed,
        "m": m,
        "n": n,
        "density": density,
        "condition_proxy_a": float(np.max(row_scale) / np.min(row_scale)),
    }
    return model, metadata


def run_one(
    model: Model,
    metadata: dict[str, Any],
    method: Method,
    max_iter: int,
    split: str,
) -> dict[str, Any]:
    params = Parameters()
    params.use_gpu = False
    params.compile_kernels = False
    params.print_frequency = 0
    params.stoptol = TOLS[-1]
    params.max_iter = max_iter
    params.time_limit = 3600.0
    params.check_iter = CHECK_ITER
    params.restart_mode = method.restart_mode
    params.anderson_memory = method.anderson_memory
    params.anderson_damping = method.anderson_damping
    params.record_history = True
    started = time.perf_counter()
    error = ""
    result = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = model.solve(params)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if result is None:
        return {
            **metadata,
            "split": split,
            "method": method.name,
            "status": "ERROR",
            "error": error,
            "iter": max_iter,
            "iter_4": max_iter,
            "iter_6": max_iter,
            "iter_8": max_iter,
            "final_residual": math.inf,
            "restarts": 0,
            "anderson_selected": 0,
            "restart_map_calls": 0,
            "elapsed_sec": elapsed,
            "timestamp": timestamp,
        }

    final_residual = float(result.residuals)
    reached = {tol: final_residual <= tol for tol in TOLS}
    history = result.restart_history or []
    candidate_counts = pd.Series(
        [entry.get("candidate", "") for entry in history]
    ).value_counts()
    return {
        **metadata,
        "split": split,
        "method": method.name,
        "status": result.output_type,
        "error": error,
        "iter": int(result.iter),
        "iter_4": int(result.iter_4 if reached[1e-4] else max_iter),
        "iter_6": int(result.iter_6 if reached[1e-6] else max_iter),
        "iter_8": int(result.iter_8 if reached[1e-8] else max_iter),
        "final_residual": final_residual,
        "primal_obj": float(result.primal_obj),
        "gap": float(result.gap),
        "restarts": max(0, len(history)),
        "anderson_selected": int(candidate_counts.get("anderson", 0)),
        "restart_map_calls": int(result.restart_map_calls),
        "elapsed_sec": elapsed,
        "timestamp": timestamp,
    }
