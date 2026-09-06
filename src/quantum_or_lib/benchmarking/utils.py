"""
quantum_or_lib/benchmarking/sweep.py

Generates lists of AlgorithmConfig from the cartesian product of named axes,
so that combinatorial experiments (encoding x ansatz x ...) do not require
one hand-written AlgorithmConfig block per combination.
"""

import glob
import inspect
import os
from collections.abc import Callable
from itertools import product
from typing import Any, Optional

import polars as pl

from quantum_or_lib.benchmarking.config import AlgorithmConfig


def sweep(
    cls: Any,
    axes: dict[str, dict[str, Any]],
    problem_wrapper_factory: Optional[Callable[..., Callable]] = None,
    base_run_kwargs: Optional[dict] = None,
    name_template: Optional[str] = None,
) -> list[AlgorithmConfig]:
    """
    Builds one AlgorithmConfig per combination in the cartesian product of axes.

    Args:
        cls: algorithm class (e.g. FVQE).
        axes: mapping of axis name -> {value name: value}. The cartesian
              product of all axes defines the set of generated configs.
              Values are routed either to run_kwargs or to the problem
              wrapper, depending on problem_wrapper_factory's signature.
        problem_wrapper_factory: callable(**axis_values) -> problem_wrapper.
              Only receives the axis values whose names match its own
              parameter names; remaining axis values go to run_kwargs.
        base_run_kwargs: kwargs shared by every generated config.
        name_template: format string for the config name, e.g.
              "FVQE-{encoding}-{ansatz}". Defaults to "{cls}-" followed by
              the axis value names joined with "-".

    Returns:
        List of AlgorithmConfig, one per combination, in product() order.
    """
    axis_names = list(axes.keys())
    axis_value_names = [list(values.keys()) for values in axes.values()]

    wrapper_params = (
        set(inspect.signature(problem_wrapper_factory).parameters)
        if problem_wrapper_factory
        else set()
    )

    configs = []
    for combo in product(*axis_value_names):
        axis_value_labels = dict(zip(axis_names, combo))
        resolved = {
            axis: axes[axis][label] for axis, label in axis_value_labels.items()
        }

        name = (
            name_template.format(cls=cls.__name__, **axis_value_labels)
            if name_template
            else f"{cls.__name__}-" + "-".join(axis_value_labels.values())
        )

        run_kwargs = dict(base_run_kwargs or {})
        wrapper = None

        if problem_wrapper_factory:
            wrapper_kwargs = {k: v for k, v in resolved.items() if k in wrapper_params}
            non_wrapper_kwargs = {
                k: v for k, v in resolved.items() if k not in wrapper_params
            }
            wrapper = problem_wrapper_factory(**wrapper_kwargs)
            run_kwargs.update(non_wrapper_kwargs)
        else:
            run_kwargs.update(resolved)

        run_kwargs = {k: v for k, v in run_kwargs.items() if v is not None}

        configs.append(
            AlgorithmConfig(
                cls=cls,
                name=name,
                problem_wrapper=wrapper,
                run_kwargs=run_kwargs,
            )
        )

    return configs


def merge_shards(
    output_dir: str,
    experiment_name: str,
    run_id: str,
    delete_shards: bool = False,
) -> pl.DataFrame:
    """
    Merges all sharded parquet files matching an experiment name + run_id
    into a single unified parquet file.

    Args:
        output_dir:      directory containing the shard parquet files.
        experiment_name: experiment_name used when the Benchmark was created.
        run_id:         the exact run_id passed to Benchmark for this run,
                        so shards from unrelated/older runs of the same
                        experiment_name are never mixed in.
        delete_shards:   if True, deletes the individual shard parquet files
                        after a successful merge.

    Returns:
        The merged Polars DataFrame.

    Raises:
        FileNotFoundError: if no matching shard files are found.
    """
    pattern = os.path.join(
        output_dir, f"{run_id}-*-{experiment_name}-runs-shard*of*.parquet"
    )
    shard_paths = sorted(glob.glob(pattern))

    if not shard_paths:
        raise FileNotFoundError(
            f"No shard parquet files found for experiment '{experiment_name}' "
            f"in {output_dir} (pattern: {pattern})."
        )

    dfs = [pl.read_parquet(p) for p in shard_paths]
    merged = pl.concat(dfs, how="diagonal_relaxed")

    # Dedup safety net: in case a shard was re-run and files were not cleaned up.
    if "run_id" in merged.columns:
        n_before = merged.height
        merged = merged.unique(subset=["run_id"], keep="first")
        if merged.height != n_before:
            print(
                f"  Warning: dropped {n_before - merged.height} duplicate "
                f"run_id(s) during merge."
            )

    parquet_path = os.path.join(
        output_dir, f"{run_id}-{experiment_name}-runs_merged.parquet"
    )

    merged.write_parquet(parquet_path)

    print(f"\n{'=' * 60}")
    print("  Merge complete.")
    print(f"  Shards merged : {len(shard_paths)}")
    print(f"  Total runs    : {merged.height}")
    print(f"  Parquet       : {parquet_path}")
    print(f"{'=' * 60}\n")

    if delete_shards:
        for p in shard_paths:
            os.remove(p)
            csv_p = p.replace(".parquet", ".csv")
            if os.path.exists(csv_p):
                os.remove(csv_p)

    return merged
