"""
quantum_or_lib/experiments/records.py

Run records — one experiment run stored as a flat dict of native Python
values — and everything specific to them: the Polars schema, the record
constructor, and typed write/read/merge of run files.

Generic file handling (naming, frame I/O, shard merging) lives in
quantum_or_lib.io; this module only binds it to the runs schema.
"""

import json
from datetime import datetime
from typing import Any

import polars as pl

from quantum_or_lib.io import (
    OutputFormat,
    build_path,
    experiment_dir,
    merge_shards,
    read_frame,
    write_frame,
)

# File kind token for run records: runs-{i}_of_{n}.{ext} / runs-merged.{ext}
RUNS = "runs"

# ---------------------------------------------------------------------------
# Polars schema — defines column names and types for typed output formats
# (Parquet, JSON). NESTED_COLUMNS lists the ones flattened to JSON for CSV.
# ---------------------------------------------------------------------------

# One row = one run. Only what is specific to that run, or needed in every
# analysis (problem_size and optimal_cost, to group by size and compute gaps
# without a join). Everything shared by an algorithm config (class, runner,
# shots, max_eval, kwargs) or by the experiment is in the manifest
# (<experiment>.yaml, "algorithms" keyed by the `algorithm` label).
RUNS_SCHEMA = {
    # Identity: (algorithm, instance_id, run_index) is the key of a run.
    "algorithm": pl.Utf8,  # config label, e.g. "FVQE-lehmer"
    "instance_id": pl.Utf8,  # filename or generated seed
    "run_index": pl.UInt32,  # 0..n_runs_per_instance-1
    "problem_size": pl.UInt32,  # num decision variables (e.g. cities)
    "num_qubits": pl.UInt32,
    "timestamp": pl.Utf8,  # ISO string
    # Core results — always present
    "final_best_cost": pl.Float64,
    "final_best_bitstring": pl.Utf8,
    "time_to_solution": pl.Float64,  # seconds
    # Optional — enabled by MetricsConfig
    "num_circuit_executions": pl.UInt32,
    "optimal_cost": pl.Float64,  # from ILP, null if not run
    "final_params": pl.List(pl.Float64),
    "final_counts": pl.Utf8,  # JSON string of counts dict — dynamic bitstring keys
    "histories": pl.Struct(
        {
            "energy_history": pl.List(pl.Float64),
            "best_cost_history": pl.List(pl.Float64),
            "n_circuit_executions_history": pl.List(pl.Float64),
            "counts_history": pl.List(
                pl.Utf8
            ),  # list of JSON strings, one per iteration
        }
    ),
    "extra": pl.Utf8,  # JSON string — algorithm-specific auxiliary data
}

# Columns that are truly nested (list/struct) in RUNS_SCHEMA and therefore
# need explicit JSON-stringification when writing to CSV. "final_counts" and
# "extra" are already plain strings and pass through CSV writers untouched.
NESTED_COLUMNS = ("histories", "final_params")

# Columns identifying a run (dedup key when merging shards).
RUN_KEY = ("algorithm", "instance_id", "run_index")


def build_record(
    algorithm: str,
    problem_size: int,
    num_qubits: int,
    instance_id: str,
    run_index: int,
    final_best_cost: float,
    final_best_bitstring: str,
    time_to_solution: float,
    num_circuit_executions: int | None = None,
    optimal_cost: float | None = None,
    histories: dict | None = None,
    final_params: list | None = None,
    final_counts: dict | None = None,
    extra: dict | None = None,
) -> dict[str, Any]:
    """
    Builds a run record as a dict of native Python values.

    histories and final_params are kept as native dict/list (matching
    RUNS_SCHEMA's Struct/List types) so Parquet/JSON writers store them typed,
    queryable without a json.loads round trip. counts and extra keep
    dynamic/variable shapes (bitstring keys, algorithm-specific payloads)
    so they are JSON-encoded here as strings, matching their Utf8 schema type.

    Keys must match RUNS_SCHEMA exactly: polars drops unknown keys silently
    when building the typed frame.

    Returns:
        Dict mapping column name to value, matching RUNS_SCHEMA's keys/types.
    """
    return {
        "algorithm": algorithm,
        "instance_id": instance_id,
        "run_index": run_index,
        "problem_size": problem_size,
        "num_qubits": num_qubits,
        "timestamp": datetime.now().isoformat(),
        "final_best_cost": float(final_best_cost),
        "final_best_bitstring": final_best_bitstring,
        "time_to_solution": float(time_to_solution),
        "num_circuit_executions": int(num_circuit_executions)
        if num_circuit_executions is not None
        else None,
        "optimal_cost": float(optimal_cost) if optimal_cost is not None else None,
        "histories": histories or None,
        "final_params": [float(x) for x in final_params]
        if final_params is not None
        else None,
        "final_counts": json.dumps(final_counts) if final_counts else None,
        "extra": json.dumps(extra) if extra else None,
    }


def records_to_dataframe(records: list[dict]) -> pl.DataFrame:
    """
    Converts a list of run records to a Polars DataFrame with the full schema.

    Args:
        records: list of dicts from build_record().

    Returns:
        Polars DataFrame with all schema columns, nulls where not collected.
        Empty (but correctly typed) DataFrame if records is empty.
    """
    if not records:
        return pl.DataFrame(schema=RUNS_SCHEMA)
    return pl.DataFrame(records, schema=RUNS_SCHEMA)


# ---------------------------------------------------------------------------
# Typed run-file I/O
# ---------------------------------------------------------------------------


def write_runs(records, path, fmt=OutputFormat.PARQUET):
    """
    Write run records to disk, typed to RUNS_SCHEMA.

    Args:
        records: list of run-record dicts (from build_record).
        path: destination path.
        fmt: OutputFormat.

    Returns:
        The typed Polars DataFrame that was written.
    """
    df = records_to_dataframe(records)
    write_frame(df, path, fmt, nested_columns=NESTED_COLUMNS)
    return df


def read_runs(path, fmt=None):
    """
    Read run records back into a DataFrame typed to RUNS_SCHEMA.

    Args:
        path: file to load.
        fmt: OutputFormat, or None to infer from the extension.
    """
    return read_frame(path, fmt, schema=RUNS_SCHEMA)


def read_merged_runs(output_dir, uid, experiment_name, fmt=OutputFormat.PARQUET):
    """
    Read the merged runs file for a uid/experiment back into a DataFrame.

    output_dir is the base directory; the per-experiment sub-folder is derived
    internally (see experiment_dir), matching where Experiment.run() writes.
    """
    exp_dir = experiment_dir(output_dir, uid, experiment_name)
    path = build_path(exp_dir, uid, experiment_name, fmt, kind=RUNS, include_id=False)
    return read_runs(path, fmt)


def merge_runs(
    output_dir,
    uid,
    experiment_name,
    n_shards,
    fmt=OutputFormat.PARQUET,
    delete_shards=False,
):
    """
    Merge the runs shards for a uid/experiment into one file, deduped on
    RUN_KEY (a re-run shard must not duplicate rows already present).

    output_dir is the base directory; the per-experiment sub-folder is derived
    internally, matching where Experiment.run() writes the shards.
    """
    exp_dir = experiment_dir(output_dir, uid, experiment_name)
    return merge_shards(
        exp_dir,
        uid,
        experiment_name,
        n_shards,
        fmt=fmt,
        kind=RUNS,
        schema=RUNS_SCHEMA,
        nested_columns=NESTED_COLUMNS,
        dedup_by=RUN_KEY,
        delete_shards=delete_shards,
        include_id=False,
    )
