"""
quantum_or_lib/benchmarking/_record.py

RunRecord — a single benchmark run stored as a flat dict.
Schema definition and conversion utilities.
Not part of the public API.
"""

import json
from datetime import datetime

import polars as pl

# ---------------------------------------------------------------------------
# Polars schema — defines column names and types for the Parquet file
# ---------------------------------------------------------------------------

SCHEMA = {
    # Identity
    "run_id": pl.Utf8,
    "config_id": pl.Utf8,
    "algorithm": pl.Utf8,
    "runner": pl.Utf8,
    "problem_name": pl.Utf8,
    "problem_size": pl.UInt32,  # num variables
    "num_qubits": pl.UInt32,
    "num_shots": pl.UInt32,
    "n_max_eval": pl.UInt32,  # Number of iterations for opt algorithm
    "instance_id": pl.Utf8,  # filename or generated seed
    "run_index": pl.UInt32,  # 0..n_runs_per_instance-1
    "timestamp": pl.Utf8,  # ISO string
    # Core results — always present
    "best_cost": pl.Float64,
    "best_bitstring": pl.Utf8,
    "time_to_solution": pl.Float64,  # seconds
    # Optional — enabled by MetricsConfig
    "n_circuit_executions": pl.UInt32,
    "optimal_cost": pl.Float64,  # from ILP, null if not run
    "histories": pl.Utf8,  # JSON: {"energy_history": [...], "best_cost_history": [...],
    #        "counts_history": [...], "n_circuit_executions_history": [...]}
    "optimal_params": pl.List(pl.Float64),
    "counts": pl.Utf8,  # JSON string of counts dict
    "extra": pl.Utf8,  # JSON: algorithm-specific auxiliary data (e.g. IterativeFVQE rounds)
}


def build_record(
    run_id: str,
    config_id: str,
    algorithm: str,
    runner: str,
    problem_name: str,
    problem_size: int,
    num_qubits: int,
    num_shots: int,
    instance_id: str,
    run_index: int,
    best_cost: float,
    best_bitstring: str,
    time_to_solution: float,
    n_max_eval: int | None = None,
    n_circuit_executions: int | None = None,
    optimal_cost: float | None = None,
    histories: dict | None = None,
    optimal_params: list | None = None,
    counts: dict | None = None,
    extra: dict | None = None,
) -> dict:
    """
    Builds a run record dict compatible with the Polars schema.
    All optional fields default to None (stored as null in Parquet).

    Returns:
        Dict mapping column name to value.
    """
    return {
        "run_id": run_id,
        "config_id": config_id,
        "algorithm": algorithm,
        "runner": runner,
        "problem_name": problem_name,
        "problem_size": problem_size,
        "instance_id": instance_id,
        "num_qubits": num_qubits,
        "num_shots": num_shots,
        "n_max_eval": n_max_eval,
        "run_index": run_index,
        "timestamp": datetime.now().isoformat(),
        "best_cost": float(best_cost),
        "best_bitstring": best_bitstring,
        "time_to_solution": float(time_to_solution),
        "n_circuit_executions": int(n_circuit_executions)
        if n_circuit_executions is not None
        else None,
        "optimal_cost": float(optimal_cost) if optimal_cost is not None else None,
        "histories": json.dumps(histories) if histories else None,
        "optimal_params": [float(x) for x in optimal_params]
        if optimal_params is not None
        else None,
        "counts": json.dumps(counts) if counts else None,
        "extra": json.dumps(extra) if extra else None,
    }


def records_to_dataframe(records: list[dict]) -> pl.DataFrame:
    """
    Converts a list of run records to a Polars DataFrame with the full schema.

    Args:
        records: list of dicts from build_record().

    Returns:
        Polars DataFrame with all schema columns, nulls where not collected.
    """
    if not records:
        return pl.DataFrame(schema=SCHEMA)
    return pl.DataFrame(records, schema=SCHEMA)
