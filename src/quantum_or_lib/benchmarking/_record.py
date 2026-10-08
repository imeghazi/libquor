"""
quantum_or_lib/benchmarking/_record.py

RunRecord — a single benchmark run stored as a flat dict of native Python
values. Defines the Polars schema and the record constructor.
Serialization to a specific file format (Parquet/CSV/JSON) is handled by
io.py, not here — this module never calls json.dumps.

Not part of the public API.
"""

from datetime import datetime
from typing import Any

import polars as pl

# ---------------------------------------------------------------------------
# Polars schema — defines column names and types for typed output formats
# (Parquet, JSON). Also used by io.py to decide which columns are "nested"
# when flattening for CSV.
# ---------------------------------------------------------------------------

RUNS_SCHEMA = {
    # Identity
    "run_id": pl.Utf8,
    "config_id": pl.Utf8,
    "algorithm": pl.Utf8,
    "runner": pl.Utf8,
    "problem_name": pl.Utf8,
    "problem_size": pl.UInt32,  # num variables
    "num_qubits": pl.UInt32,
    "num_shots": pl.UInt32,
    "num_max_eval": pl.UInt32,  # Number of iterations for opt algorithm
    "instance_id": pl.Utf8,  # filename or generated seed
    "run_index": pl.UInt32,  # 0..n_runs_per_instance-1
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
            "num_circuit_executions_history": pl.List(pl.Float64),
            "counts_history": pl.List(
                pl.Utf8
            ),  # list of JSON strings, one per iteration
        }
    ),
    "extra": pl.Utf8,  # JSON string — algorithm-specific auxiliary data
}

INFLUENCE_SCHEMA = {
    "instance_id": pl.Utf8,
    "n_cities": pl.UInt32,
    "encoding": pl.Utf8,
    "total_influence_exact": pl.Float64,
    "local_influence_exact": pl.Float64,
    "spectral_weights": pl.Float64,
    "total_influence_estimated": pl.Float64,
    "estimate_half_width": pl.Float64,
    "local_influence_estimated": pl.Float64,
}

# Columns that are truly nested (list/struct) in SCHEMA and therefore need
# explicit JSON-stringification when writing to CSV. "counts"/"extra" are
# already plain strings and pass through CSV writers untouched.
NESTED_COLUMNS = ("histories", "optimal_params")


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
    final_best_cost: float,
    final_best_bitstring: str,
    time_to_solution: float,
    num_max_eval: int | None = None,
    num_circuit_executions: int | None = None,
    optimal_cost: float | None = None,
    histories: dict | None = None,
    final_params: list | None = None,
    final_counts: dict | None = None,
    extra: dict | None = None,
) -> dict[str, Any]:
    """
    Builds a run record as a dict of native Python values.

    histories and optimal_params are kept as native dict/list (matching
    SCHEMA's Struct/List types) so Parquet/JSON writers store them typed,
    queryable without a json.loads round trip. counts and extra keep
    dynamic/variable shapes (bitstring keys, algorithm-specific payloads)
    so they are JSON-encoded here as strings, matching their Utf8 schema type.

    Returns:
        Dict mapping column name to value, matching SCHEMA's keys/types.
    """
    import json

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
        "n_max_eval": num_max_eval,
        "run_index": run_index,
        "timestamp": datetime.now().isoformat(),
        "final_best_cost": float(final_best_cost),
        "final_best_bitstring": final_best_bitstring,
        "time_to_solution": float(time_to_solution),
        "n_circuit_executions": int(num_circuit_executions)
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
