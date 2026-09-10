"""
quantum_or_lib/benchmarking/config.py

Configuration dataclasses for the Benchmark class.
"""

import hashlib
import json as _json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OutputFormat(str, Enum):
    """Supported output formats for Benchmark.run()."""

    PARQUET = "parquet"  # full fidelity: nested lists/structs, all dtypes preserved
    CSV = "csv"  # flat only: nested columns get JSON-stringified (see io.py)
    JSON = "json"  # one JSON array of records, full fidelity


@dataclass
class MetricsConfig:
    """
    Controls which metrics are collected and stored per run.

    Only raw, non-recomputable metrics live here. Anything derivable from
    stored data (ratios, success rates, aggregations...) is the caller's
    responsibility once they have the output DataFrame — this lib does not
    compute or store derived statistics.

    Args:
        n_circuit_executions:  number of times the runner was called.
        energy_history:        objective value per iteration (variational)
                               or best cost per improvement (Grover).
        best_cost_history:     best cost found so far at each iteration.
        counts_history:        measurement counts per iteration. Large.
        final_params:          final theta array (variational only).
        counts:                full measurement counts dict. Large — off by default.
        optimal_cost:          ILP/exact ground truth, stored raw for the caller
                               to compute ratios/gaps with later.
    """

    num_circuit_executions: bool = True
    energy_history: bool = True
    best_cost_history: bool = True
    counts_history: bool = False
    final_params: bool = False
    final_counts: bool = False
    optimal_cost: bool = True


@dataclass
class AlgorithmConfig:
    """
    Configuration for one algorithm in a benchmark.

    Args:
        cls:         algorithm class (Grover, QAOA, VQE, FVQE, or any callable).
        name:        display name used in output files. Defaults to cls.__name__.
        init_kwargs: keyword arguments passed to cls.__init__() after problem and runner.
        run_kwargs:  keyword arguments passed to algorithm.run().
        runner:      runner instance for this algorithm. If None, uses Benchmark default.
        problem_wrapper: callable(raw_instance) -> QuantumOptimizationProblem.
                        If None, uses the benchmark's problem instance directly.
    """

    cls: Any
    name: str = ""
    init_kwargs: dict = field(default_factory=dict)
    run_kwargs: dict = field(default_factory=dict)
    runner: Any = None
    problem_wrapper: Callable | None = None

    def __post_init__(self):
        if not self.name:
            self.name = self.cls.__name__

        def safe(v):
            """Converts a value to a JSON-serializable, stable form for config hashing."""
            if hasattr(v, "config_repr"):
                return v.config_repr()
            if callable(v) and hasattr(v, "__name__"):
                return v.__name__
            if isinstance(v, (int, float, str, bool, type(None))):
                return v
            return v.__class__.__name__  # fallback: any external object, never raises

        payload = {
            "cls": self.cls.__name__,
            "name": self.name,
            "init_kwargs": {k: safe(v) for k, v in self.init_kwargs.items()},
            "run_kwargs": {k: safe(v) for k, v in self.run_kwargs.items()},
            "runner": self.runner.__class__.__name__ if self.runner else None,
        }
        h = hashlib.md5(_json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]
        self.config_id = h
