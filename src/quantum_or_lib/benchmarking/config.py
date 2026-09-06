"""
quantum_or_lib/benchmarking/config.py

Configuration dataclasses for the Benchmark class.
"""

import hashlib
import json as _json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricsConfig:
    """
    Controls which metrics are collected and stored per run.

    Metrics that cannot be recomputed later must be collected at run time.
    Everything computable from stored data is handled by the Stats module.

    Args:
        best_cost:             always collected, cannot be disabled.
        time_to_solution:      wall time of the run.
        n_circuit_executions:  number of times the runner was called.
        energy_history:        objective value per iteration (variational)
                               or best cost per improvement (Grover).
        best_cost_history:     best cost found so far at each iteration.
        optimal_params:        final theta array (variational only).
        counts:                full measurement counts dict. Large — off by default.
        optimal_cost:          ILP ground truth. Required for ratio metrics in stats.
    """

    best_cost: bool = True  # always on, kept for explicitness
    time_to_solution: bool = True
    n_circuit_executions: bool = True
    energy_history: bool = True
    best_cost_history: bool = True
    counts_history: bool = False
    optimal_params: bool = False  # large, off by default
    counts: bool = False  # very large, off by default
    optimal_cost: bool = True  # needed for ratio metrics in stats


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
    """

    cls: Any
    name: str = ""
    init_kwargs: dict = field(default_factory=dict)
    run_kwargs: dict = field(default_factory=dict)
    runner: Any = None  # optional per-algorithm runner override
    problem_wrapper: Callable | None = None
    # callable(raw_instance) -> QuantumOptimizationProblem
    # if None, uses the benchmark's problem directly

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
