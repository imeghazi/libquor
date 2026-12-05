"""
quantum_or_lib/experiments/config.py

Configuration dataclasses for the Experiment class.
"""

import hashlib
import json as _json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Re-exported so `from quantum_or_lib.experiments.config import OutputFormat`
# keeps working. The enum itself now lives in the shared, schema-agnostic
# quantum_or_lib.io package.
from quantum_or_lib.io.format import OutputFormat

__all__ = ["MetricsConfig", "AlgorithmConfig", "OutputFormat", "assign_labels"]


def _stable_repr(v):
    """JSON-serializable, stable form of a config value (hashing and labels)."""
    if hasattr(v, "config_repr"):
        return v.config_repr()
    if callable(v) and hasattr(v, "__name__"):
        return v.__name__
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    return v.__class__.__name__  # fallback: any external object, never raises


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
    Configuration for one algorithm in an experiment.

    Args:
        cls:         algorithm class (QMF, QAOA, VQE, FVQE, or any callable).
        name:        display name (the `algorithm` column). Leave empty to
                     derive it: "{cls}-{tag values}", completed by
                     assign_labels() with the kwargs that tell apart configs
                     sharing that label.
        init_kwargs: keyword arguments passed to cls.__init__() after problem and runner.
        run_kwargs:  keyword arguments passed to algorithm.run().
        runner:      runner instance for this algorithm. If None, uses the Experiment default.
        problem_wrapper: callable(raw_instance) -> QuantumOptimizationProblem.
                        If None, uses the experiment's problem instance directly.
        tags:        {axis: value label} describing this config, e.g.
                     {"encoding": "lehmer"}. Set by sweep(); part of the
                     derived name and of config_id.
    """

    cls: Any
    name: str = ""
    init_kwargs: dict = field(default_factory=dict)
    run_kwargs: dict = field(default_factory=dict)
    runner: Any = None
    problem_wrapper: Callable | None = None
    tags: dict = field(default_factory=dict)
    auto_name: bool = field(init=False, default=False, repr=False)

    def __post_init__(self):
        """
        Derive the name when none is given, and compute config_id.

        config_id is an 8-char md5 of the class, tags, init/run kwargs, runner
        class and explicit name (a derived name is display only), so identical
        configurations share an id across runs and shards.
        """
        self.tags = {str(k): str(v) for k, v in self.tags.items()}
        self.auto_name = not self.name
        if self.auto_name:
            self.name = "-".join([self.cls.__name__, *self.tags.values()])

        payload = {
            "cls": self.cls.__name__,
            "tags": self.tags,
            "name": None if self.auto_name else self.name,
            "init_kwargs": {k: _stable_repr(v) for k, v in self.init_kwargs.items()},
            "run_kwargs": {k: _stable_repr(v) for k, v in self.run_kwargs.items()},
            "runner": self.runner.__class__.__name__ if self.runner else None,
        }
        h = hashlib.md5(_json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]
        self.config_id = h


def assign_labels(configs: list[AlgorithmConfig]) -> None:
    """
    Make the derived names of a set of configs unique and informative.

    Derived names start as "{cls}-{tag values}" (e.g. "FVQE-lehmer"). When
    several configs share that label, the init/run kwargs whose values differ
    among them are appended as "key=value" (e.g. "FVQE-lehmer-num_shots=200").
    Any name still shared afterwards gets the config_id appended. Explicit
    names are never changed.

    Args:
        configs: the experiment's configs, modified in place.
    """
    groups = defaultdict(list)
    for c in configs:
        if c.auto_name:
            groups[c.name].append(c)

    for base, group in groups.items():
        if len(group) < 2:
            continue
        kwargs = [{**c.init_kwargs, **c.run_kwargs} for c in group]
        keys = sorted({k for kw in kwargs for k in kw})
        varying = [
            k for k in keys
            if len({_json.dumps(_stable_repr(kw.get(k))) for kw in kwargs}) > 1
        ]
        for c, kw in zip(group, kwargs):
            c.name = "-".join(
                [base, *(f"{k}={_stable_repr(kw.get(k))}" for k in varying)]
            )

    counts = Counter(c.name for c in configs)
    for c in configs:
        if c.auto_name and counts[c.name] > 1:
            c.name = f"{c.name}-{c.config_id}"
