"""
quantum_or_lib/algorithms/_result.py

Shared result container returned by all algorithm run() calls.
"""

import csv
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class OptimizationResult:
    """
    Unified result returned by every algorithm's run() method.

    Fields present for all algorithms:
        final_best_bitstring:  most frequently measured / lowest cost bitstring.
        final_best_cost:       cost associated with best_bitstring.
        final_counts:          full measurement counts dict {bitstring: occurrences}.

    Fields present for variational algorithms (QAOA, VQE, FVQE):
        histories:       dict of per-iteration lists, e.g.
                         {"energy_history": [...], "counts_history": [...],
                          "best_cost_history": [...],
                          "n_circuit_executions_history": [...]}.
        final_params:  final optimised parameter array (theta).

    Fields present for Grover:
        histories:       {"energy_history": [...]} — best costs found
                         across minimum-finding iterations.
        final_params:  None (Grover has no continuous parameters).

    extra: algorithm-specific auxiliary data not part of the common
           contract (e.g. IterativeFVQE's per-round breakdown). Empty
           dict for algorithms with nothing extra to report.
    """

    final_best_bitstring: str
    final_best_cost: float
    final_counts: dict
    histories: dict = field(default_factory=dict)
    final_params: np.ndarray = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        # Runners return Counts (a read-only mapping); results keep plain
        # dicts, so they serialize to JSON and can be edited like before.
        if isinstance(self.final_counts, Mapping) and not isinstance(self.final_counts, dict):
            self.final_counts = dict(self.final_counts)
        if "counts_history" in self.histories:
            self.histories["counts_history"] = [
                c if isinstance(c, dict) or not isinstance(c, Mapping) else dict(c)
                for c in self.histories["counts_history"]
            ]

    def __repr__(self):
        """Compact summary: best cost/bitstring, iteration count, params shape."""
        n_iter = len(self.histories.get("energy_history", []))
        params = (
            f"final_params=array(shape={self.final_params.shape})"
            if self.final_params is not None
            else "final_params=None"
        )
        return (
            f"OptimizationResult(\n"
            f"  final_best_bitstring = '{self.final_best_bitstring}'\n"
            f"  final_best_cost      = {self.final_best_cost}\n"
            f"  final_counts         = {{{len(self.final_counts or {})} entries}}\n"
            f"  histories      = {{{', '.join(self.histories.keys())}}} [{n_iter} iterations]\n"
            f"  {params}\n"
            f")"
        )

    def to_csv(self, filepath: str, metadata: dict | None = None):
        """
        Export results as CSV.
        """
        row_data = metadata.copy() if metadata else {}

        now = datetime.now()
        row_data["date"] = now.strftime("%Y-%m-%d")
        row_data["time"] = now.strftime("%H:%M:%S")
        row_data["timestamp"] = now.timestamp()

        row_data["final_best_bitstring"] = self.final_best_bitstring
        row_data["final_best_cost"] = float(self.final_best_cost)
        row_data["final_counts"] = json.dumps(self.final_counts)
        for key, values in self.histories.items():
            row_data[key] = json.dumps(values)

        row_data["final_params"] = json.dumps(
            None if self.final_params is None else np.asarray(self.final_params).tolist()
        )

        file_exists = os.path.isfile(filepath)
        with open(filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row_data.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row_data)


@dataclass
class EvalResult:
    """
    Result of a single objective evaluation, passed to optimizers and
    gradient estimators.

    Fields:
        cost:      primary scalar objective value (e.g. average cost,
                   Hamiltonian expectation value). Used by all gradient-free
                   and standard gradient-based optimizers.
        best_cost: minimum cost among the bitstrings actually measured in
                   this evaluation (raw, not a running minimum).
        counts:    raw measurement counts for this evaluation, if applicable.
        extra:     algorithm-specific auxiliary values not part of the common
                   contract (e.g. FVQE's filtered value "filtered_F"). Consumed
                   only by optimizers that know about them.
    """

    cost: float
    best_cost: float | None = None
    counts: dict | None = None
    extra: dict = field(default_factory=dict)
