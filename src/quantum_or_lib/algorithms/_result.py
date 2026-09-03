"""
quantum_or_lib/algorithms/_result.py

Shared result container returned by all algorithm run() calls.
"""

from dataclasses import dataclass, field
import numpy as np
import json
import os
import csv
from datetime import datetime


@dataclass
class OptimizationResult:
    """
    Unified result returned by every algorithm's run() method.

    Fields present for all algorithms:
        best_bitstring:  most frequently measured / lowest cost bitstring.
        best_cost:       cost associated with best_bitstring.
        counts:          full measurement counts dict {bitstring: occurrences}.
        counts_history:  list of counts dict {bitstring: occurences} of each iterations.

    Fields present for variational algorithms (QAOA, VQE, FVQE):
        energy_history:  list of expectation values recorded each iteration.
        optimal_params:  final optimised parameter array (theta).

    Fields present for Grover:
        energy_history:  list of best costs found across minimum-finding iterations.
        optimal_params:  None (Grover has no continuous parameters).
    """

    best_bitstring: str
    best_cost: float
    counts: dict
    energy_history: list = field(default_factory=list)
    counts_history: list = field(default_factory=list)
    optimal_params: np.ndarray = None

    def __repr__(self):
        n_iter = len(self.energy_history)
        params = (
            f"optimal_params=array(shape={self.optimal_params.shape})"
            if self.optimal_params is not None
            else "optimal_params=None"
        )
        return (
            f"OptimizationResult(\n"
            f"  best_bitstring = '{self.best_bitstring}'\n"
            f"  best_cost      = {self.best_cost}\n"
            f"  counts         = {{{len(self.counts)} entries}}\n"
            f"  counts_history = [{n_iter} iterations]\n"
            f"  energy_history = [{n_iter} iterations]\n"
            f"  {params}\n"
            f")"
        )

    # Dans votre classe OptimizationResult (dans la lib)
    def to_csv(self, filepath: str, metadata: dict = None):
        """
        Export results as CSV.
        """
        row_data = metadata.copy() if metadata else {}

        now = datetime.now()
        row_data["date"] = now.strftime("%Y-%m-%d")
        row_data["time"] = now.strftime("%H:%M:%S")
        row_data["timestamp"] = now.timestamp()

        row_data["best_bitstring"] = self.best_bitstring
        row_data["best_cost"] = float(self.best_cost)
        row_data["counts"] = json.dumps(self.counts)
        row_data["counts_history"] = json.dumps(self.counts_history)
        row_data["energy_history"] = json.dumps(self.energy_history)

        if self.optimal_params is not None:
            row_data["optimal_params"] = json.dumps(self.optimal_params.tolist())
        else:
            row_data["optimal_params"] = json.dumps(None)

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
        cost:   primary scalar objective value (e.g. average cost,
                Hamiltonian expectation value). Used by all gradient-free
                and standard gradient-based optimizers.
        counts: raw measurement counts for this evaluation, if applicable.
        extra:  algorithm-specific auxiliary values not part of the common
                contract (e.g. FVQE's filtered value "filtered_F"). Consumed
                only by optimizers that know about them.
    """

    cost: float
    counts: dict = None
    extra: dict = field(default_factory=dict)
