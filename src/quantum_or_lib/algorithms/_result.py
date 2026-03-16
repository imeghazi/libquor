"""
quantum_or_lib/algorithms/_result.py

Shared result container returned by all algorithm run() calls.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class OptimizationResult:
    """
    Unified result returned by every algorithm's run() method.

    Fields present for all algorithms:
        best_bitstring:  most frequently measured / lowest cost bitstring.
        best_cost:       cost associated with best_bitstring.
        counts:          full measurement counts dict {bitstring: occurrences}.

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
            f"  energy_history = [{n_iter} iterations]\n"
            f"  {params}\n"
            f")"
        )
