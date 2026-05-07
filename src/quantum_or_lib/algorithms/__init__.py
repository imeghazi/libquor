"""
quantum_or_lib/algorithms/

Quantum optimisation algorithms.

Available algorithms:
    Grover  — amplitude amplification / quantum minimum finding
    QAOA    — Quantum Approximate Optimisation Algorithm
    VQE     — Variational Quantum Eigensolver
    FVQE    — Filtering Variational Quantum Eigensolver

All algorithms return an OptimizationResult containing:
    best_bitstring, best_cost, counts, energy_history, optimal_params
"""

#from quantum_or_lib.algorithms.grover import Grover
#from quantum_or_lib.algorithms.qaoa import QAOA
#from quantum_or_lib.algorithms.vqe import VQE
from quantum_or_lib.algorithms.fvqe import FVQE
from quantum_or_lib.algorithms._result import OptimizationResult

__all__ = [
    "Grover",
    "QAOA",
    "VQE",
    "FVQE",
    "OptimizationResult",
]
