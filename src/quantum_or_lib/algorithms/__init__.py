"""
quantum_or_lib/algorithms/

Quantum optimisation algorithms.

Available algorithms:
    QMF     — Quantum Minimum Finding (Dürr-Hoyer, Grover-based)
    QAOA    — Quantum Approximate Optimisation Algorithm
    VQE     — Variational Quantum Eigensolver
    FVQE    — Filtering Variational Quantum Eigensolver
    SampledVQE — sampling-based VQE (mean sampled cost)
    CVaRVQE — sampling-based VQE with a CVaR objective

All algorithms return an OptimizationResult containing:
    final_best_bitstring, final_best_cost, final_counts, histories,
    final_params, extra
"""

from quantum_or_lib.algorithms.qmf import QMF
from quantum_or_lib.algorithms.qaoa import QAOA
from quantum_or_lib.algorithms.vqe import VQE
from quantum_or_lib.algorithms.fvqe import FVQE
from quantum_or_lib.algorithms.sampled_vqe import SampledVQE
from quantum_or_lib.algorithms.cvar_vqe import CVaRVQE
from quantum_or_lib.algorithms._result import OptimizationResult

__all__ = [
    "QMF",
    "QAOA",
    "VQE",
    "FVQE",
    "SampledVQE",
    "CVaRVQE",
    "OptimizationResult",
]
