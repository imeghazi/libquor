# quantum_or_lib/classical_solvers/_base.py

from abc import ABC, abstractmethod
from quantum_or_lib.core.output import OutputLevel


class BaseILPSolver(ABC):
    @abstractmethod
    def solve(self, model, output_level: OutputLevel = OutputLevel.COMPACT) -> dict:
        """
        Solves an ILP model and returns a standardised result dict.

        Args:
            model: the backend-specific model object returned by get_ilp_model().

        Returns:
            Dict with keys:
                'status':    'optimal', 'infeasible', 'timeout', etc.
                'objective': float — optimal objective value.
                'variables': dict mapping variable name to value.
                'solve_time': float — wall time in seconds.
        """
        pass
