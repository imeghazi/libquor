"""
quantum_or_lib/core/mixins/ilp.py

Interface mixin for problems solvable via Integer Linear Programming (ILP).

Inherit alongside QuantumOptimizationProblem to declare support
for classical exact solvers (e.g., using PuLP, Gurobi, or SCIP).

Example:

    class TSPProblem(QuantumOptimizationProblem, ILPMixin):
        def get_ilp_model(self):
            # import pulp
            # prob = pulp.LpProblem("TSP_Problem", pulp.LpMinimize)
            # ... define variables, constraints, and objective ...
            # return prob
"""

from abc import ABC, abstractmethod
from typing import Any
from quantum_or_lib.classical_solvers._base import BaseILPSolver
from quantum_or_lib.core.output import OutputLevel


class ILPMixin(ABC):
    """
    Interface for problems that support classical Integer Linear Programming.

    The problem must formulate the variables, objective function,
    and constraints required to solve it exactly using a classical solver.
    """

    @abstractmethod
    def get_ilp_model(self) -> Any:
        """
        Builds and returns the ILP model for the problem.

        Returns:
            The optimization model object (e.g., a pulp.LpProblem or
            gurobipy.Model) fully defined with variables, constraints,
            and an objective.
        """
        pass

    def solve_ilp(
        self,
        solver: BaseILPSolver = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        **kwargs,
    ) -> dict:
        """
        Solves the ILP model using the provided solver.
        Defaults to PuLPSolver with CBC if none provided.

        Args:
            solver: BaseILPSolver instance. Defaults to PuLPSolver.

        Returns:
            Standardised result dict from the solver.
        """
        if solver is None:
            from quantum_or_lib.classical_solvers.pulp_solver import PuLPSolver

            solver = PuLPSolver(**kwargs)

        model = self.get_ilp_model()
        result = solver.solve(model, output_level=output_level)

        # Decode and attach to result
        result["decoded"] = self.decode_ilp_solution(result["variables"])

        show_verbose = output_level != OutputLevel.COMPACT
        if show_verbose:
            print(f"Solution  : {self.format_ilp_solution(result['decoded'])}")

        return result

    def decode_ilp_solution(self, variables: dict) -> Any:
        """
        Decodes the raw variable dict into a domain-meaningful solution.
        Override in the problem class.

        Args:
            variables: dict mapping variable name (str) to value (float).

        Returns:
            Domain-specific solution object. Default returns variables as-is.
        """
        return variables

    def format_ilp_solution(self, decoded) -> str:
        """
        Returns a human-readable string for the decoded solution.
        Override in the problem class for prettier output.

        Args:
            decoded: output of decode_ilp_solution().

        Returns:
            Formatted string. Default uses str().
        """
        return str(decoded)
