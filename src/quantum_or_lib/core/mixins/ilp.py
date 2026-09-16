"""
quantum_or_lib/core/mixins/ilp.py

Interface mixin for problems solvable via Integer Linear Programming (ILP).

Inherit alongside QuantumOptimizationProblem to declare support
for classical exact solvers (e.g., using Pyomo, PuLP, Gurobi, or SCIP).

Example:

    class TSPProblem(QuantumOptimizationProblem, ILPMixin):
        def get_ilp_model(self):
            # import pyomo.environ as pyo
            # model = pyo.ConcreteModel()
            # ... define variables, constraints, and objective ...
            # return model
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
            The optimization model object (e.g., a pyomo.environ.ConcreteModel
            or gurobipy.Model) fully defined with variables, constraints,
            and an objective.
        """

    def solve_ilp(
        self,
        solver: BaseILPSolver = None,
        output_level: OutputLevel = OutputLevel.COMPACT,
        **kwargs,
    ) -> dict:
        """
        Solves the ILP model using the provided solver.
        Defaults to PyomoSolver with CBC if none provided.

        Args:
            solver: BaseILPSolver instance. Defaults to PyomoSolver.

        Returns:
            Standardised result dict from the solver.
        """
        if solver is None:
            from quantum_or_lib.classical_solvers.pyomo_solver import PyomoSolver

            solver = PyomoSolver(**kwargs)

        model = self.get_ilp_model()
        result = solver.solve(model, output_level=output_level)

        # Decode and attach to result
        result["decoded"] = self.decode_ilp_solution(result["variables"])
        result["is_opt"] = result.get("status") == "Optimal"

        show_verbose = output_level != OutputLevel.COMPACT
        if show_verbose:
            print(f"Solution  : {self.format_solution(result['decoded'])}")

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
