"""
quantum_or_lib/classical_solvers/pyomo_solver.py

ILP solver backed by Pyomo (HiGHS, CBC, GLPK, Gurobi, SCIP...).
"""

from quantum_or_lib.classical_solvers._base import BaseILPSolver
from quantum_or_lib.core.output import OutputLevel
from quantum_or_lib.utils.optional import require


class PyomoSolver(BaseILPSolver):
    """
    ILP solver backed by Pyomo.

    Args:
        solver_name:     name of the Pyomo-registered solver executable,
                         e.g. "cbc", "glpk", "gurobi", "appsi_highs".
                         Defaults to "scip".
        solver:          pre-built pyomo SolverFactory instance. If given,
                         `solver_name` is ignored.
        time_limit:      wall-clock time limit in seconds, translated to
                         the right option name per solver_name (cbc: "sec",
                         glpk: "tmlim", gurobi/highs: "TimeLimit"/"time_limit").
                         None means no limit.
    """

    # Solver-specific option name for a wall-clock time limit.
    _TIME_LIMIT_OPTION = {
        "cbc": "sec",
        "glpk": "tmlim",
        "gurobi": "TimeLimit",
        "gurobi_persistent": "TimeLimit",
        "appsi_highs": "time_limit",
        "highs": "time_limit",
        "scip_direct": "_timelimit",
    }

    def __init__(self, solver_name: str = "appsi_highs", solver=None, time_limit=None):
        """Store the solver configuration; see the class docstring for the arguments."""
        self._solver_name = solver_name
        self._solver_instance = solver
        self._time_limit = time_limit

    def solve(self, model, output_level: OutputLevel = OutputLevel.COMPACT) -> dict:
        """
        Solve a Pyomo model.

        Args:
            model:        pyomo ConcreteModel, as returned by the problem's get_ilp_model().
            output_level: console verbosity (VERBOSE/DEBUG also show solver output).

        Returns:
            Dict with 'status', 'objective', 'variables' and 'solve_time'
            (see BaseILPSolver.solve).

        Raises:
            ImportError: if pyomo is not installed.
        """
        pyo = require("pyomo.environ", "ilp", feature="PyomoSolver")
        import time

        show_verbose = output_level != OutputLevel.COMPACT
        show_debug = output_level == OutputLevel.DEBUG

        solver = self._solver_instance or pyo.SolverFactory(self._solver_name)

        options = {}
        if self._time_limit is not None:
            opt_name = self._TIME_LIMIT_OPTION.get(self._solver_name)
            if opt_name:
                options[opt_name] = self._time_limit

        print(f"\n[Pyomo — {self._solver_name} solver]")
        if show_verbose and self._time_limit:
            print(f"Time limit: {self._time_limit}s")

        start = time.time()
        # load_solutions=False: some interfaces (appsi_highs) raise on an
        # infeasible model instead of reporting it; load what was found.
        results = solver.solve(model, tee=show_debug, options=options or None, load_solutions=False)
        elapsed = time.time() - start
        has_solution = len(getattr(results, "solution", ())) > 0
        if has_solution:
            model.solutions.load_from(results)

        status = self._standardize_status(results, pyo)
        objective = self._extract_objective_value(model, pyo) if has_solution else None
        variables = self._extract_variables(model)

        result = {
            "status": status,
            "objective": objective,
            "variables": variables,
            "solve_time": elapsed,
        }

        print(f"Objective : {result['objective']}")
        if show_verbose:
            print(f"Status    : {result['status']}")
            print(f"Solve time: {elapsed:.4f}s")
        if show_debug:
            for name, val in result["variables"].items():
                if val is not None and round(val) == 1:
                    print(f"  {name} = {val}")

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _standardize_status(self, results, pyo) -> str:
        """
        Maps Pyomo's TerminationCondition to a small set of canonical status
        strings ("Optimal", "Infeasible", "Unbounded", "Undefined",
        "Not Solved"), so downstream code checking result["status"] == "Optimal"
        (e.g. a problem's solve_ilp is_opt check) keeps working unmodified.
        """
        from pyomo.opt import TerminationCondition as TC

        condition = results.solver.termination_condition
        mapping = {
            TC.optimal: "Optimal",
            TC.infeasible: "Infeasible",
            TC.unbounded: "Unbounded",
            TC.infeasibleOrUnbounded: "Infeasible",
            TC.maxTimeLimit: "Not Solved",
            TC.maxIterations: "Not Solved",
            TC.other: "Undefined",
        }
        return mapping.get(condition, "Undefined")

    def _extract_objective_value(self, model, pyo):
        """Reads the value of the model's (single, active) Objective."""
        for obj in model.component_objects(pyo.Objective, active=True):
            return pyo.value(obj)
        return None

    def _extract_variables(self, model) -> dict:
        """
        Flattens every active Var component (scalar or indexed) into a
        {name: value} dict. Indexed variables get flat names, e.g.
        "x[0,1]" -> "x_0_1", so decode_ilp_solution() implementations parsing
        variable names by convention keep working. Values that aren't set (the
        solver didn't converge) come back as None.
        """
        import pyomo.environ as pyo

        variables = {}
        for var in model.component_objects(pyo.Var, active=True):
            for index in var:
                v = var[index]
                if index is None:
                    name = var.name
                elif isinstance(index, tuple):
                    name = f"{var.name}_" + "_".join(str(i) for i in index)
                else:
                    name = f"{var.name}_{index}"
                variables[name] = pyo.value(v, exception=False)
        return variables
