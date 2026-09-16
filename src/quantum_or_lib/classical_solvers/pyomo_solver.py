# quantum_or_lib/classical_solvers/pyomo_solver.py

from quantum_or_lib.classical_solvers._base import BaseILPSolver
from quantum_or_lib.core.output import OutputLevel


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
        self._solver_name = solver_name
        self._solver_instance = solver
        self._time_limit = time_limit

    def solve(self, model, output_level: OutputLevel = OutputLevel.COMPACT) -> dict:
        try:
            import pyomo.environ as pyo
        except ImportError:
            raise ImportError("pyomo is required. Install with: pip install pyomo")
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
        results = solver.solve(model, tee=show_debug, options=options or None)
        elapsed = time.time() - start

        status = self._standardize_status(results, pyo)
        objective = self._extract_objective_value(model, pyo)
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
        Maps Pyomo's TerminationCondition to the same status strings
        PuLPSolver produced (pulp.LpStatus values: "Optimal", "Infeasible",
        "Unbounded", "Undefined", "Not Solved"), so downstream code
        checking result["status"] == "Optimal" (e.g. TSPProblem.solve_ilp's
        is_opt) keeps working unmodified.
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
        {name: value} dict, matching PuLPSolver's `{v.name: v.varValue
        for v in model.variables()}` — indexed variables get PuLP-style
        flat names, e.g. "x[0,1]" -> "x_0_1", so decode_ilp_solution()
        implementations parsing variable names by convention keep working.
        Values that aren't set (solver didn't converge) come back as None.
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
