# quantum_or_lib/classical_solvers/pulp_solver.py

from quantum_or_lib.classical_solvers._base import BaseILPSolver
from quantum_or_lib.core.output import OutputLevel


class PuLPSolver(BaseILPSolver):
    def __init__(self, solver=None, time_limit=None):
        self._solver_instance = solver
        self._time_limit = time_limit

    def solve(self, model, output_level: OutputLevel = OutputLevel.COMPACT) -> dict:
        try:
            import pulp
        except ImportError:
            raise ImportError("pulp is required. Install with: pip install pulp")
        import time

        show_verbose = output_level != OutputLevel.COMPACT
        show_debug = output_level == OutputLevel.DEBUG

        # CBC msg=1 prints solver log, msg=0 suppresses it
        solver = self._solver_instance or pulp.PULP_CBC_CMD(
            msg=1 if show_debug else 0,
            timeLimit=self._time_limit,
        )

        print("\n[PuLP — CBC solver]")
        if show_verbose:
            if self._time_limit:
                print(f"Time limit: {self._time_limit}s")

        start = time.time()
        model.solve(solver)
        elapsed = time.time() - start

        result = {
            "status": pulp.LpStatus[model.status],
            "objective": pulp.value(model.objective),
            "variables": {v.name: v.varValue for v in model.variables()},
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
