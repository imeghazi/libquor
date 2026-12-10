"""
quantum_or_lib/algorithms/fvqe.py

Filtering VQE (Amaro et al., 2022): VQE whose objective is the
filtered value F = mean of cost^(-tau) over the shots, optimised by
default with the filtered natural gradient and parameter-shift gradients.
Circuit, batched sampling and run loop are VQE's.
"""

import numpy as np

from quantum_or_lib.algorithms._result import EvalResult
from quantum_or_lib.algorithms.optimizers.f_natural_gradient import (
    FilteredNaturalGradient,
)
from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import (
    ParameterShift,
)
from quantum_or_lib.algorithms.vqe import VQE, _mean_cost
from quantum_or_lib.runners._base import Counts


class FVQE(VQE):
    """
    FVQE with parameter shift rule gradients and natural gradient learning rate.

    energy_history holds the mean sampled cost of each iteration, and the
    EvalResult of each point extra["filtered_F"], the objective the default
    optimizer (FilteredNaturalGradient) differentiates.
    """

    #: The filtered objective needs samples.
    estimations = ("sampling",)

    def __init__(self, problem, runner, optimizer=None):
        """
        Args:
            problem:   problem implementing FVQEMixin.
            runner:    runner used to execute circuits.
            optimizer: parameter optimizer. Defaults to FilteredNaturalGradient
                       with parameter-shift gradients.

        Raises:
            TypeError: if the problem does not implement FVQEMixin.
        """
        super().__init__(problem, runner, optimizer=optimizer)
        # Set per-run by run(), read by evaluate().
        self._tau = None

    def _default_optimizer(self):
        """Filtered natural gradient with parameter-shift gradients."""
        return FilteredNaturalGradient(ParameterShift())

    def _result(self, counts: Counts, costs: np.ndarray) -> EvalResult:
        """
        EvalResult of one point: VQE's (mean cost, best cost, counts)
        and extra["filtered_F"] = mean of cost^(-tau) over the shots.
        """
        occ = counts.occ
        return EvalResult(
            cost=_mean_cost(occ, costs, self._num_shots),
            best_cost=costs.min(),
            counts=counts,
            extra={"filtered_F": _filtered_F(occ, costs, self._tau, self._num_shots)},
        )

    def _log_line(self, result: EvalResult) -> str:
        """Verbose line printed after each iteration."""
        return f"    F={result.extra['filtered_F']:.6f}"

    def _describe(self) -> str:
        """Filter order, printed in verbose mode."""
        return f"  |  tau: {self._tau}"

    def run(self, *args, tau: int | None = None, **kwargs):
        """
        VQE.run with the filter order set first.

        Args:
            tau:      filter order. Defaults to problem.get_filter_order().
            **kwargs: VQE.run arguments (p, max_eval, num_shots,
                      initial_params, ansatz, state_prep, optimizer,
                      output_level, tol, patience, min_iterations, plateau).
        """
        self._tau = tau if tau is not None else self.problem.get_filter_order()
        return super().run(*args, **kwargs)


def _filtered_F(occ: np.ndarray, costs: np.ndarray, tau: int, shots: int) -> float:
    """Mean of cost^(-tau) over the shots."""
    # c ** -tau with Python floats (C pow), as the former loop did on numpy
    # scalars; numpy's array power may round differently.
    powered = np.array([c ** (-tau) for c in costs.tolist()])
    return np.cumsum(occ * powered)[-1] / shots
