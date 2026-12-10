"""
quantum_or_lib/algorithms/cvar_vqe.py

Sampling-based VQE with a CVaR objective.

Reference: Barkoutsos et al. (2020) — "Improving Variational Quantum
Optimization using CVaR", Quantum 4, 256.

The objective at theta is the CVaR_alpha of the sampled costs: the mean of
the lowest alpha fraction of the shots (alpha = 1 gives the plain sampled
VQE energy). Costs are computed classically from the decoded bitstrings, as
in VQE, so any problem implementing FVQEMixin (any encoding, ansatz
and initial parameters) works unchanged; only the objective and the default
optimizer (gradient-free COBYLA) differ from VQE.

    from quantum_or_lib.algorithms import CVaRVQE

    algorithm = CVaRVQE(problem, runner, alpha=0.1)
    result = algorithm.run(p=1, max_eval=500, num_shots=200)
"""

import numpy as np

from quantum_or_lib.algorithms._result import EvalResult
from quantum_or_lib.algorithms.vqe import VQE
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer


def cvar(costs: np.ndarray, weights: np.ndarray, alpha: float) -> float:
    """
    CVaR_alpha of a weighted sample: the mean of its lowest alpha fraction.

    Args:
        costs:   cost of each distinct outcome.
        weights: number of shots of each outcome.
        alpha:   fraction in (0, 1].

    Returns:
        The weighted mean of the lowest ceil(alpha * shots) shots (the last
        outcome kept is counted partially if needed).
    """
    order = np.argsort(costs, kind="stable")
    costs, weights = np.asarray(costs, float)[order], np.asarray(weights, float)[order]
    budget = max(1.0, np.ceil(alpha * weights.sum()))
    taken = np.minimum(weights, np.maximum(0.0, budget - np.concatenate(([0.0], np.cumsum(weights)[:-1]))))
    return float((costs * taken).sum() / taken.sum())


class CVaRVQE(VQE):
    """
    VQE minimising the CVaR_alpha of the sampled costs.

    Same circuit, ansatz, initial parameters, histories and extra
    (stop_reason, n_samples, n_cost_evals) as VQE; energy_history holds the
    CVaR objective of each evaluation and extra of each evaluation the plain
    mean cost. One optimizer iteration is one objective evaluation (one
    circuit execution) with COBYLA, so max_eval bounds the evaluations.
    """

    #: The CVaR of the samples needs samples.
    estimations = ("sampling",)

    def __init__(self, problem, runner, optimizer=None, alpha: float = 0.1):
        """
        Args:
            problem:   problem implementing FVQEMixin.
            runner:    runner used to execute circuits.
            optimizer: parameter optimizer. Defaults to COBYLA (ScipyOptimizer)
                       with the relative plateau check, so tol / patience /
                       plateau mean the same as for FVQE.
            alpha:     CVaR fraction in (0, 1]; 1 is the plain sampled VQE.

        Raises:
            ValueError: if alpha is not in (0, 1].
        """
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
        self.alpha = alpha
        super().__init__(problem, runner, optimizer=optimizer)

    def _default_optimizer(self):
        """COBYLA with the relative plateau check."""
        return ScipyOptimizer(method="COBYLA", relative_tol=True)

    def _result(self, counts, costs: np.ndarray) -> EvalResult:
        """
        EvalResult of one point (sampled as in VQE._sample): cost =
        CVaR_alpha of the costs, best_cost = the lowest sampled cost, the
        counts and extra["mean_cost"] = the plain mean cost.
        """
        weights = counts.occ.astype(float)
        return EvalResult(
            cost=cvar(costs, weights, self.alpha),
            best_cost=float(costs.min()),
            counts=counts,
            extra={"mean_cost": float((costs * weights).sum() / weights.sum())},
        )

    def run(self, *args, tau: int | None = None, **kwargs):
        """
        VQE.run with the CVaR objective. `tau` (FVQE's filter order)
        has no effect here and is accepted only so both share their run kwargs.
        """
        return super().run(*args, **kwargs)
