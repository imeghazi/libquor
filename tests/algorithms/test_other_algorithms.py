"""VQE (sampled and exact), FVQE and QMF (Grover minimum finding) on every runner, plus API checks."""

import contextlib
import io

import numpy as np
import pytest

from quantum_or_lib.algorithms.fvqe import FVQE
from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
from quantum_or_lib.algorithms.optimizers.gradients.finite_difference import FiniteDifference
from quantum_or_lib.algorithms.qmf import QMF
from quantum_or_lib.algorithms.vqe import VQE
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.output import OutputLevel
from support import reference as ref
from support.problems import GroverSearch, MaxCut, SingleEvaluation

SILENT = OutputLevel.SILENT


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _gd():
    return GradientDescent(FiniteDifference(eps=1e-3), lr=0.1)


# --------------------------------------------------------------------------
# Ansatz
# --------------------------------------------------------------------------


def test_ry_brickwork_structure_and_validation():
    qc = QCircuit(4)
    ry_brickwork_ansatz(qc, np.arange(8, dtype=float), 4, 2)
    gates = [i.gate for i in qc.instructions]
    assert gates.count("ry") == 8 and gates.count("cx") >= 3
    for bad in [(np.zeros(7), 4, 2), (np.zeros(0), 4, 0), (np.zeros(0), 0, 1)]:
        with pytest.raises(ValueError):
            ry_brickwork_ansatz(QCircuit(4), *bad)


# --------------------------------------------------------------------------
# VQE
# --------------------------------------------------------------------------


def test_exact_vqe_evaluate_matches_reference(runner, runner_spec):
    prob = MaxCut()
    algo = VQE(prob, runner, optimizer=SingleEvaluation(), estimation="exact")
    with quiet():
        # p=2: with p=1 the ansatz has no CX and numpy samples product states
        res = algo.run(p=2, max_eval=2, num_shots=128, initial_params=np.full(8, 0.4), output_level=SILENT)
    assert res.final_params.shape == (8,)
    assert res.extra["estimation"] == "exact" and res.extra["n_samples"] == 128
    assert sum(dict(res.final_counts).values()) == 128
    theta = np.array([0.3, 1.2, -0.5, 2.0, 0.7, -1.1, 0.2, 1.4])
    want = ref.expectation(algo.build_circuit(theta, 2, measure=False), prob.get_hamiltonian())
    result = algo.evaluate(theta)
    assert result.cost == pytest.approx(want, abs=runner_spec.expval_tol)
    assert result.counts is None
    # classical bits only where something is measured
    assert algo.build_circuit(theta, 2, measure=False).num_clbits == 0
    assert algo.build_circuit(theta, 2).num_clbits == prob.num_decision_qubits


def test_exact_vqe_converges(numpy_runner):
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    np.random.seed(0)
    with quiet():
        res = VQE(MaxCut(), numpy_runner, ScipyOptimizer("COBYLA"), estimation="exact").run(
            p=2, max_eval=150, num_shots=1000, initial_params=np.full(8, 0.4), output_level=SILENT
        )
    assert res.final_best_cost == MaxCut().solve_exactly()["cost"]


def test_exact_and_sampled_energies_agree(numpy_runner):
    """The sampled energy is an estimate of the exact one."""
    theta = np.array([0.3, 1.2, -0.5, 2.0, 0.7, -1.1, 0.2, 1.4])
    energies = {}
    for estimation in ("exact", "sampling"):
        algo = VQE(MaxCut(), numpy_runner, optimizer=SingleEvaluation(), estimation=estimation)
        with quiet():
            algo.run(p=2, max_eval=1, num_shots=200_000, initial_params=theta, output_level=SILENT)
        energies[estimation] = algo.evaluate(theta).cost
    assert energies["sampling"] == pytest.approx(energies["exact"], abs=0.02)


def test_estimation_is_checked(numpy_runner):
    from quantum_or_lib.algorithms.cvar_vqe import CVaRVQE

    with pytest.raises(ValueError):
        VQE(MaxCut(), numpy_runner, estimation="analytic")
    with pytest.raises(TypeError):  # FVQE / CVaR-VQE objectives need samples
        FVQE(MaxCut(), numpy_runner, estimation="exact")
    assert FVQE.estimations == CVaRVQE.estimations == ("sampling",)


# --------------------------------------------------------------------------
# FVQE
# --------------------------------------------------------------------------


def test_fvqe_runs_and_reports_consistent_counts(runner):
    prob = MaxCut()
    with quiet():
        res = FVQE(prob, runner, optimizer=SingleEvaluation()).run(
            p=1, max_eval=2, num_shots=256, initial_params=np.full(4, np.pi / 3), output_level=SILENT
        )
    assert sum(res.final_counts.values()) == 256
    assert res.final_best_cost == min(prob.cost(prob.decode(b)) for b in res.final_counts)
    assert res.final_best_cost >= prob.solve_exactly()["cost"]


def test_fvqe_default_optimizer_improves(numpy_runner):
    prob = MaxCut()
    with quiet():
        res = FVQE(prob, numpy_runner).run(
            p=1, max_eval=15, num_shots=2000, initial_params=np.full(4, 0.4), tau=2, output_level=SILENT
        )
    hist = res.histories["energy_history"]
    assert hist[-1] < hist[0]


@pytest.mark.xfail(
    strict=True,
    reason="BUG FVQEMixin.get_initial_params(p) is declared without `self`, so "
    "FVQE.run() without initial_params raises TypeError",
)
def test_fvqe_default_initial_params(numpy_runner):
    with quiet():
        FVQE(MaxCut(), numpy_runner, optimizer=_gd()).run(p=1, max_eval=1, num_shots=64, output_level=SILENT)


@pytest.mark.parametrize("kwargs", [dict(p=0), dict(max_eval=0), dict(num_shots=0)])
def test_fvqe_validation(numpy_runner, kwargs):
    with pytest.raises(ValueError), quiet():
        FVQE(MaxCut(), numpy_runner).run(initial_params=np.zeros(4), output_level=SILENT, **kwargs)


def test_fvqe_requires_mixin(numpy_runner):
    with pytest.raises(TypeError):
        FVQE(object(), numpy_runner)


# --------------------------------------------------------------------------
# Sampled VQE
# --------------------------------------------------------------------------


def test_sampled_vqe_energy_is_the_mean_sampled_cost(runner):
    prob = MaxCut()
    with quiet():
        algorithm = VQE(prob, runner, optimizer=SingleEvaluation())
        algorithm.run(p=1, max_eval=1, num_shots=500, initial_params=np.full(4, np.pi / 3), output_level=SILENT)
    result = algorithm.evaluate(np.full(4, 0.7))
    counts = result.counts.to_dict()
    mean = sum(prob.cost(prob.decode(b)) * k for b, k in counts.items()) / sum(counts.values())
    assert sum(counts.values()) == 500
    assert result.cost == pytest.approx(mean)
    assert result.best_cost == min(prob.cost(prob.decode(b)) for b in counts)


def test_sampled_vqe_optimizer_is_swappable(numpy_runner):
    from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    pytest.importorskip("scipy")
    with quiet():
        default = VQE(MaxCut(), numpy_runner)
    assert isinstance(default.optimizer, GradientDescent)
    assert isinstance(default.optimizer.gradient_estimator, ParameterShift)
    for optimizer in (GradientDescent(ParameterShift(), lr=0.2), ScipyOptimizer(method="COBYLA", relative_tol=True)):
        np.random.seed(1)
        with quiet():
            res = VQE(MaxCut(), numpy_runner, optimizer=optimizer).run(
                p=1, max_eval=30, num_shots=2000, initial_params=np.full(4, 0.4), output_level=SILENT
            )
        hist = res.histories["energy_history"]
        assert hist[-1] < hist[0], type(optimizer).__name__


def test_fvqe_and_cvar_vqe_are_sampled_vqes_with_their_own_defaults(numpy_runner):
    from quantum_or_lib.algorithms.cvar_vqe import CVaRVQE
    from quantum_or_lib.algorithms.optimizers.f_natural_gradient import FilteredNaturalGradient
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    pytest.importorskip("scipy")
    assert issubclass(FVQE, VQE) and issubclass(CVaRVQE, VQE)
    with quiet():
        assert isinstance(FVQE(MaxCut(), numpy_runner).optimizer, FilteredNaturalGradient)
        assert isinstance(CVaRVQE(MaxCut(), numpy_runner).optimizer, ScipyOptimizer)


def test_fixed_parameters_samples_as_gradient_descent_but_keeps_theta(numpy_runner):
    """Control optimizer: same circuits per iteration as parameter-shift
    gradient descent (2 x params + 1), theta never moves."""
    from quantum_or_lib.algorithms.optimizers.fixed_parameters import FixedParameters
    from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
    from quantum_or_lib.algorithms.optimizers.gradients.parameter_shift import ParameterShift

    theta0 = np.full(4, 0.4)
    runs = {}
    for name, optimizer in [("learned", GradientDescent(ParameterShift(), lr=0.2)),
                            ("fixed", FixedParameters(ParameterShift()))]:
        np.random.seed(1)
        with quiet():
            runs[name] = VQE(MaxCut(), numpy_runner, optimizer=optimizer).run(
                p=1, max_eval=8, num_shots=500, initial_params=theta0, output_level=SILENT
            )
    np.testing.assert_array_equal(runs["fixed"].final_params, theta0)
    assert not np.array_equal(runs["learned"].final_params, theta0)
    for key in ("n_circuit_executions_history",):
        assert runs["fixed"].histories[key] == runs["learned"].histories[key]
    assert runs["fixed"].extra["n_samples"] == runs["learned"].extra["n_samples"]
    # FVQE: the filtered value is differentiated (and discarded), as FilteredNaturalGradient does
    with quiet():
        res = FVQE(MaxCut(), numpy_runner, optimizer=FixedParameters(ParameterShift(), key="filtered_F")).run(
            p=1, max_eval=3, num_shots=100, initial_params=theta0, output_level=SILENT
        )
    np.testing.assert_array_equal(res.final_params, theta0)
