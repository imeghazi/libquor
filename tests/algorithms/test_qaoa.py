import contextlib
import io

import numpy as np
import pytest

from quantum_or_lib.algorithms.optimizers.gradient_descent import GradientDescent
from quantum_or_lib.algorithms.optimizers.gradients.finite_difference import FiniteDifference
from quantum_or_lib.algorithms.qaoa import QAOA
from quantum_or_lib.core.output import OutputLevel
from support import reference as ref
from support.problems import MaxCut, PickOne, SingleEvaluation

SILENT = OutputLevel.SILENT


def _quiet_run(algo, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return algo.run(output_level=SILENT, **kw)


def _cheap_optimizer():
    """A few deterministic steps: these tests check correctness, not convergence."""
    return GradientDescent(FiniteDifference(eps=1e-3), lr=0.1)


def _bound(qc, theta, p):
    return {f"gamma_{i}": theta[i] for i in range(p)} | {f"beta_{i}": theta[p + i] for i in range(p)}


# --------------------------------------------------------------------------
# Circuit construction (runner independent)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("problem_cls", [MaxCut, PickOne])
def test_layer_is_cost_then_mixer_evolution(numpy_runner, problem_cls):
    prob = problem_cls()
    qc = QAOA(prob, numpy_runner).build_circuit(p=2)
    g, b = [0.4, -0.7], [1.1, 0.3]
    params = {"gamma_0": g[0], "gamma_1": g[1], "beta_0": b[0], "beta_1": b[1]}
    psi = ref.statevector(type(prob).get_qaoa_state_preparation(prob))
    cost = ref.hamiltonian_matrix(prob.get_cost_hamiltonian())
    for layer in range(2):
        psi = ref.expm_hermitian(cost, g[layer]) @ psi
        for c, s in prob.get_mixer_hamiltonian():  # applied term by term, in order
            psi = ref.expm_hermitian(c * ref.pauli_matrix(s), b[layer]) @ psi
    got = ref.statevector(qc, params)
    assert abs(np.vdot(psi, got)) == pytest.approx(1.0, abs=1e-10)


def test_build_circuit_measures_decision_qubits(numpy_runner):
    qc = QAOA(MaxCut(), numpy_runner).build_circuit(p=1)
    meas = [i for i in qc.instructions if i.gate == "measure"]
    assert [(m.qubits[0], m.clbits[0]) for m in meas] == [(q, q) for q in range(4)]
    assert qc.parameters() == {"gamma_0", "beta_0"}


# --------------------------------------------------------------------------
# On every runner
# --------------------------------------------------------------------------


def test_evaluate_matches_reference_energy(runner, runner_spec):
    prob = MaxCut()
    algo = QAOA(prob, runner, optimizer=SingleEvaluation())
    _quiet_run(algo, p=1, max_eval=2, num_shots=64)
    qc = algo.build_circuit(p=1)
    for theta in ([0.3, 0.9], [1.7, -0.4]):
        got = algo.evaluate(np.array(theta)).cost
        want = ref.expectation(qc, prob.get_cost_hamiltonian(), _bound(qc, theta, 1))
        assert got == pytest.approx(want, abs=runner_spec.expval_tol)


def test_xy_mixer_keeps_samples_feasible(runner):
    """The XY mixer preserves the one-hot subspace for any angles, on any backend."""
    prob = PickOne()
    algo = QAOA(prob, runner, optimizer=SingleEvaluation())
    res = _quiet_run(algo, p=2, max_eval=2, num_shots=500, initial_params=np.array([0.8, 1.9, 0.6, 1.2]))
    assert sum(res.final_counts.values()) == 500
    assert all(prob.is_feasible(b) for b in res.final_counts)
    assert prob.is_feasible(res.final_best_bitstring)
    assert res.final_best_cost == min(prob.cost(prob.decode(b)) for b in res.final_counts)


def test_non_diagonal_cost_hamiltonian(runner, runner_spec):
    """General Pauli cost terms: evolution and energy must match the reference."""

    class Transverse(MaxCut):
        def get_cost_hamiltonian(self):
            return super().get_cost_hamiltonian() + [(0.6, "XIIY"), (-0.4, "IYXI")]

    prob = Transverse()
    algo = QAOA(prob, runner, optimizer=SingleEvaluation())
    if not runner_spec.nondiagonal:
        with pytest.raises(ValueError, match="non-diagonal"):
            _quiet_run(algo, p=1, max_eval=1, num_shots=64)
        return
    _quiet_run(algo, p=1, max_eval=1, num_shots=64)
    qc = algo.build_circuit(p=1)
    theta = [0.5, 0.8]
    want = ref.expectation(qc, prob.get_cost_hamiltonian(), _bound(qc, theta, 1))
    assert algo.evaluate(np.array(theta)).cost == pytest.approx(want, abs=runner_spec.expval_tol)


# --------------------------------------------------------------------------
# Optimisation quality and API (numpy)
# --------------------------------------------------------------------------


def test_finds_maxcut_optimum(numpy_runner):
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    prob = MaxCut()
    res = _quiet_run(QAOA(prob, numpy_runner, ScipyOptimizer("COBYLA")), p=2, max_eval=80, num_shots=2000)
    assert res.final_best_cost == prob.solve_exactly()["cost"] == 2
    assert len(res.histories["energy_history"]) <= 80
    assert res.final_params.shape == (4,)


def test_xy_qaoa_finds_lightest_item(numpy_runner):
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    res = _quiet_run(QAOA(PickOne(), numpy_runner, ScipyOptimizer("COBYLA")), p=2, max_eval=80, num_shots=2000)
    assert res.final_best_bitstring == "0100"
    assert res.final_counts.get("0100", 0) > 0.5 * 2000


@pytest.mark.parametrize("kwargs", [dict(p=0), dict(num_shots=0), dict(max_eval=0)])
def test_run_validation(numpy_runner, kwargs):
    with pytest.raises(ValueError):
        _quiet_run(QAOA(MaxCut(), numpy_runner), **kwargs)


def test_requires_qaoa_mixin(numpy_runner):
    with pytest.raises(TypeError):
        QAOA(object(), numpy_runner)


@pytest.mark.parametrize(
    "bad",
    [[(1.0, "ZZ")], [(1.0, "ZZZQ")], [(1.0, "XY", 0, 1)]],
    ids=["wrong-length", "bad-char", "legacy-4-tuple"],
)
def test_malformed_mixer_is_rejected(numpy_runner, bad):
    class Bad(MaxCut):
        def get_mixer_hamiltonian(self):
            return bad

    with pytest.raises(ValueError):
        _quiet_run(QAOA(Bad(), numpy_runner), p=1, max_eval=1)


def test_warns_on_non_commuting_cost(numpy_runner, capsys):
    class NC(MaxCut):
        def get_cost_hamiltonian(self):
            return [(1.0, "ZIII"), (0.5, "XIII")]

    QAOA(NC(), numpy_runner, _cheap_optimizer()).run(p=1, max_eval=1, num_shots=10, output_level=OutputLevel.COMPACT)
    assert "do not commute" in capsys.readouterr().out
    QAOA(NC(), numpy_runner, _cheap_optimizer()).run(p=1, max_eval=1, num_shots=10, output_level=SILENT)
    assert capsys.readouterr().out == ""


def test_debug_reports_mixer_exactness(numpy_runner, capsys):
    QAOA(PickOne(), numpy_runner, _cheap_optimizer()).run(p=1, max_eval=1, num_shots=10, output_level=OutputLevel.DEBUG)
    out = capsys.readouterr().out
    assert "Mixer exact       : no (Trotter step" in out
    assert "Cost diagonal     : True" in out
