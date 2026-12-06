"""VQE, FVQE and QMF (Grover minimum finding) on every runner, plus API checks."""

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


def test_vqe_evaluate_matches_reference(runner, runner_spec):
    prob = MaxCut()
    algo = VQE(prob, runner, ry_brickwork_ansatz, optimizer=SingleEvaluation())
    with quiet():
        # p=2: with p=1 the ansatz has no CX and numpy samples product states
        res = algo.run(p=2, max_eval=2, num_shots=128, output_level=SILENT)
    assert res.final_params.shape == (8,)
    theta = np.array([0.3, 1.2, -0.5, 2.0, 0.7, -1.1, 0.2, 1.4])
    want = ref.expectation(algo.build_circuit(theta, 2), prob.get_hamiltonian())
    assert algo.evaluate(theta).cost == pytest.approx(want, abs=runner_spec.expval_tol)


def test_vqe_converges(numpy_runner):
    pytest.importorskip("scipy")
    from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

    with quiet():
        res = VQE(MaxCut(), numpy_runner, ry_brickwork_ansatz, ScipyOptimizer("COBYLA")).run(
            p=2, max_eval=150, num_shots=1000, output_level=SILENT
        )
    assert res.final_best_cost == MaxCut().solve_exactly()["cost"]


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
# QMF (Grover minimum finding)
# --------------------------------------------------------------------------


def test_grover_oracle_flips_only_states_below_threshold():
    prob = GroverSearch()
    oracle = prob.get_grover_oracle(threshold=3)
    for x in range(8):
        b = format(x, "03b")
        bits = [int(c) for c in b] + [0, 0]
        out = ref.classical_run(oracle, bits)
        assert out[4] == int(prob.cost(b) < 3), b
        assert out[3] == 0  # ancilla restored


def test_qmf_finds_minimum(runner):
    # Threshold 2 marks 2 of 8 states, the regime where Grover amplification
    # works. (From threshold 8 every state is marked; QMF then keeps the most
    # frequent outcome instead of a random sample and can stall: see notes.)
    prob = GroverSearch()
    with quiet():
        res = QMF(prob, runner, GroverSearch.feasibility).run(initial_threshold=2, num_shots=200)
    assert prob.decode(res.final_best_bitstring) == "101"
    assert res.final_best_cost == 0
    assert res.histories["energy_history"][-1] == 0
    assert res.histories["energy_history"] == sorted(res.histories["energy_history"], reverse=True)


def test_qmf_validation(numpy_runner):
    with pytest.raises(ValueError), quiet():
        QMF(GroverSearch(), numpy_runner, GroverSearch.feasibility).run(num_shots=0)
