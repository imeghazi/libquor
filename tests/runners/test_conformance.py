"""
Backend conformance: every runner must agree with the reference simulator
(tests/support/reference.py) on the same QCircuit IR.

Run for one backend with:  pytest -m runner --runners=<name>
"""

import numpy as np
import pytest

from quantum_or_lib.arithmetic import adders
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.primitives.mixers import xy_mixer
from quantum_or_lib.primitives.pauli_evolution import pauli_evolution
from support import reference as ref
from support.reference import read_int, write_int

_FULL_REGISTER = (
    "BUG counts keyed by every qubit (qubit order) instead of by classical bit; "
    "differs from Aer/IBM whenever not all qubits are measured"
)
# {test name: {runner: reason}} -- strict xfails: fixing the bug makes the
# test XPASS and fail, as a reminder to delete the entry.
KNOWN_BUGS = {
    "test_measured_subset_keys_follow_clbits": {
        "numpy": _FULL_REGISTER,
        "numpy_sparse": _FULL_REGISTER,
        "myqlm": _FULL_REGISTER,
        "matcha": _FULL_REGISTER,
        "pennylane": "BUG counts keyed by measured wires in qubit order, ignoring the clbit mapping",
    },
}


@pytest.fixture(autouse=True)
def _known_runner_bugs(request):
    name = request.node.originalname
    runner_name = request.node.callspec.params.get("runner_name") if hasattr(request.node, "callspec") else None
    reason = KNOWN_BUGS.get(name, {}).get(runner_name)
    if reason:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))



def _generic_prep(qc, qubits, seed=0):
    """Non-symmetric product state so every gate acts non-trivially."""
    rng = np.random.default_rng(seed)
    for q in qubits:
        qc.ry(rng.uniform(0.3, 2.8), q)
        qc.rz(rng.uniform(0.3, 2.8), q)


def _apply(name, qc):
    """Apply gate `name` once on a 7-qubit circuit (qubits 0..4 data, 5..6 ancillas)."""
    {
        "h": lambda: qc.h(1),
        "x": lambda: qc.x(1),
        "y": lambda: qc.y(1),
        "z": lambda: qc.z(1),
        "rx": lambda: qc.rx(0.83, 1),
        "ry": lambda: qc.ry(-1.21, 1),
        "rz": lambda: qc.rz(2.17, 1),
        "p": lambda: qc.p(0.71, 1),
        "cx": lambda: qc.cx(2, 0),
        "cp": lambda: qc.cp(1.13, 0, 3),
        "swap": lambda: qc.swap(0, 3),
        "ccx": lambda: qc.ccx(3, 0, 2),
        "cswap": lambda: qc.cswap(2, 0, 3),
        "mcx2": lambda: qc.mcx([0, 2], 1),
        "mcx3": lambda: qc.mcx([0, 1, 3], 2, ancillas=[5]),
        "mcx4": lambda: qc.mcx([0, 1, 2, 3], 4, ancillas=[5, 6]),
    }[name]()


GATES = ["h", "x", "y", "z", "rx", "ry", "rz", "p", "cx", "cp", "swap", "ccx", "cswap", "mcx2", "mcx3", "mcx4"]


def _gate_circuit(name, basis):
    """prep -> gate -> basis change (makes relative phases observable) -> measure all."""
    qc = QCircuit(7, 7)
    _generic_prep(qc, range(5))
    _apply(name, qc)
    for q in range(5):
        if basis == "x":
            qc.h(q)
        elif basis == "y":
            qc.rx(np.pi / 2, q)
    qc.measure_all()
    return qc


@pytest.mark.parametrize("basis", ["z", "x", "y"])
@pytest.mark.parametrize("gate", GATES)
def test_gate_matches_reference(runner, runner_spec, gate, basis):
    qc = _gate_circuit(gate, basis)
    counts = runner.execute(qc, runner_spec.shots)
    assert sum(counts.values()) == runner_spec.shots
    assert ref.tvd(counts, ref.measured_distribution(qc)) < runner_spec.tvd_tol


def test_bit_order_is_qubit0_leftmost(runner):
    qc = QCircuit(3, 3)
    qc.x(0)
    qc.measure_all()
    assert runner.execute(qc, 100) == {"100": 100}


def test_measured_subset_keys_follow_clbits(runner, runner_spec):
    """
    Counts keys must have one character per classical bit, clbit 0 leftmost,
    whatever qubits feed them (contract of QAOA/FVQE/QMF which measure only the
    decision qubits).
    """
    qc = QCircuit(3, 2)
    qc.x(0)
    qc.x(1)
    qc.measure(0, 1)  # qubit 0 (=1) -> clbit 1
    qc.measure(2, 0)  # qubit 2 (=0) -> clbit 0
    assert runner.execute(qc, 50) == {"01": 50}


def test_unmeasured_ancilla_restored_by_mcx(runner):
    qc = QCircuit(6, 6)
    for q in (0, 1, 2):
        qc.x(q)
    qc.mcx([0, 1, 2], 3, ancillas=[4, 5])
    qc.measure_all()
    assert runner.execute(qc, 50) == {"111100": 50}


@pytest.mark.parametrize("on", [0, 1])
def test_mcx_without_ancillas_is_applied_by_the_runner(runner, on):
    # Many controls, no ancilla: the runner decides how to apply it.
    n = 7
    qc = QCircuit(n + 1, n + 1)
    for q in range(n):
        if on or q:
            qc.x(q)
    qc.mcx(list(range(n)), n)
    qc.measure_all()
    expected = ("1" if on else "0") + "1" * (n - 1) + str(on)
    assert runner.execute(qc, 50) == {expected: 50}


def test_mcx_with_no_control_is_x(runner):
    qc = QCircuit(2, 2)
    qc.mcx([], 1)
    qc.measure_all()
    assert runner.execute(qc, 50) == {"01": 50}


@pytest.mark.parametrize("x, y", [(0, 0), (3, 2), (1, 3), (2, 2)])
def test_adder_on_basis_states(runner, x, y):
    n = 2
    c, a, b = adders._layout(n)
    qc = QCircuit(2 * n + 2, 2 * n + 2)
    bits = [0] * qc.num_qubits
    write_int(bits, a, x)
    write_int(bits, b, y)
    for q, v in enumerate(bits):
        if v:
            qc.x(q)
    qc.append(adders.add(n), list(range(2 * n + 2)))
    qc.measure_all()
    counts = runner.execute(qc, 20)
    (key,) = counts
    out = [int(ch) for ch in key]
    assert (read_int(out, a), read_int(out, b), read_int(out, c)) == (x, x + y, 0)


def test_boxed_and_flat_circuits_agree(runner, runner_spec):
    sub = QCircuit(2, name="block")
    sub.ry(0.7, 0)
    sub.cx(0, 1)
    sub.rz(0.3, 1)
    boxed = QCircuit(3, 3)
    boxed.h(2)
    boxed.append(sub, [2, 0])
    boxed.append(sub, [1, 2])
    boxed.measure_all()
    counts = runner.execute(boxed, runner_spec.shots)
    assert ref.tvd(counts, ref.measured_distribution(boxed)) < runner_spec.tvd_tol


def test_execute_rejects_non_positive_shots(runner):
    qc = QCircuit(1, 1)
    qc.measure_all()
    with pytest.raises(ValueError):
        runner.execute(qc, 0)


# --------------------------------------------------------------------------
# Expectation values
# --------------------------------------------------------------------------

DIAGONAL = [(0.8, "ZIII"), (-0.5, "IZZI"), (0.3, "ZZZZ"), (0.6, "IIIZ"), (0.4, "IIII")]
NON_DIAGONAL = [(0.7, "XXII"), (-0.5, "IYZX"), (0.6, "ZIIZ"), (0.25, "YYYY"), (0.4, "IIXI"), (1.0, "IIII")]


def _ansatz(g, b):
    """Entangling, phase-carrying 4-qubit circuit built from general Pauli evolutions."""
    qc = QCircuit(4)
    _generic_prep(qc, range(4), seed=3)
    pauli_evolution(qc, [(0.8, "XYZI"), (-0.6, "IZYX"), (0.4, "ZZZZ"), (0.3, "IIYZ")], g)
    pauli_evolution(qc, xy_mixer(4, range(4), "ring"), b)
    return qc


def test_expectation_diagonal(runner, runner_spec):
    qc = _ansatz(0.61, -0.37)
    got = runner.expectation_value(qc, DIAGONAL)
    assert got == pytest.approx(ref.expectation(qc, DIAGONAL), abs=runner_spec.expval_tol)


def test_expectation_non_diagonal(runner, runner_spec):
    qc = _ansatz(0.61, -0.37)
    if not runner_spec.nondiagonal:
        with pytest.raises(ValueError, match="non-diagonal"):
            runner.expectation_value(qc, NON_DIAGONAL)
        return
    got = runner.expectation_value(qc, NON_DIAGONAL)
    assert got == pytest.approx(ref.expectation(qc, NON_DIAGONAL), abs=runner_spec.expval_tol)


def test_compiled_circuit_rebinds_parameters(runner, runner_spec):
    """compile() once, evaluate at several points: what QAOA/VQE optimisers do."""
    qc = _ansatz(Parameter("g"), Parameter("b"))
    compiled = runner.compile(qc)
    ham = NON_DIAGONAL if runner_spec.nondiagonal else DIAGONAL
    for g, b in [(0.1, 0.2), (1.3, -0.4), (-2.0, 2.5)]:
        got = runner.expectation_value_compiled(compiled, {"g": g, "b": b}, ham)
        want = ref.expectation(qc, ham, {"g": g, "b": b})
        assert got == pytest.approx(want, abs=runner_spec.expval_tol)


def test_compiled_circuit_samples_with_bindings(runner, runner_spec):
    qc = _ansatz(Parameter("g"), Parameter("b"))
    qc.ensure_clbits(4)
    qc.measure_all()
    compiled = runner.compile(qc)
    params = {"g": 0.9, "b": 0.35}
    counts = runner.execute_compiled(compiled, params, runner_spec.shots)
    assert ref.tvd(counts, ref.measured_distribution(qc, params)) < runner_spec.tvd_tol


def test_product_state_expectation(runner, runner_spec):
    """No two-qubit gate: the numpy runner takes a sampling shortcut here."""
    qc = QCircuit(3)
    _generic_prep(qc, range(3), seed=5)
    ham = [(1.0, "ZII"), (-0.5, "IZZ"), (0.2, "III")]
    got = runner.expectation_value(qc, ham)
    tol = max(runner_spec.expval_tol, 0.05)  # numpy samples product states
    assert got == pytest.approx(ref.expectation(qc, ham), abs=tol)
    if runner_spec.nondiagonal:
        ham = [(1.0, "XII"), (-0.5, "IYZ")]
        got = runner.expectation_value(qc, ham)
        assert got == pytest.approx(ref.expectation(qc, ham), abs=runner_spec.expval_tol)


def _product_ansatz(n=4):
    """Product state with one symbolic RY per qubit (FVQE's p = 1 ansatz)."""
    qc = QCircuit(n)
    for q in range(n):
        qc.ry(Parameter(f"t{q}"), q)
    qc.ensure_clbits(n)
    qc.measure_all()
    return qc, [f"t{q}" for q in range(n)]


def _entangled_ansatz():
    qc = _ansatz(Parameter("g"), Parameter("b"))
    qc.ensure_clbits(4)
    qc.measure_all()
    return qc, ["g", "b"]


@pytest.mark.parametrize("circuit", ["product", "entangled"])
def test_execute_compiled_several_points_matches_reference(runner, runner_spec, circuit):
    """execute_compiled with a list of parameter dicts: one Counts per point,
    each distributed as at that point, with bits aligned with its keys."""
    qc, names = _product_ansatz() if circuit == "product" else _entangled_ansatz()
    compiled = runner.compile(qc)
    thetas = np.random.default_rng(4).uniform(-2.5, 2.5, size=(3, len(names)))
    params_list = [dict(zip(names, theta.tolist())) for theta in thetas]
    counts_list = runner.execute_compiled(compiled, params_list, runner_spec.shots)
    assert len(counts_list) == 3
    for counts, params in zip(counts_list, params_list):
        assert sum(counts.values()) == runner_spec.shots
        assert ["".join(map(str, row)) for row in counts.bits] == list(counts)
        assert ref.tvd(counts, ref.measured_distribution(qc, params)) < runner_spec.tvd_tol


@pytest.mark.parametrize("circuit", ["product", "entangled"])
def test_execute_compiled_several_points_same_as_one_by_one(runner, runner_spec, circuit):
    """The contract: several points give the same samples, in the same order,
    as one call per point. Exact check where np.random is the only source of
    randomness (numpy runner)."""
    if runner_spec.name != "numpy":
        pytest.skip("the backend's own RNG: only the distribution is checked")
    qc, names = _product_ansatz() if circuit == "product" else _entangled_ansatz()
    compiled = runner.compile(qc)
    thetas = np.random.default_rng(5).uniform(-2.5, 2.5, size=(4, len(names)))
    params_list = [dict(zip(names, theta.tolist())) for theta in thetas]
    np.random.seed(123)
    together = runner.execute_compiled(compiled, params_list, 300)
    np.random.seed(123)
    for counts, params in zip(together, params_list):
        one = runner.execute_compiled(compiled, params, 300)
        assert list(counts.items()) == list(one.items())
        np.testing.assert_array_equal(counts.bits, one.bits)
