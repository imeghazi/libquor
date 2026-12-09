"""
NumpyFastRunner's sparse statevector path, checked exhaustively against
    - its dense statevector path and the reference simulator (exact states,
      expectation values, identical samples for the same seed),
    - Qiskit / Aer (exact states of the translated circuit, and Aer MPS
      sampling on circuits too wide for any statevector),
    - Grover's closed form on a 40-qubit oracle,
plus the auto-detection rules.
"""

import contextlib
import io

import numpy as np
import pytest

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.runners import _sparse
from quantum_or_lib.runners.numpy_runner import NumpyFastRunner
from support import reference as ref

ONE_QUBIT = ["h", "x", "y", "z", "rx", "ry", "rz", "p"]
MULTI_QUBIT = ["cx", "cp", "swap", "ccx", "cswap", "mcx"]


def _runner(**kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return NumpyFastRunner(**kwargs)


def random_circuit(n, n_gates, seed, symbolic=False, gates=None):
    """Random circuit over every gate of the IR; returns (circuit, params)."""
    rng = np.random.default_rng(seed)
    gates = gates or ONE_QUBIT + (MULTI_QUBIT if n > 1 else [])
    qc = QCircuit(n)
    params = {}
    for i in range(n_gates):
        g = gates[rng.integers(len(gates))]
        arity = {"cx": 2, "cp": 2, "swap": 2, "ccx": 3, "cswap": 3}.get(g, 1)
        if g == "mcx":
            arity = int(rng.integers(1, n + 1))
        if arity > n:
            g, arity = "h", 1
        q = [int(v) for v in rng.permutation(n)[:arity]]
        angle = float(rng.uniform(-np.pi, np.pi))
        if symbolic and g in ("rx", "ry", "rz", "p", "cp"):
            params[f"t{i}"] = angle
            angle = f"t{i}"
        if g in ("rx", "ry", "rz", "p"):
            getattr(qc, g)(angle, q[0])
        elif g == "cp":
            qc.cp(angle, q[0], q[1])
        elif g == "mcx":
            qc.mcx(q[:-1], q[-1])
        else:
            getattr(qc, g)(*q)
    return qc, params


def _sparse_state(qc, params=None):
    r = _runner(sparse=True)
    return r._simulate_sparse(r._prepare(qc), params or {})


# ---------------------------------------------------------------------------
# Exact states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(40))
def test_state_matches_dense_and_reference(n, seed):
    qc, params = random_circuit(n, 6 * n + 5, seed, symbolic=seed % 2 == 0)
    sparse = _sparse_state(qc, params).to_dense()
    dense_runner = _runner(sparse=False)
    dense = dense_runner._simulate_statevector(dense_runner._prepare(qc), params)
    np.testing.assert_allclose(sparse, dense, atol=1e-10)
    np.testing.assert_allclose(sparse, ref.statevector(qc, params), atol=1e-10)


@pytest.mark.parametrize("gate", ONE_QUBIT + MULTI_QUBIT)
def test_each_gate_on_every_basis_state(gate):
    """Every gate alone, on every basis state of 4 qubits (all controls set)."""
    for basis in range(16):
        qc = QCircuit(4)
        for q in range(4):
            if (basis >> (3 - q)) & 1:
                qc.x(q)
        {
            "h": lambda: qc.h(1), "x": lambda: qc.x(1), "y": lambda: qc.y(1),
            "z": lambda: qc.z(1), "rx": lambda: qc.rx(0.7, 1), "ry": lambda: qc.ry(-1.3, 1),
            "rz": lambda: qc.rz(2.1, 1), "p": lambda: qc.p(0.4, 1), "cx": lambda: qc.cx(0, 2),
            "cp": lambda: qc.cp(1.1, 3, 0), "swap": lambda: qc.swap(1, 3),
            "ccx": lambda: qc.ccx(3, 1, 0), "cswap": lambda: qc.cswap(2, 0, 3),
            "mcx": lambda: qc.mcx([0, 1, 3], 2),
        }[gate]()
        np.testing.assert_allclose(_sparse_state(qc).to_dense(), ref.statevector(qc), atol=1e-12)


def test_interference_cancels_rows():
    """H H = I: the sparse state comes back to a single row."""
    qc = QCircuit(3)
    for q in range(3):
        qc.h(q)
    qc.cx(0, 1)
    qc.cx(0, 1)
    for q in range(3):
        qc.h(q)
    state = _sparse_state(qc)
    assert len(state.amps) == 1 and state.rows.tolist() == [[0, 0, 0]]


# ---------------------------------------------------------------------------
# Expectation values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(30))
def test_expectation_matches_dense(seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(2, 6))
    qc, params = random_circuit(n, 5 * n, seed, symbolic=True)
    hamiltonian = [
        (float(rng.normal()), "".join(rng.choice(list("IXYZ"), size=n))) for _ in range(6)
    ]
    sparse_runner, dense_runner = _runner(sparse=True), _runner(sparse=False)
    got = sparse_runner.expectation_value_compiled(sparse_runner.compile(qc), params, hamiltonian)
    want = dense_runner.expectation_value_compiled(dense_runner.compile(qc), params, hamiltonian)
    assert got == pytest.approx(want, abs=1e-9)
    assert got == pytest.approx(ref.expectation(qc, hamiltonian, params), abs=1e-9)


# ---------------------------------------------------------------------------
# Sampling: identical to the dense path for the same seed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_samples_identical_to_dense_for_same_seed(seed, legacy):
    qc, params = random_circuit(5, 30, seed, symbolic=True)
    qc.ensure_clbits(5)
    qc.measure_all()
    out = []
    for sparse in (True, False):
        runner = _runner(sparse=sparse, legacy_sampling=legacy)
        np.random.seed(seed)
        out.append(runner.execute_compiled(runner.compile(qc), params, 2000))
    assert out[0] == out[1]
    assert list(out[0]) == list(out[1])  # same outcome order (numeric)
    np.testing.assert_array_equal(out[0].bits, out[1].bits)


# ---------------------------------------------------------------------------
# Qiskit / Aer
# ---------------------------------------------------------------------------


def _qiskit_state(qc, params):
    """Statevector of the circuit as AerRunner translates it, qubit 0 leftmost."""
    pytest.importorskip("qiskit_aer")
    from qiskit.quantum_info import Statevector

    from quantum_or_lib.runners.aer_runner import AerRunner

    with contextlib.redirect_stdout(io.StringIO()):
        aer = AerRunner(method="statevector")
    compiled = aer.compile(qc)
    native = compiled.native.assign_parameters({compiled.param_map[k]: v for k, v in params.items()})
    data = Statevector(native).data  # qiskit: physical qubit p = bit p of the index
    n = qc.num_qubits
    # The transpiler may elide swaps into a final permutation of the qubits:
    # virtual qubit v ends on physical qubit perm[v].
    perm = native.layout.final_index_layout() if native.layout is not None else list(range(n))
    idx = np.arange(2**n)
    target = np.zeros_like(idx)
    for v in range(n):  # ours: qubit 0 = most significant bit
        target |= ((idx >> perm[v]) & 1) << (n - 1 - v)
    state = np.zeros_like(data)
    state[target] = data
    return state


@pytest.mark.parametrize("seed", range(25))
def test_state_matches_qiskit(seed):
    n = 2 + seed % 5
    qc, params = random_circuit(n, 6 * n, seed, symbolic=seed % 3 == 0)
    want = _qiskit_state(qc, params)
    got = _sparse_state(qc, params).to_dense()
    # equal up to a global phase (transpilation may change it)
    k = int(np.argmax(np.abs(want)))
    phase = got[k] / want[k]
    assert abs(abs(phase) - 1) < 1e-9
    np.testing.assert_allclose(got, phase * want, atol=1e-9)


def _wide_grover(n_dec=4, marked=0b1011, n_anc=36, iterations=2):
    """
    Grover on n_dec decision qubits with an oracle that marks `marked`
    through an AND chain written into n_anc ancillas (copied around so they
    all get entangled), then uncomputed. Phase kickback on the last qubit.
    """
    n = n_dec + n_anc + 1
    out = n - 1
    dec = list(range(n_dec))
    anc = list(range(n_dec, n_dec + n_anc))
    oracle = QCircuit(n, name="oracle")
    for i, q in enumerate(dec):
        if not (marked >> (n_dec - 1 - i)) & 1:
            oracle.x(q)
    oracle.ccx(dec[0], dec[1], anc[0])
    for i in range(2, n_dec):
        oracle.ccx(anc[i - 2], dec[i], anc[i - 1])
    flag = anc[n_dec - 2]
    for i in range(n_dec - 1, n_anc):  # spread the flag over the other ancillas
        oracle.cx(flag if i == n_dec - 1 else anc[i - 1], anc[i])
    compute = oracle
    oracle = QCircuit(n, name="oracle")
    oracle.append(compute, list(range(n)))
    oracle.cx(anc[-1], out)
    oracle.append(compute.inverse(), list(range(n)))

    qc = QCircuit(n, n)
    for q in dec:
        qc.h(q)
    qc.x(out)
    qc.h(out)
    for _ in range(iterations):
        qc.append(oracle, list(range(n)))
        for q in dec:
            qc.h(q)
            qc.x(q)
        qc.h(dec[-1])
        qc.mcx(dec[:-1], dec[-1])
        qc.h(dec[-1])
        for q in dec:
            qc.x(q)
            qc.h(q)
    qc.measure_all()
    return qc


@pytest.mark.parametrize("iterations", [1, 2, 3])
def test_wide_grover_matches_closed_form(iterations):
    qc = _wide_grover(iterations=iterations)
    assert qc.num_qubits == 41
    runner = _runner()  # auto: too wide for the dense path -> sparse
    assert runner.use_sparse(runner._prepare(qc))
    state = runner._simulate_sparse(runner._prepare(qc), {})
    assert len(state.amps) <= 2 ** 5
    p_marked = sum(
        p for row, p in zip(state.rows, state.probabilities()) if "".join(map(str, row[:4])) == "1011"
    )
    theta = np.arcsin(1 / 4)
    assert p_marked == pytest.approx(np.sin((2 * iterations + 1) * theta) ** 2, abs=1e-10)
    # every ancilla is back to |0>
    assert not state.rows[:, 4:-1].any()


def test_wide_grover_matches_aer_mps_sampling():
    pytest.importorskip("qiskit_aer")
    from quantum_or_lib.runners.aer_runner import AerRunner

    qc = _wide_grover(iterations=1)
    shots = 20_000
    np.random.seed(7)
    sparse = _runner().execute(qc, shots)
    with contextlib.redirect_stdout(io.StringIO()):
        mps = AerRunner(method="matrix_product_state", seed=7).execute(qc, shots)

    def by_decision(counts):
        out = {}
        for key, c in counts.items():
            out[key[:4]] = out.get(key[:4], 0) + c / shots
        return out

    a, b = by_decision(sparse), by_decision(mps)
    tvd = 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))
    assert tvd < 0.02
    assert max(a, key=a.get) == max(b, key=b.get) == "1011"


@pytest.mark.parametrize("seed", range(10))
def test_wide_reversible_circuits_match_classical_reference(seed):
    """40-qubit reversible circuits on random basis states: one row, the classical result."""
    rng = np.random.default_rng(seed)
    n = 40
    qc = QCircuit(n)
    bits = rng.integers(0, 2, size=n).tolist()
    for q, b in enumerate(bits):
        if b:
            qc.x(q)
    body, _ = random_circuit(n, 300, seed, gates=["x", "cx", "ccx", "swap", "cswap", "mcx"])
    qc.append(body, list(range(n)))
    state = _sparse_state(qc)
    assert len(state.amps) == 1 and abs(state.amps[0]) == pytest.approx(1)
    assert state.rows[0].tolist() == ref.classical_run(body, bits)


# ---------------------------------------------------------------------------
# Auto-detection
# ---------------------------------------------------------------------------


def _flat(qc):
    return _runner()._prepare(qc)


def test_auto_detection_rules():
    auto = _runner()
    small = QCircuit(5)
    small.h(0)
    small.cx(0, 1)
    assert not auto.use_sparse(_flat(small))  # small: dense is cheap

    oracle_like = QCircuit(20)  # 4 branching qubits out of 20
    for q in range(4):
        oracle_like.h(q)
    oracle_like.mcx([0, 1, 2, 3], 19)
    assert auto.use_sparse(_flat(oracle_like))

    ansatz = QCircuit(20)  # branching on every qubit: dense
    for q in range(20):
        ansatz.ry(0.3, q)
    ansatz.cx(0, 1)
    assert not auto.use_sparse(_flat(ansatz))

    wide = QCircuit(40)
    for q in range(40):
        wide.h(q)
    wide.cx(0, 1)
    assert auto.use_sparse(_flat(wide))  # only possible path

    assert _runner(sparse=True).use_sparse(_flat(small))
    assert not _runner(sparse=False).use_sparse(_flat(oracle_like))


def test_dense_forced_still_refuses_wide_circuits():
    qc = QCircuit(40)
    qc.cx(0, 1)
    with pytest.raises(ValueError):
        _runner(sparse=False).compile(qc)
    _runner().compile(qc)  # auto: sparse, accepted


def test_product_state_circuits_keep_their_path():
    qc = QCircuit(3, 3)
    qc.h(0)
    qc.measure_all()
    runner = _runner(sparse=True)
    assert runner._is_product_state(runner._prepare(qc))
    np.random.seed(0)
    counts = runner.execute(qc, 1000)
    assert set(counts) <= {"000", "100"}


def test_branching_qubits():
    qc = QCircuit(4)
    qc.h(0)
    qc.rx(0.1, 2)
    qc.rz(0.3, 3)
    qc.cx(0, 1)
    assert _sparse.branching_qubits(qc.flatten()) == {0, 2}
