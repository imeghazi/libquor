import itertools

import numpy as np
import pytest

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.primitives.mixers import pauli_string, x_mixer, xy_mixer
from quantum_or_lib.primitives.pauli_evolution import (
    commutes,
    first_noncommuting_pair,
    is_diagonal,
    pauli_evolution,
    pauli_term_evolution,
    validate_pauli_terms,
)
from support.reference import expm_hermitian, hamiltonian_matrix, pauli_matrix, statevector

N = 4


def assert_same_state(got, want):
    """Equal up to a global phase (identity terms only add a phase)."""
    assert abs(np.vdot(want, got)) == pytest.approx(1.0, abs=1e-10)


def _random_state_circuit(rng, n=N):
    qc = QCircuit(n)
    for q in range(n):
        qc.ry(rng.uniform(0, np.pi), q)
        qc.rz(rng.uniform(0, 2 * np.pi), q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qc


@pytest.mark.parametrize("pauli", ["X", "Y", "Z", "XY", "YZX", "ZZZZ", "IYII", "XIIX", "YXZY"])
def test_single_term_is_exact(pauli):
    pauli = pauli.ljust(N, "I")
    rng = np.random.default_rng(len(pauli) + sum(map(ord, pauli)))
    qc = _random_state_circuit(rng)
    psi0 = statevector(qc)
    coeff, t = rng.normal(), rng.normal()
    pauli_term_evolution(qc, coeff, pauli, t)
    want = expm_hermitian(coeff * pauli_matrix(pauli), t) @ psi0
    assert np.allclose(statevector(qc), want, atol=1e-10)


def test_commuting_sets_are_exact():
    rng = np.random.default_rng(0)
    for _ in range(100):
        terms = []
        while len(terms) < 4:
            p = "".join(rng.choice(list("IXYZ"), N))
            if all(commutes(p, q) for _, q in terms):
                terms.append((rng.normal(), p))
        qc = _random_state_circuit(rng)
        psi0 = statevector(qc)
        t = rng.normal()
        pauli_evolution(qc, terms, t)
        want = expm_hermitian(hamiltonian_matrix(terms), t) @ psi0
        assert_same_state(statevector(qc), want)


def test_noncommuting_terms_give_ordered_product():
    terms = [(0.7, "XIII"), (-0.4, "ZIII"), (0.3, "YZII")]
    qc = QCircuit(N)
    pauli_evolution(qc, terms, 0.9)
    want = np.eye(2**N)
    for c, p in terms:
        want = expm_hermitian(c * pauli_matrix(p), 0.9) @ want
    assert np.allclose(statevector(qc), want[:, 0])


def test_identity_term_adds_no_gates():
    qc = QCircuit(3)
    pauli_term_evolution(qc, 5.0, "III", 0.3)
    assert len(qc) == 0


def test_symbolic_angle_binds_like_numeric():
    terms = [(0.7, "XYZI"), (-0.3, "ZZII")]
    sym, num = QCircuit(N), QCircuit(N)
    pauli_evolution(sym, terms, Parameter("g"))
    pauli_evolution(num, terms, 0.42)
    assert sym.parameters() == {"g"}
    assert np.allclose(statevector(sym, {"g": 0.42}), statevector(num))


def test_commutation_helpers():
    assert commutes("XX", "YY")
    assert commutes("XI", "IX")
    assert not commutes("XI", "ZI")
    assert first_noncommuting_pair([(1, "XX"), (1, "YY"), (1, "ZI")]) == ("XX", "ZI")
    assert first_noncommuting_pair([(1, "ZZ"), (1, "IZ")]) is None
    assert is_diagonal([(1, "ZIZ"), (2, "III")])
    assert not is_diagonal([(1, "ZXI")])


def test_commutes_matches_matrices():
    for p, q in itertools.product(["".join(t) for t in itertools.product("IXYZ", repeat=2)], repeat=2):
        a, b = pauli_matrix(p), pauli_matrix(q)
        assert commutes(p, q) == np.allclose(a @ b, b @ a)


@pytest.mark.parametrize(
    "terms",
    [[(1.0, "XZ")], [(1.0, "XA", 3)], [(1.0, "XQZ")], [(1.0, 5)], [(1.0,)]],
)
def test_validate_rejects_malformed_terms(terms):
    with pytest.raises(ValueError):
        validate_pauli_terms(terms, 3)


def test_validate_accepts_good_terms():
    validate_pauli_terms([(1.0, "XYZ"), (-2, "III")], 3)


# --------------------------------------------------------------------------
# Mixers
# --------------------------------------------------------------------------


def test_pauli_string_and_x_mixer():
    assert pauli_string(4, {0: "X", 2: "Z"}) == "XIZI"
    with pytest.raises(ValueError):
        pauli_string(2, {2: "X"})
    assert x_mixer(3) == [(1.0, "XII"), (1.0, "IXI"), (1.0, "IIX")]
    assert x_mixer(3, qubits=[1], coeff=0.5) == [(0.5, "IXI")]


def test_x_mixer_matches_rx_layer():
    qc = QCircuit(3)
    pauli_evolution(qc, x_mixer(3), 0.3)
    ref = QCircuit(3)
    for q in range(3):
        ref.rx(0.6, q)
    assert np.allclose(statevector(qc), statevector(ref))


def _weight_on(idx, qubits, n):
    bits = format(idx, f"0{n}b")
    return sum(bits[q] == "1" for q in qubits)


@pytest.mark.parametrize("topology", ["ring", "chain", "complete"])
@pytest.mark.parametrize("qubits", [[0, 1], [1, 2, 4], [0, 1, 2, 3, 4]])
def test_xy_mixer_preserves_hamming_weight(topology, qubits):
    n = 5
    mix = xy_mixer(n, qubits, topology=topology)
    for weight in range(len(qubits) + 1):
        qc = QCircuit(n)
        for q in qubits[:weight]:
            qc.x(q)
        pauli_evolution(qc, mix, 0.37)
        probs = np.abs(statevector(qc)) ** 2
        leak = sum(p for i, p in enumerate(probs) if _weight_on(i, qubits, n) != weight)
        assert leak < 1e-12


def test_xy_mixer_moves_amplitude():
    qc = QCircuit(2)
    qc.x(0)
    pauli_evolution(qc, xy_mixer(2, [0, 1]), np.pi / 2)
    probs = np.abs(statevector(qc)) ** 2
    assert probs[0b01] == pytest.approx(1.0)  # |10> -> |01> at beta = pi/2


def test_xy_mixer_pair_is_hopping_operator():
    (c1, xx), (c2, yy) = xy_mixer(2, [0, 1])
    hop = c1 * pauli_matrix(xx) + c2 * pauli_matrix(yy)
    expected = np.zeros((4, 4))
    expected[1, 2] = expected[2, 1] = 1
    assert np.allclose(hop, expected)


def test_xy_mixer_ring_orders_disjoint_pairs_first():
    mix = xy_mixer(4, range(4), "ring")
    pairs = [tuple(i for i, c in enumerate(p) if c == "X") for _, p in mix if "X" in p]
    assert pairs == [(0, 1), (2, 3), (1, 2), (0, 3)]


@pytest.mark.parametrize("kwargs", [dict(qubits=[0]), dict(qubits=[0, 0]), dict(qubits=[0, 1], topology="star")])
def test_xy_mixer_validation(kwargs):
    with pytest.raises(ValueError):
        xy_mixer(3, **kwargs)
