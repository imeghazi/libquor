import itertools

import numpy as np
import pytest

from quantum_or_lib.constraints import alldiff
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.primitives import encodings
from quantum_or_lib.primitives.phase import mcz, z_i
from support.reference import (
    classical_run,
    expm_hermitian,
    pauli_matrix,
    product,
    read_int,
    statevector,
    write_int,
)


def test_encode_and_controlled_encode():
    for v in range(8):
        qc = QCircuit(3)
        encodings.encode(qc, v, [0, 1, 2])
        assert read_int(classical_run(qc, [0, 0, 0]), [0, 1, 2]) == v
    for on, v in product((0, 1), range(8)):
        qc = QCircuit(4)
        encodings.controlled_encode(qc, 0, v, [1, 2, 3])
        out = classical_run(qc, [on, 0, 0, 0])
        assert read_int(out, [1, 2, 3]) == (v if on else 0)
    with pytest.raises(ValueError):
        encodings.encode(QCircuit(2), 4, [0, 1])
    with pytest.raises(ValueError):
        encodings.encode(QCircuit(2), 1, [])


def test_mark_basis_state_maps_v_to_all_ones():
    for v, x in product(range(4), range(4)):
        qc = QCircuit(2)
        encodings.mark_basis_state(qc, v, [0, 1])
        bits = [0, 0]
        write_int(bits, [0, 1], x)
        out = classical_run(qc, bits)
        assert (out == [1, 1]) == (x == v)
        encodings.unmark_basis_state(qc, v, [0, 1])
        assert read_int(classical_run(qc, bits), [0, 1]) == x


def test_encode_vector_is_a_lookup_table():
    vec = [3, 0, 2, 1]
    qc = encodings.encode_vector(vec, n_index=2, n_value=2)
    idx, out = [0, 1], [2, 3]
    for i, val in enumerate(vec):
        bits = [0] * 4
        write_int(bits, idx, i)
        res = classical_run(qc, bits)
        assert (read_int(res, idx), read_int(res, out)) == (i, val)
    with pytest.raises(ValueError):
        encodings.encode_vector([1, 2, 3], n_index=1, n_value=2)
    with pytest.raises(ValueError):
        encodings.encode_vector([], n_index=1, n_value=1)


def test_encode_2d_matrix_is_a_lookup_table():
    m = [[1, 2], [3, 0]]
    qc = encodings.encode_2d_matrix(m, n_index=1, n_value=2)
    for i, j in product(range(2), range(2)):
        bits = [0] * 4
        write_int(bits, [0], i)
        write_int(bits, [1], j)
        res = classical_run(qc, bits)
        assert read_int(res, [2, 3]) == m[i][j]


def test_load_value_needs_ancillas_beyond_two_controls():
    with pytest.raises(ValueError):
        encodings.load_value(QCircuit(5), 1, [0, 1, 2], [3])
    qc = QCircuit(5)
    encodings.load_value(qc, 1, [0, 1, 2], [3], ancillas=[4])
    assert classical_run(qc, [1, 1, 1, 0, 0])[3] == 1
    assert classical_run(qc, [1, 0, 1, 0, 0])[3] == 0


@pytest.mark.parametrize("n_var, size_var", [(2, 1), (2, 2), (3, 2)])
def test_all_diff(n_var, size_var):
    n_pairs = n_var * (n_var - 1) // 2
    vars_ = list(range(n_var * size_var))
    neq = list(range(len(vars_), len(vars_) + n_pairs))
    mcx_anc = list(range(neq[-1] + 1, neq[-1] + 1 + max(0, n_pairs - 2) + max(0, size_var - 2)))
    out = (mcx_anc[-1] if mcx_anc else neq[-1]) + 1
    qc = QCircuit(out + 1)
    alldiff.apply_all_diff(qc, vars_, n_var, size_var, neq, mcx_anc, out)
    inv = QCircuit(out + 1)
    alldiff.apply_un_all_diff(inv, vars_, n_var, size_var, neq, mcx_anc, out)
    for values in itertools.product(range(2**size_var), repeat=n_var):
        bits = [0] * qc.num_qubits
        for k, v in enumerate(values):
            write_int(bits, vars_[k * size_var : (k + 1) * size_var], v)
        res = classical_run(qc, bits)
        assert res[out] == int(len(set(values)) == n_var), values
        assert read_int(res, mcx_anc) == 0
        assert classical_run(inv, res) == bits


def test_all_diff_standalone_layout_and_validation():
    qc = alldiff.all_diff(2, 2)
    assert qc.num_qubits == 2 * 2 + 1 + 1
    with pytest.raises(ValueError):
        alldiff.all_diff(1, 2)
    with pytest.raises(ValueError):
        alldiff.all_diff(2, 0)


@pytest.mark.parametrize("qubits", [(0,), (0, 2), (2, 0, 1)])
def test_z_i_is_exp_of_z_string(qubits):
    gamma, angle, norm = 0.37, -1.3, 0.8
    qc = QCircuit(3)
    for q in range(3):
        qc.h(q)
    psi0 = statevector(qc)
    z_i(qc, angle, gamma, norm, *qubits)
    zs = "".join("Z" if q in qubits else "I" for q in range(3))
    want = expm_hermitian(pauli_matrix(zs), gamma * angle * norm) @ psi0
    assert np.allclose(statevector(qc), want)


def test_mcz_flips_phase_of_all_ones():
    qc = QCircuit(4)
    for q in range(3):
        qc.h(q)
    psi0 = statevector(qc)
    mcz(qc, [0, 1], 2, [3])
    signs = np.array([-1 if format(i, "04b")[:3] == "111" else 1 for i in range(16)])
    assert np.allclose(statevector(qc), signs * psi0)
