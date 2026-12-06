import itertools

import numpy as np
import pytest

from quantum_or_lib.converters.ising import ising_to_pauli_strings, qubo_to_ising
from quantum_or_lib.runners._hamiltonian import expectation_from_counts
from quantum_or_lib.utils.bits import bitfield, complement
from quantum_or_lib.utils.optional import MissingDependencyError, require
from quantum_or_lib.utils.results import counts_to_array, find_most_frequent, invert_bitstrings
from quantum_or_lib.utils.stats import moving_average
from support.reference import hamiltonian_matrix


def test_expectation_from_counts_matches_diagonal():
    ham = [(1.5, "III"), (0.5, "ZII"), (-1.0, "IZZ"), (2.0, "ZZZ")]
    counts = {"000": 10, "011": 30, "101": 60}
    diag = np.real(np.diag(hamiltonian_matrix(ham)))
    want = sum(diag[int(b, 2)] * c for b, c in counts.items()) / 100
    assert expectation_from_counts(counts, ham) == pytest.approx(want)


def test_expectation_from_counts_empty_and_nondiagonal():
    assert expectation_from_counts({}, [(1.0, "Z")]) == 0.0
    with pytest.raises(ValueError, match="non-diagonal"):
        expectation_from_counts({"00": 1}, [(1.0, "XI")])
    with pytest.raises(ValueError):
        expectation_from_counts({"00": 1}, [(1.0, "ZZ"), (0.5, "IY")])


def test_qubo_to_ising_and_pauli_strings_reproduce_qubo_energy():
    qubo = {(0, 0): 2.0, (1, 1): -1.0, (2, 2): 0.5, (0, 1): 3.0, (2, 1): -2.0, (0, 2): 1.0}
    offset, h, J = qubo_to_ising(qubo)
    terms = ising_to_pauli_strings(h, J, 3)
    diag = np.real(np.diag(hamiltonian_matrix(terms))) + offset
    for x in itertools.product((0, 1), repeat=3):
        energy = sum(c * x[u] * x[v] for (u, v), c in qubo.items())
        assert diag[int("".join(map(str, x)), 2)] == pytest.approx(energy)


def test_ising_to_pauli_strings_drops_zero_terms():
    assert ising_to_pauli_strings({0: 0.0, 1: 1.0}, {(0, 1): 1e-12}, 2) == [(1.0, "IZ")]


def test_bits():
    assert bitfield(6) == [1, 1, 0]
    assert bitfield(0) == [0]
    with pytest.raises(ValueError):
        bitfield(-1)
    b = [1, 0]
    complement(b, 4)
    assert b == [1, 0, 0, 0]
    with pytest.raises(ValueError):
        complement(b, 2)


def test_results_helpers():
    counts = {"01": 3, "10": 7}
    arr = counts_to_array(counts)
    assert list(arr["index"]) == ["01", "10"] and list(arr["occur"]) == [3, 7]
    assert invert_bitstrings(counts) == {"10": 3, "01": 7}
    assert find_most_frequent(counts) == "10"
    with pytest.raises(ValueError):
        counts_to_array({})
    with pytest.raises(ValueError):
        find_most_frequent({})


@pytest.mark.xfail(
    strict=True,
    reason="BUG utils.stats.moving_average returns the mean |x[i] - x[j]| over "
    "neighbours (a local variation), not the centred moving average it documents",
)
def test_moving_average():
    x = np.full(10, 3.0)
    out = moving_average(x, 2)
    assert out.shape == x.shape and np.allclose(out, 3.0)
    ramp = np.arange(11, dtype=float)
    assert moving_average(ramp, 2)[5] == pytest.approx(5.0)


def test_require():
    require("numpy", None)
    with pytest.raises(MissingDependencyError) as err:
        require("definitely_not_a_module_xyz", "qiskit", feature="Thing")
    assert isinstance(err.value, ImportError)
    assert "qiskit" in str(err.value)
