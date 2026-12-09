"""
Reversible arithmetic, checked exhaustively on basis states with the
classical simulator (tests/support/reference.py). Registers are LSB-first.
"""

import pytest

from quantum_or_lib.arithmetic import adders, comparators, counting, substractors, swaps
from quantum_or_lib.core.circuit import QCircuit
from support.reference import classical_run, product, read_int, write_int

N = [1, 2, 3]

CSUBS_BUG = pytest.mark.xfail(
    strict=True,
    reason="BUG apply_csubs/apply_un_csubs: loops run in the reverse order of "
    "apply_subs, wrong for n >= 3",
)
POPCOUNT_BUG = pytest.mark.xfail(
    strict=True,
    reason="BUG apply_popcount: adds anc[:-1] into b, so the count wraps at "
    "2**(len(anc)-1); the documented minimum len(anc) >= 2 is not enough",
)


def _run(qc, assign):
    bits = [0] * qc.num_qubits
    for reg, val in assign:
        write_int(bits, reg, val)
    return classical_run(qc, bits)


@pytest.mark.parametrize("n", N)
def test_add_and_inverse(n):
    c, a, b = adders._layout(n)
    fwd, inv = adders.add(n), adders.un_add(n)
    for x, y in product(range(2**n), range(2**n)):
        out = _run(fwd, [(a, x), (b, y)])
        assert (read_int(out, c), read_int(out, a), read_int(out, b)) == (0, x, x + y)
        back = classical_run(inv, out)
        assert (read_int(back, a), read_int(back, b), read_int(back, c)) == (x, y, 0)


@pytest.mark.parametrize("n", N)
def test_controlled_add(n):
    fwd, inv = adders.cadd(n), adders.un_cadd(n)
    ctrl, c = [0], [1]
    a = list(range(2, n + 2))
    b = list(range(n + 2, 2 * n + 3))
    assert fwd.num_qubits == 2 * n + 3
    for on, x, y in product((0, 1), range(2**n), range(2**n)):
        out = _run(fwd, [(ctrl, on), (a, x), (b, y)])
        assert read_int(out, b) == (x + y if on else y)
        assert (read_int(out, a), read_int(out, c), read_int(out, ctrl)) == (x, 0, on)
        back = classical_run(inv, out)
        assert read_int(back, b) == y


@pytest.mark.parametrize("n", N)
def test_subtract_and_inverse(n):
    c, a, b = substractors._layout(n)
    fwd, inv = substractors.subs(n), substractors.un_subs(n)
    mod = 2 ** (n + 1)
    for x, y in product(range(2**n), range(2**n)):
        out = _run(fwd, [(a, x), (b, y)])
        assert read_int(out, b) == (y - x) % mod
        assert (read_int(out, a), read_int(out, c)) == (x, 0)
        assert read_int(classical_run(inv, out), b) == y


@pytest.mark.parametrize("n", [1, 2, pytest.param(3, marks=CSUBS_BUG), pytest.param(4, marks=CSUBS_BUG)])
def test_controlled_subtract(n):
    qc = QCircuit(2 * n + 3)
    ctrl, c, a, b = 0, [1], list(range(2, n + 2)), list(range(n + 2, 2 * n + 3))
    substractors.apply_csubs(qc, ctrl, c, a, b)
    inv = QCircuit(2 * n + 3)
    substractors.apply_un_csubs(inv, ctrl, c, a, b)
    mod = 2 ** (n + 1)
    for on, x, y in product((0, 1), range(2**n), range(2**n)):
        out = _run(qc, [([ctrl], on), (a, x), (b, y)])
        assert read_int(out, b) == ((y - x) % mod if on else y)
        assert read_int(classical_run(inv, out), b) == y


@pytest.mark.parametrize("n", N)
def test_leq(n):
    qc = comparators.leq(n)
    c, a, b, res = [0], list(range(1, n + 1)), list(range(n + 1, 2 * n + 1)), [2 * n + 1]
    for x, y in product(range(2**n), range(2**n)):
        out = _run(qc, [(a, x), (b, y)])
        assert read_int(out, res) == int(x <= y), (x, y)
        assert (read_int(out, a), read_int(out, b), read_int(out, c)) == (x, y, 0)


@pytest.mark.parametrize("n", N)
@pytest.mark.parametrize("op, expected", [("eq", lambda x, y: x == y), ("neq", lambda x, y: x != y)])
def test_eq_neq_restore_inputs_and_ancillas(n, op, expected):
    a, b, res = list(range(n)), list(range(n, 2 * n)), 2 * n
    anc = list(range(2 * n + 1, 2 * n + 1 + max(0, n - 2)))
    qc = QCircuit(2 * n + 1 + len(anc))
    getattr(comparators, f"apply_{op}")(qc, a, b, res, anc or None)
    getattr(comparators, f"apply_un_{op}")(qc, a, b, res, anc or None)  # self-inverse pair
    fwd = QCircuit(qc.num_qubits)
    getattr(comparators, f"apply_{op}")(fwd, a, b, res, anc or None)
    for x, y in product(range(2**n), range(2**n)):
        out = _run(fwd, [(a, x), (b, y)])
        assert out[res] == int(expected(x, y))
        assert (read_int(out, a), read_int(out, b), read_int(out, anc)) == (x, y, 0)
        assert read_int(_run(qc, [(a, x), (b, y)]), [res]) == 0


def test_comparator_validation():
    qc = QCircuit(8)
    with pytest.raises(ValueError):
        comparators.apply_eq(qc, [0, 1], [2], 3)
    with pytest.raises(ValueError):
        comparators.apply_eq(qc, [0, 1, 2], [3, 4, 5], 6)  # 3 bits need an ancilla
    with pytest.raises(ValueError):
        comparators.leq(0)


def _check_popcount(n, anc_width):
    width = max(1, (n - 1).bit_length()) + 2
    carry, a = [0], list(range(1, n + 1))
    b = list(range(n + 1, n + 1 + width))
    anc = list(range(n + 1 + width, n + 1 + width + anc_width))
    qc = QCircuit(anc[-1] + 1)
    counting.apply_popcount(qc, carry, a, b, anc)
    inv = QCircuit(qc.num_qubits)
    counting.apply_un_popcount(inv, carry, a, b, anc)
    for x in range(2**n):
        out = _run(qc, [(a, x)])
        assert read_int(out, b) == bin(x).count("1"), x
        assert (read_int(out, a), read_int(out, anc), read_int(out, carry)) == (x, 0, 0)
        assert read_int(classical_run(inv, out), b) == 0


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_popcount_with_ancilla_as_wide_as_accumulator(n):
    _check_popcount(n, anc_width=max(1, (n - 1).bit_length()) + 2)


@pytest.mark.parametrize("n", [1, 2, 3, pytest.param(4, marks=POPCOUNT_BUG), pytest.param(5, marks=POPCOUNT_BUG)])
def test_popcount_with_documented_minimal_ancilla(n):
    _check_popcount(n, anc_width=2)


def test_popcount_rejects_small_accumulator():
    with pytest.raises(ValueError):
        counting.apply_popcount(QCircuit(10), [0], [1, 2, 3, 4], [5], [6, 7])


def test_swaps():
    qc = QCircuit(7)
    swaps.apply_swap(qc, 0, 1)
    swaps.apply_cswap(qc, 2, 3, 4)
    for bits in product(*[(0, 1)] * 5):
        out = classical_run(qc, list(bits) + [0, 0])
        assert out[0] == bits[1] and out[1] == bits[0]
        if bits[2]:
            assert (out[3], out[4]) == (bits[4], bits[3])
        else:
            assert (out[3], out[4]) == (bits[3], bits[4])


@pytest.mark.parametrize("controlled", [False, True])
def test_register_swaps(controlled):
    n = 3
    a, b, ctrl = list(range(n)), list(range(n, 2 * n)), 2 * n
    qc = QCircuit(2 * n + 1)
    if controlled:
        swaps.apply_register_cswap(qc, ctrl, a, b)
    else:
        swaps.apply_register_swap(qc, a, b)
    for x, y, on in product(range(2**n), range(2**n), (0, 1)):
        out = _run(qc, [(a, x), (b, y), ([ctrl], on)])
        swapped = on or not controlled
        assert (read_int(out, a), read_int(out, b)) == ((y, x) if swapped else (x, y))
    with pytest.raises(ValueError):
        swaps.apply_register_swap(qc, [0, 1], [2])


@pytest.mark.parametrize("fn", [adders.add, adders.un_add, adders.cadd, substractors.subs])
def test_standalone_rejects_non_positive_size(fn):
    with pytest.raises(ValueError):
        fn(0)


def test_adder_register_validation():
    qc = QCircuit(10)
    with pytest.raises(ValueError):
        adders.apply_add(qc, [0, 1], [2], [3, 4])  # carry must be 1 qubit
    with pytest.raises(ValueError):
        adders.apply_add(qc, [0], [1, 2], [3, 4])  # b must be len(a)+1
