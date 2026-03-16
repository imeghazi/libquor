"""
quantum_or_lib/arithmetic/comparators.py

Quantum comparators: less-than-or-equal, equality, inequality.

Public API:
    apply_leq(qc, c, a, b, res)             in-place: res |= (a <= b)
    apply_eq(qc, a, b, res, ancillas)       in-place: res |= (a == b)
    apply_un_eq(qc, a, b, res, ancillas)    inverse of apply_eq
    apply_neq(qc, a, b, res, ancillas)      in-place: res |= (a != b)
    apply_un_neq(qc, a, b, res, ancillas)   inverse of apply_neq
    leq(n, backend)                         standalone QCircuit
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.arithmetic._building_blocks import _uma, _un_uma
from quantum_or_lib.arithmetic._validation import (
    check_positive,
    check_carry,
    check_same_size,
    check_non_empty,
    check_ancillas_for_mcx,
)


# ---------------------------------------------------------------------------
# Less-than-or-equal: res = (a <= b)
# ---------------------------------------------------------------------------


def apply_leq(qc: QCircuit, c: list, a: list, b: list, res):
    """
    Computes res |= (a <= b) using the ripple-carry structure.
    Partially uncomputes the adder to read the overflow bit into res,
    then recomputes to restore a and b.

    Args:
        qc:  QCircuit to append gates to.
        c:   carry register, must contain exactly 1 qubit.
        a:   value register, n qubits.
        b:   value register, must be the same size as a (no overflow bit).
        res: single output qubit, flipped if a <= b.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if c does not have exactly 1 qubit.
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_carry(c)
    check_same_size(a, b)
    n = len(a)

    _un_uma(qc, c[0], a[0], b[0])
    for i in range(1, n):
        qc.barrier()
        _un_uma(qc, a[i - 1], a[i], b[i])

    qc.barrier()
    qc.cx(a[n - 1], res)
    qc.x(res)

    for i in range(n - 1, 0, -1):
        qc.barrier()
        _uma(qc, a[i - 1], a[i], b[i])
    qc.barrier()
    _uma(qc, c[0], a[0], b[0])


# ---------------------------------------------------------------------------
# Equality: res = (a == b)
# ---------------------------------------------------------------------------


def apply_eq(qc: QCircuit, a: list, b: list, res, ancillas: list = None):
    """
    Computes res |= (a == b).
    XORs b with a, checks all bits are zero via MCX, then uncomputes the XOR.
    Register b is fully restored to its original value after the operation.

    Args:
        qc:       QCircuit to append gates to.
        a:        first value register, n qubits.
        b:        second value register, must be the same size as a.
                  Used as scratch space but fully restored.
        res:      single output qubit, flipped if a == b.
        ancillas: ancilla qubits for MCX decomposition.
                  Required if len(b) > 2.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
        ValueError: if not enough ancillas are provided for MCX.
    """
    check_non_empty(a, "a")
    check_same_size(a, b)
    check_ancillas_for_mcx(b, ancillas)

    for i in range(len(a)):
        qc.cx(a[i], b[i])
        qc.x(b[i])

    qc.mcx(b, res, ancillas)

    for i in range(len(a)):
        qc.x(b[i])
        qc.cx(a[i], b[i])


def apply_un_eq(qc: QCircuit, a: list, b: list, res, ancillas: list = None):
    """
    Inverse of apply_eq. Identical circuit since eq is self-inverse.

    Args:
        qc:       QCircuit to append gates to.
        a:        first value register, n qubits.
        b:        second value register, must be the same size as a.
        res:      single output qubit.
        ancillas: ancilla qubits for MCX decomposition.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
        ValueError: if not enough ancillas are provided for MCX.
    """
    apply_eq(qc, a, b, res, ancillas)


# ---------------------------------------------------------------------------
# Inequality: res = (a != b)
# ---------------------------------------------------------------------------


def apply_neq(qc: QCircuit, a: list, b: list, res, ancillas: list = None):
    """
    Computes res |= (a != b).
    Implemented as apply_eq followed by X on res.

    Args:
        qc:       QCircuit to append gates to.
        a:        first value register, n qubits.
        b:        second value register, must be the same size as a.
        res:      single output qubit, flipped if a != b.
        ancillas: ancilla qubits for MCX decomposition.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
        ValueError: if not enough ancillas are provided for MCX.
    """
    apply_eq(qc, a, b, res, ancillas)
    qc.x(res)


def apply_un_neq(qc: QCircuit, a: list, b: list, res, ancillas: list = None):
    """
    Inverse of apply_neq.

    Args:
        qc:       QCircuit to append gates to.
        a:        first value register, n qubits.
        b:        second value register, must be the same size as a.
        res:      single output qubit.
        ancillas: ancilla qubits for MCX decomposition.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
        ValueError: if not enough ancillas are provided for MCX.
    """
    qc.x(res)
    apply_un_eq(qc, a, b, res, ancillas)


# ---------------------------------------------------------------------------
# Standalone subcircuit factory
# ---------------------------------------------------------------------------


def leq(n: int, backend: str = "pytket") -> QCircuit:
    """
    Returns a standalone QCircuit implementing res = (a <= b).

    Args:
        n:       number of qubits per value register.
        backend: target backend, 'pytket' (default) or 'qiskit'.

    Returns:
        QCircuit with 2n+2 qubits.
        Qubit layout: [carry(1), a(n), b(n), res(1)]

    Raises:
        ValueError: if n <= 0.
    """
    check_positive(n)
    qc = QCircuit(2 * n + 2, backend=backend, name="Leq")
    c = [0]
    a = list(range(1, n + 1))
    b = list(range(n + 1, 2 * n + 1))
    res = 2 * n + 1
    apply_leq(qc, c, a, b, res)
    return qc
