"""
quantum_or_lib/arithmetic/adders.py

Ripple-carry adder and its controlled variant.
Reference: Cuccaro et al. (2004)

Qubit layout (shared across all functions):
    c   : 1 carry qubit
    a   : n qubits  (input value)
    b   : n+1 qubits (accumulator, extra bit for overflow)
    total: 2n+2 qubits

Public API:
    apply_add(qc, c, a, b)                  in-place: (c, a, b) → (c, a, a+b)
    apply_un_add(qc, c, a, b)               in-place inverse
    apply_cadd(qc, ctrl, c, a, b, ancillas) in-place controlled addition
    apply_un_cadd(qc, ctrl, c, a, b, anc)   in-place inverse controlled addition
    add(n, backend)                         standalone QCircuit
    un_add(n, backend)                      standalone inverse QCircuit
    cadd(n, backend)                        standalone controlled QCircuit
    un_cadd(n, backend)                     standalone inverse controlled QCircuit
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.arithmetic._building_blocks import (
    _maj,
    _uma,
    _un_maj,
    _un_uma,
    _cmaj,
    _cuma,
    _un_cmaj,
    _un_cuma,
)
from quantum_or_lib.arithmetic._validation import (
    check_positive,
    check_carry,
    check_overflow_register,
    check_non_empty,
)


# ---------------------------------------------------------------------------
# Internal layout helper
# ---------------------------------------------------------------------------


def _layout(n: int):
    """
    Builds qubit index lists for a standalone adder circuit of size 2n+2.

    Args:
        n: number of qubits per value register.

    Returns:
        Tuple (c, a, b) where:
            c = [0]               (carry, 1 qubit)
            a = [1 .. n]          (value a, n qubits)
            b = [n+1 .. 2n+1]    (accumulator b, n+1 qubits)
    """
    c = [0]
    a = list(range(1, n + 1))
    b = list(range(n + 1, 2 * n + 2))
    return c, a, b


# ---------------------------------------------------------------------------
# In-place operations
# ---------------------------------------------------------------------------


def apply_add(qc: QCircuit, c: list, a: list, b: list):
    """
    Ripple-carry addition in place: (c, a, b) → (c, a, a+b)

    Args:
        qc: QCircuit to append gates to.
        c:  carry register, must contain exactly 1 qubit.
        a:  value register, n qubits.
        b:  accumulator register, must contain at least len(a)+1 qubits.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if c does not have exactly 1 qubit.
        ValueError: if len(b) != len(a) + 1.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_carry(c)
    check_overflow_register(a, b)
    n = len(a)
    _maj(qc, c[0], a[0], b[0])
    for i in range(1, n):
        _maj(qc, a[i - 1], a[i], b[i])
    qc.cx(a[n - 1], b[n])
    for i in range(n - 1, 0, -1):
        _uma(qc, a[i - 1], a[i], b[i])
    _uma(qc, c[0], a[0], b[0])


def apply_un_add(qc: QCircuit, c: list, a: list, b: list):
    """
    Inverse ripple-carry addition in place: (c, a, a+b) → (c, a, b)

    Args:
        qc: QCircuit to append gates to.
        c:  carry register, must contain exactly 1 qubit.
        a:  value register, n qubits.
        b:  accumulator register, must contain at least len(a)+1 qubits.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if c does not have exactly 1 qubit.
        ValueError: if len(b) != len(a) + 1.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_carry(c)
    check_overflow_register(a, b)
    n = len(a)
    _un_uma(qc, c[0], a[0], b[0])
    for i in range(1, n):
        _un_uma(qc, a[i - 1], a[i], b[i])
    qc.cx(a[n - 1], b[n])
    for i in range(n - 1, 0, -1):
        _un_maj(qc, a[i - 1], a[i], b[i])
    _un_maj(qc, c[0], a[0], b[0])


def apply_cadd(qc: QCircuit, ctrl, c: list, a: list, b: list, ancillas: list = None):
    """
    Controlled ripple-carry addition in place.
    If ctrl=1: (c, a, b) → (c, a, a+b). Otherwise no-op.

    Args:
        qc:       QCircuit to append gates to.
        ctrl:     control qubit.
        c:        carry register, must contain exactly 1 qubit.
        a:        value register, n qubits.
        b:        accumulator register, must contain at least len(a)+1 qubits.
        ancillas: ancilla qubits for MCX decomposition.
                  The final MCX uses 2 controls, so no ancillas are needed
                  unless the controlled MAJ/UMA gates require them.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if c does not have exactly 1 qubit.
        ValueError: if len(b) != len(a) + 1.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_carry(c)
    check_overflow_register(a, b)
    n = len(a)
    _cmaj(qc, ctrl, c[0], a[0], b[0], ancillas)
    for i in range(1, n):
        _cmaj(qc, ctrl, a[i - 1], a[i], b[i], ancillas)
    qc.ccx(ctrl, a[n - 1], b[n])
    for i in range(n - 1, 0, -1):
        _cuma(qc, ctrl, a[i - 1], a[i], b[i], ancillas)
    _cuma(qc, ctrl, c[0], a[0], b[0], ancillas)


def apply_un_cadd(qc: QCircuit, ctrl, c: list, a: list, b: list, ancillas: list = None):
    """
    Inverse controlled ripple-carry addition in place.
    If ctrl=1: (c, a, a+b) → (c, a, b). Otherwise no-op.

    Args:
        qc:       QCircuit to append gates to.
        ctrl:     control qubit.
        c:        carry register, must contain exactly 1 qubit.
        a:        value register, n qubits.
        b:        accumulator register, must contain at least len(a)+1 qubits.
        ancillas: ancilla qubits for MCX decomposition.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if c does not have exactly 1 qubit.
        ValueError: if len(b) != len(a) + 1.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_carry(c)
    check_overflow_register(a, b)
    n = len(a)
    _un_cuma(qc, ctrl, c[0], a[0], b[0], ancillas)
    for i in range(1, n):
        _un_cuma(qc, ctrl, a[i - 1], a[i], b[i], ancillas)
    qc.ccx(ctrl, a[n - 1], b[n])
    for i in range(n - 1, 0, -1):
        _un_cmaj(qc, ctrl, a[i - 1], a[i], b[i], ancillas)
    _un_cmaj(qc, ctrl, c[0], a[0], b[0], ancillas)


# ---------------------------------------------------------------------------
# Standalone subcircuit factories
# ---------------------------------------------------------------------------


def add(n: int, backend: str = "pytket") -> QCircuit:
    """
    Returns a standalone QCircuit implementing (a, b) → (a, a+b).

    Args:
        n:       number of qubits per value register.
        backend: target backend, 'pytket' (default) or 'qiskit'.

    Returns:
        QCircuit with 2n+2 qubits.
        Qubit layout: [carry(1), a(n), b(n+1)]

    Raises:
        ValueError: if n <= 0.
    """
    check_positive(n)
    qc = QCircuit(2 * n + 2, backend=backend, name="Add")
    c, a, b = _layout(n)
    apply_add(qc, c, a, b)
    return qc


def un_add(n: int, backend: str = "pytket") -> QCircuit:
    """
    Returns a standalone QCircuit implementing (a, a+b) → (a, b).

    Args:
        n:       number of qubits per value register.
        backend: target backend, 'pytket' (default) or 'qiskit'.

    Returns:
        QCircuit with 2n+2 qubits.
        Qubit layout: [carry(1), a(n), b(n+1)]

    Raises:
        ValueError: if n <= 0.
    """
    check_positive(n)
    qc = QCircuit(2 * n + 2, backend=backend, name="InvAdd")
    c, a, b = _layout(n)
    apply_un_add(qc, c, a, b)
    return qc


def cadd(n: int, backend: str = "pytket") -> QCircuit:
    """
    Returns a standalone controlled-add QCircuit.
    If ctrl=1: (c, a, b) → (c, a, a+b). Otherwise no-op.

    Args:
        n:       number of qubits per value register.
        backend: target backend, 'pytket' (default) or 'qiskit'.

    Returns:
        QCircuit with 2n+3 qubits.
        Qubit layout: [ctrl(1), carry(1), a(n), b(n+1)]

    Raises:
        ValueError: if n <= 0.
    """
    check_positive(n)
    qc = QCircuit(2 * n + 3, backend=backend, name="CAdd")
    ctrl = 0
    c = [1]
    a = list(range(2, n + 2))
    b = list(range(n + 2, 2 * n + 3))
    apply_cadd(qc, ctrl, c, a, b)
    return qc


def un_cadd(n: int, backend: str = "pytket") -> QCircuit:
    """
    Returns a standalone inverse controlled-add QCircuit.
    If ctrl=1: (c, a, a+b) → (c, a, b). Otherwise no-op.

    Args:
        n:       number of qubits per value register.
        backend: target backend, 'pytket' (default) or 'qiskit'.

    Returns:
        QCircuit with 2n+3 qubits.
        Qubit layout: [ctrl(1), carry(1), a(n), b(n+1)]

    Raises:
        ValueError: if n <= 0.
    """
    check_positive(n)
    qc = QCircuit(2 * n + 3, backend=backend, name="InvCAdd")
    ctrl = 0
    c = [1]
    a = list(range(2, n + 2))
    b = list(range(n + 2, 2 * n + 3))
    apply_un_cadd(qc, ctrl, c, a, b)
    return qc
