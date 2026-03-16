"""
quantum_or_lib/arithmetic/swaps.py

Swap and controlled swap (Fredkin) operations on individual qubits and registers.

Public API:
    apply_swap(qc, a, b)                    plain swap of two qubits
    apply_cswap(qc, ctrl, a, b)             controlled swap of two qubits (Fredkin)
    apply_register_swap(qc, a, b)           plain swap of two registers
    apply_register_cswap(qc, ctrl, a, b)    controlled swap of two registers
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.arithmetic._validation import check_same_size, check_non_empty


def apply_swap(qc: QCircuit, a, b):
    """
    Plain swap of two qubits: (a, b) → (b, a)
    Decomposed as 3 CX gates.

    Args:
        qc: QCircuit to append gates to.
        a:  first qubit.
        b:  second qubit.

    Returns:
        None. Modifies qc in place.
    """
    qc.cx(a, b)
    qc.cx(b, a)
    qc.cx(a, b)


def apply_cswap(qc: QCircuit, ctrl, a, b):
    """
    Controlled swap of two qubits (Fredkin gate).
    If ctrl=1: (a, b) → (b, a). Otherwise no-op.
    Decomposed as 3 Toffoli (CCX) gates.

    Args:
        qc:   QCircuit to append gates to.
        ctrl: control qubit.
        a:    first qubit.
        b:    second qubit.

    Returns:
        None. Modifies qc in place.
    """
    qc.ccx(ctrl, a, b)
    qc.ccx(ctrl, b, a)
    qc.ccx(ctrl, a, b)


def apply_register_swap(qc: QCircuit, a: list, b: list):
    """
    Plain swap of two qubit registers element-wise: (a, b) → (b, a)

    Args:
        qc: QCircuit to append gates to.
        a:  first register, n qubits.
        b:  second register, must be the same size as a.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_same_size(a, b)
    for i in range(len(a)):
        apply_swap(qc, a[i], b[i])


def apply_register_cswap(qc: QCircuit, ctrl, a: list, b: list):
    """
    Controlled swap of two qubit registers element-wise.
    If ctrl=1: (a, b) → (b, a). Otherwise no-op.

    Args:
        qc:   QCircuit to append gates to.
        ctrl: control qubit.
        a:    first register, n qubits.
        b:    second register, must be the same size as a.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if a and b have different sizes.
        ValueError: if a is empty.
    """
    check_non_empty(a, "a")
    check_same_size(a, b)
    for i in range(len(a)):
        apply_cswap(qc, ctrl, a[i], b[i])
