"""
quantum_or_lib/arithmetic/counting.py

Population count (popcount / Hamming weight).

Counts the number of set bits in a register and accumulates the result
into an output register using the ripple-carry adder.

Public API:
    apply_popcount(qc, carry, a, b, anc)     in-place popcount
    apply_un_popcount(qc, carry, a, b, anc)  inverse
"""

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.arithmetic.adders import apply_add, apply_un_add
from quantum_or_lib.arithmetic._validation import (
    check_carry,
    check_non_empty,
    check_popcount_accumulator,
    check_popcount_ancilla,
)


def apply_popcount(qc: QCircuit, carry: list, a: list, b: list, anc: list):
    """
    Counts the number of set bits in register a, accumulated into b.

    For each bit a[i]: encodes it into anc[0], adds anc into b, then unencodes.
    Both a and anc are fully restored after the operation.

    Args:
        qc:    QCircuit to append gates to.
        carry: carry register for the adder, must contain exactly 1 qubit.
        a:     input register (bits to count), n qubits.
        b:     accumulator register. Must have at least ceil(log2(n))+2 qubits
               to hold values up to n without overflow.
        anc:   ancilla register used as single-bit value input to the adder.
               anc[0] is the value qubit; remaining qubits serve as adder ancillas.
               Must have at least 2 qubits.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if carry does not have exactly 1 qubit.
        ValueError: if a is empty.
        ValueError: if b is too small to hold the popcount of a.
        ValueError: if anc has fewer than 2 qubits.
    """
    check_carry(carry)
    check_non_empty(a, "a")
    check_popcount_accumulator(a, b)
    check_popcount_ancilla(anc)

    for i in range(len(a)):
        qc.cx(a[i], anc[0])
        apply_add(qc, carry, anc[:-1], b)
        qc.cx(a[i], anc[0])


def apply_un_popcount(qc: QCircuit, carry: list, a: list, b: list, anc: list):
    """
    Inverse of apply_popcount. Restores b and anc to their initial state.
    Must be called with identical arguments as apply_popcount.

    Args:
        qc:    QCircuit to append gates to.
        carry: carry register for the adder, must contain exactly 1 qubit.
        a:     input register, n qubits.
        b:     accumulator register holding the popcount result.
        anc:   ancilla register, must have at least 2 qubits.

    Returns:
        None. Modifies qc in place.

    Raises:
        ValueError: if carry does not have exactly 1 qubit.
        ValueError: if a is empty.
        ValueError: if b is too small to hold the popcount of a.
        ValueError: if anc has fewer than 2 qubits.
    """
    check_carry(carry)
    check_non_empty(a, "a")
    check_popcount_accumulator(a, b)
    check_popcount_ancilla(anc)

    for i in range(len(a) - 1, -1, -1):
        qc.cx(a[i], anc[0])
        apply_un_add(qc, carry, anc[:-1], b)
        qc.cx(a[i], anc[0])
