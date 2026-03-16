"""
quantum_or_lib/arithmetic/_validation.py

Shared validation helpers for all arithmetic operations.
All functions raise ValueError with a descriptive message on failure.
Not part of the public API.
"""

import math


def check_positive(n: int, name: str = "n"):
    """
    Checks that n is a strictly positive integer.

    Args:
        n:    value to check.
        name: variable name used in the error message.

    Returns:
        None

    Raises:
        ValueError: if n <= 0.
    """
    if n <= 0:
        raise ValueError(f"'{name}' must be a positive integer, got {n}.")


def check_carry(c: list, name: str = "c"):
    """
    Checks that the carry register contains exactly 1 qubit.

    Args:
        c:    carry register to check.
        name: variable name used in the error message.

    Returns:
        None

    Raises:
        ValueError: if len(c) != 1.
    """
    if len(c) != 1:
        raise ValueError(
            f"Carry register '{name}' must contain exactly 1 qubit, got {len(c)}."
        )


def check_overflow_register(a: list, b: list, name_a: str = "a", name_b: str = "b"):
    """
    Checks that register b has at least len(a)+1 qubits.
    The extra qubit is required to hold the overflow bit after addition.
    b may be larger than len(a)+1 to support chained additions.

    Args:
        a:      value register.
        b:      accumulator register (must be len(a)+1).
        name_a: variable name for a used in the error message.
        name_b: variable name for b used in the error message.

    Returns:
        None

    Raises:
        ValueError: if len(b) != len(a) + 1.
    """
    if len(b) < len(a) + 1:
        raise ValueError(
            f"Register '{name_b}' must have at least len({name_a})+1 = {len(a) + 1} "
            f"qubits to hold the overflow bit, got {len(b)}."
        )


def check_same_size(a: list, b: list, name_a: str = "a", name_b: str = "b"):
    """
    Checks that two registers have the same number of qubits.

    Args:
        a:      first register.
        b:      second register.
        name_a: variable name for a used in the error message.
        name_b: variable name for b used in the error message.

    Returns:
        None

    Raises:
        ValueError: if len(a) != len(b).
    """
    if len(a) != len(b):
        raise ValueError(
            f"Registers '{name_a}' and '{name_b}' must have the same number of "
            f"qubits, got {len(a)} and {len(b)}."
        )


def check_non_empty(register: list, name: str):
    """
    Checks that a register is not empty.

    Args:
        register: register to check.
        name:     variable name used in the error message.

    Returns:
        None

    Raises:
        ValueError: if the register is empty.
    """
    if len(register) == 0:
        raise ValueError(f"Register '{name}' must contain at least 1 qubit, got 0.")


def check_ancillas_for_mcx(controls: list, ancillas, name: str = "ancillas"):
    """
    Checks that enough ancilla qubits are provided for MCX ladder decomposition.
    MCX with n controls requires at least n-2 ancillas (for n > 2).

    Args:
        controls:  list of control qubits.
        ancillas:  ancilla qubits provided (list or None).
        name:      variable name used in the error message.

    Returns:
        None

    Raises:
        ValueError: if not enough ancillas are provided.
    """
    needed = len(controls) - 2
    if needed <= 0:
        return
    count = len(ancillas) if ancillas is not None else 0
    if count < needed:
        raise ValueError(
            f"MCX with {len(controls)} controls requires at least {needed} "
            f"ancilla qubit(s) in '{name}', got {count}."
        )


def check_popcount_accumulator(a: list, b: list, name_b: str = "b"):
    """
    Checks that the accumulator register b is large enough to hold the
    popcount of register a. The popcount of an n-qubit register fits in
    ceil(log2(n))+1 bits, plus 1 extra for adder overflow.

    Args:
        a:      input register whose bits are being counted.
        b:      accumulator register.
        name_b: variable name for b used in the error message.

    Returns:
        None

    Raises:
        ValueError: if b is too small.
    """
    if len(a) == 0:
        return
    min_bits = math.floor(math.log2(len(a))) + 1
    needed = min_bits + 1  # +1 for adder overflow
    if len(b) < needed:
        raise ValueError(
            f"Accumulator '{name_b}' needs at least {needed} qubits to hold "
            f"the popcount of a {len(a)}-qubit register, got {len(b)}."
        )


def check_popcount_ancilla(anc: list, name: str = "anc"):
    """
    Checks that the ancilla register for popcount has at least 2 qubits.
    anc[0] is used as the single-bit value input to the adder;
    the remaining qubits serve as adder ancillas.

    Args:
        anc:  ancilla register.
        name: variable name used in the error message.

    Returns:
        None

    Raises:
        ValueError: if len(anc) < 2.
    """
    if len(anc) < 2:
        raise ValueError(
            f"Ancilla register '{name}' must have at least 2 qubits for popcount "
            f"(anc[0] is the value qubit, rest feed the adder), got {len(anc)}."
        )
