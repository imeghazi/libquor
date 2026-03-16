"""
quantum_or_lib/utils/bits.py

Binary representation utilities.
Used internally by encoding functions to convert classical values
into qubit-ready bitfields.

Public API:
    bitfield(n)        integer to list of bits
    complement(b, n)   zero-pad a bitfield to length n
"""


def bitfield(n: int) -> list:
    """
    Converts a non-negative integer to a list of bits (MSB first).

    Args:
        n: non-negative integer to convert.

    Returns:
        List of integers (0 or 1), most significant bit first.
        Example: bitfield(6) → [1, 1, 0]

    Raises:
        ValueError: if n is negative.
    """
    if n < 0:
        raise ValueError(f"bitfield requires a non-negative integer, got {n}.")
    return [1 if digit == "1" else 0 for digit in bin(n)[2:]]


def complement(b: list, n: int) -> None:
    """
    Zero-pads a bitfield list to length n by appending zeros.
    Modifies b in place.

    Args:
        b: list of bits to pad.
        n: target length.

    Returns:
        None. Modifies b in place.

    Raises:
        ValueError: if n < len(b).
    """
    if n < len(b):
        raise ValueError(
            f"Target length {n} is smaller than current bitfield length {len(b)}."
        )
    for _ in range(n - len(b)):
        b.append(0)
