"""
quantum_or_lib/utils/results.py

Quantum measurement result processing utilities.

Handles conversion and analysis of raw measurement count dictionaries
returned by simulators and real backends.

Public API:
    counts_to_array(counts)      dict of bitstring→count to structured numpy array
    invert_bitstrings(counts)    reverse all bitstrings in a counts dict
    find_most_frequent(counts)   return the most frequent bitstring
"""

import numpy as np


def counts_to_array(counts: dict) -> np.ndarray:
    """
    Converts a measurement counts dictionary to a structured numpy array.

    Args:
        counts: dict mapping bitstring (str) to occurrence count (int),
                as returned by Qiskit's result.get_counts() or equivalent.

    Returns:
        Structured numpy array with fields:
            'index' (U64): bitstring
            'occur' (int): number of occurrences
        Sorted by insertion order of the input dict.

    Raises:
        ValueError: if counts is empty.
    """
    if not counts:
        raise ValueError("counts dict is empty.")
    dtype = np.dtype([("index", "U64"), ("occur", int)])
    return np.fromiter(counts.items(), dtype=dtype, count=len(counts))


def invert_bitstrings(counts: dict) -> dict:
    """
    Reverses all bitstrings in a counts dictionary.

    Useful when a backend returns bitstrings in a different qubit ordering
    than expected (e.g. Qiskit's little-endian vs big-endian convention).

    Args:
        counts: dict mapping bitstring (str) to occurrence count (int).

    Returns:
        New dict with all bitstrings reversed, counts unchanged.
    """
    return {k[::-1]: v for k, v in counts.items()}


def find_most_frequent(counts: dict) -> str:
    """
    Returns the bitstring with the highest occurrence count.

    Args:
        counts: dict mapping bitstring (str) to occurrence count (int).

    Returns:
        The bitstring with the highest count.

    Raises:
        ValueError: if counts is empty.
    """
    if not counts:
        raise ValueError("counts dict is empty.")
    return max(counts, key=counts.get)
