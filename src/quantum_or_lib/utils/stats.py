"""
quantum_or_lib/utils/stats.py

Statistical utilities for analysing classical optimisation data,
convergence curves, and algorithm performance.

Public API:
    moving_average(x, window)   centred moving average of a 1D array
"""

import numpy as np


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """
    Computes a centred moving average over a 1D array.

    For interior points, averages over `window` neighbours on each side.
    For boundary points, averages only over the available neighbours
    in one direction.

    Args:
        x:      1D numpy array of values.
        window: number of neighbours to average on each side.

    Returns:
        1D numpy array of the same length as x, containing the
        centred moving average at each position.

    Raises:
        ValueError: if window <= 0.
        ValueError: if x is empty.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}.")
    if len(x) == 0:
        raise ValueError("Input array x must not be empty.")

    n = len(x)
    values = np.zeros(n)

    for i in range(n):
        if i == 0:
            neighbours = [
                abs(x[i] - x[j]) for j in range(i + 1, min(i + window + 1, n))
            ]
        elif i == n - 1:
            neighbours = [abs(x[i] - x[j]) for j in range(max(i - window, 0), i)]
        else:
            right = [abs(x[i] - x[j]) for j in range(i + 1, min(i + window + 1, n))]
            left = [abs(x[i] - x[j]) for j in range(max(i - window, 0), i)]
            neighbours = right + left

        values[i] = np.mean(neighbours) if neighbours else 0.0

    return values
