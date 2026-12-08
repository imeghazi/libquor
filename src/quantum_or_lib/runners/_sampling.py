"""
quantum_or_lib/runners/_sampling.py

Random sampling of NumpyFastRunner (its default; legacy_sampling=True keeps
the former draws from the global np.random).

Only standard numpy samplers: numpy's Generator over its SFC64 bit
generator (Small Fast Chaotic, one of numpy's bundled bit generators,
passes the TestU01 / PractRand test batteries), the fastest of them here
(numpy's default PCG64 is ~10% slower). A measured bit is 1 when u < p,
u = Generator.random() uniform in [0, 1).

One stream per point. Every point of an execute_compiled call gets its own
generator, seeded by a number drawn from the global np.random
(point_seeds). Consequences:
    - np.random.seed still makes runs reproducible;
    - a list of points gives exactly what one call per point gives (one
      seed per point, drawn in order either way);
    - the points do not depend on each other.
"""

import numpy as np


def point_seeds(n_points: int) -> np.ndarray:
    """
    One seed per point, drawn from the global np.random (in order: n
    points at once draw what n calls of one point would draw).
    """
    return np.random.randint(0, 2**63 - 1, size=n_points, dtype=np.int64)


def generator(seed) -> np.random.Generator:
    """The generator of one point."""
    return np.random.Generator(np.random.SFC64(int(seed)))


def bernoulli_bits(probabilities: np.ndarray, shots: int, seeds: np.ndarray) -> np.ndarray:
    """
    Independent bits, bits[b, s, j] = 1 with probability probabilities[b, j]
    (u < p, u = Generator.random()): shots draws of each point b from the
    generator of seeds[b].

    Args:
        probabilities: (B, q) probabilities of measuring 1.
        shots:         draws per point.
        seeds:         (B,) seeds (point_seeds).

    Returns:
        (B, shots, q) uint8 bits.
    """
    B, q = probabilities.shape
    bits = np.empty((B, shots, q), dtype=np.uint8)
    for b in range(B):
        u = generator(seeds[b]).random((shots, q))
        np.less(u, probabilities[b], out=bits[b], casting="unsafe")
    return bits


def categorical(probabilities: np.ndarray, shots: int, seed) -> np.ndarray:
    """shots indices drawn with the given probabilities (Generator.choice)."""
    return generator(seed).choice(len(probabilities), size=shots, p=probabilities)
