"""
NumpyFastRunner's samplers (runners/_sampling.py): the default draws from
numpy's Generator over SFC64, one stream per point seeded from np.random;
legacy_sampling=True draws from np.random itself, as before.
"""

import contextlib
import io

import numpy as np
import pytest

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.parameter import Parameter
from quantum_or_lib.runners import _sampling
from quantum_or_lib.runners.numpy_runner import NumpyFastRunner


def _runner(legacy):
    with contextlib.redirect_stdout(io.StringIO()):
        return NumpyFastRunner(legacy_sampling=legacy)


def _circuit(entangled, n=4):
    qc = QCircuit(n)
    for q in range(n):
        qc.ry(Parameter(f"t{q}"), q)
    if entangled:
        qc.cx(0, 1)
    qc.ensure_clbits(n)
    qc.measure_all()
    return qc


def _points(n=4, B=3):
    rng = np.random.default_rng(7)
    return [{f"t{q}": float(v) for q, v in enumerate(row)} for row in rng.uniform(-2.5, 2.5, (B, n))]


def test_point_seeds_at_once_equal_one_by_one():
    np.random.seed(11)
    together = _sampling.point_seeds(5)
    np.random.seed(11)
    alone = [_sampling.point_seeds(1)[0] for _ in range(5)]
    assert together.tolist() == alone


def test_bernoulli_bits_is_u_less_than_p_from_each_points_generator():
    p = np.array([[0.0, 0.3, 1.0], [0.5, 0.9, 0.01]])
    seeds = np.array([3, 2**62 + 5])
    bits = _sampling.bernoulli_bits(p, 50, seeds)
    for b, seed in enumerate(seeds):
        u = np.random.Generator(np.random.SFC64(int(seed))).random((50, 3))
        np.testing.assert_array_equal(bits[b], (u < p[b]).astype(np.uint8))


@pytest.mark.parametrize("entangled", [False, True], ids=["product", "statevector"])
@pytest.mark.parametrize("legacy", [False, True], ids=["sfc64", "legacy"])
def test_np_random_seed_reproduces_runs(legacy, entangled):
    runner = _runner(legacy)
    compiled = runner.compile(_circuit(entangled))
    runs = []
    for _ in range(2):
        np.random.seed(5)
        runs.append([c.to_dict() for c in runner.execute_compiled(compiled, _points(), 300)])
    assert runs[0] == runs[1]


@pytest.mark.parametrize("entangled", [False, True], ids=["product", "statevector"])
def test_legacy_and_default_draw_different_samples(entangled):
    counts = []
    for legacy in (True, False):
        runner = _runner(legacy)
        np.random.seed(5)
        counts.append(runner.execute_compiled(runner.compile(_circuit(entangled)), _points()[0], 300).to_dict())
    assert counts[0] != counts[1]


def test_legacy_product_state_draws_np_random_directly():
    """legacy_sampling: one np.random.random((B, shots, q)) < p, as before."""
    runner = _runner(True)
    qc = QCircuit(2)
    qc.x(1)  # p = (0, 1): every shot is 01, and B * shots * q numbers are drawn
    qc.ensure_clbits(2)
    qc.measure_all()
    np.random.seed(9)
    counts = runner.execute_compiled(runner.compile(qc), [{}, {}], 40)
    after = np.random.random()
    np.random.seed(9)
    np.random.random((2, 40, 2))
    assert after == np.random.random()
    assert [c.to_dict() for c in counts] == [{"01": 40}, {"01": 40}]
