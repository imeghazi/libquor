"""NumpyFastRunner product-state sampling above 64 qubits (regression: the
leading qubits used to read as 0 because of an int64 overflow)."""

import numpy as np
import pytest

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.runners import NumpyFastRunner



@pytest.mark.parametrize("q", [63, 64, 65, 100, 237])
def test_deterministic_pattern_is_read_exactly(q):
    pattern = "".join("1" if (i % 3 == 0 or i < 5) else "0" for i in range(q))
    qc = QCircuit(q)
    for i, ch in enumerate(pattern):
        if ch == "1":
            qc.x(i)
    qc.ensure_clbits(q)
    qc.measure_all(qubits=range(q), clbits=range(q))
    runner = NumpyFastRunner()
    counts = runner.execute_compiled(runner.compile(qc), {}, 50)
    assert counts == {pattern: 50}


@pytest.mark.parametrize("q", [64, 65, 130])
def test_uniform_bits_on_every_position(q):
    qc = QCircuit(q)
    for i in range(q):
        qc.ry(np.pi / 2, i)
    qc.ensure_clbits(q)
    qc.measure_all(qubits=range(q), clbits=range(q))
    runner = NumpyFastRunner()
    np.random.seed(0)
    counts = runner.execute_compiled(runner.compile(qc), {}, 4000)
    freq = np.zeros(q)
    for b, k in counts.items():
        assert len(b) == q
        freq += k * np.frombuffer(b.encode(), dtype=np.uint8).astype(float) - k * ord("0")
    freq /= 4000
    assert np.all(np.abs(freq - 0.5) < 0.05)
    assert sum(counts.values()) == 4000
