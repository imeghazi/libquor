"""
quantum_or_lib/primitives/mixers.py

Builders for QAOA mixer Hamiltonians, returned as plain (coeff, pauli_str)
lists so they can be returned as is from QAOAMixin.get_mixer_hamiltonian()
or concatenated.

    def get_mixer_hamiltonian(self):
        # one-hot constraint on each group of qubits (e.g. TSP rows)
        return [
            term
            for group in self.one_hot_groups
            for term in xy_mixer(self.num_qubits, group, topology="ring")
        ]
"""

from collections.abc import Sequence


def pauli_string(num_qubits: int, ops: dict[int, str]) -> str:
    """
    Build a Pauli string with ops[q] on qubit q and 'I' elsewhere.

    Example: pauli_string(4, {0: "X", 2: "Z"}) == "XIZI"
    """
    for q in ops:
        if not 0 <= q < num_qubits:
            raise ValueError(f"qubit {q} out of range for {num_qubits} qubits.")
    return "".join(ops.get(q, "I") for q in range(num_qubits))


def x_mixer(num_qubits: int, qubits: Sequence[int] | None = None, coeff: float = 1.0) -> list:
    """
    Transverse-field mixer sum_q coeff * X_q (the standard QAOA mixer).

    Args:
        num_qubits: total number of qubits (Pauli string length).
        qubits:     qubits to mix; defaults to all of them.
        coeff:      coefficient of every term.
    """
    qubits = range(num_qubits) if qubits is None else qubits
    return [(coeff, pauli_string(num_qubits, {q: "X"})) for q in qubits]


def xy_mixer(
    num_qubits: int,
    qubits: Sequence[int],
    topology: str = "ring",
    coeff: float = 0.5,
) -> list:
    """
    XY (hopping) mixer sum_{(i,j)} coeff * (X_i X_j + Y_i Y_j).

    It preserves the Hamming weight of `qubits`, so a one-hot state stays
    one-hot. With the default coeff=0.5 each pair term is the hopping operator
    |01><10| + |10><01|.

    Terms are ordered so that pairs sharing no qubit come together (for a ring,
    even edges then odd edges: the usual parity-partitioned XY mixer). Pairs
    that share a qubit do not commute, so with "ring" or "complete" one QAOA
    layer applies one Trotter step of the mixer, which is still a valid
    weight-preserving mixer.

    Args:
        num_qubits: total number of qubits (Pauli string length).
        qubits:     qubits the mixer acts on (at least 2).
        topology:   "ring", "chain" or "complete".
        coeff:      coefficient of each XX and YY term.

    Raises:
        ValueError: on fewer than 2 qubits, duplicates or an unknown topology.
    """
    qubits = list(qubits)
    if len(qubits) < 2:
        raise ValueError("xy_mixer needs at least 2 qubits.")
    if len(set(qubits)) != len(qubits):
        raise ValueError(f"xy_mixer: duplicate qubits in {qubits}.")

    m = len(qubits)
    if topology == "chain":
        edges = [(k, k + 1) for k in range(m - 1)]
    elif topology == "ring":
        edges = [(k, (k + 1) % m) for k in range(m if m > 2 else 1)]
    elif topology == "complete":
        edges = [(a, b) for a in range(m) for b in range(a + 1, m)]
    else:
        raise ValueError(
            f"Unknown topology {topology!r}; use 'ring', 'chain' or 'complete'."
        )

    if topology in ("chain", "ring"):
        edges = edges[0::2] + edges[1::2]

    terms = []
    for a, b in edges:
        i, j = qubits[a], qubits[b]
        terms.append((coeff, pauli_string(num_qubits, {i: "X", j: "X"})))
        terms.append((coeff, pauli_string(num_qubits, {i: "Y", j: "Y"})))
    return terms
