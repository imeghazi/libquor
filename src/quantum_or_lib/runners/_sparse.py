"""
quantum_or_lib/runners/_sparse.py

Sparse statevector simulation used by NumpyFastRunner: only the basis states
with a non-zero amplitude are stored.

    rows: (k, n) uint8, rows[r, q] = bit of qubit q in the r-th basis state
    amps: (k,) complex128, its amplitude

Cost per gate is O(k) instead of O(2^n), whatever the number of qubits, so it
suits circuits whose state stays sparse: Grover / QMF with reversible
oracles (k <= 2^(decision qubits + 1) however many ancillas), arithmetic,
basis-state circuits. On a dense state (an ansatz with rotations on every
qubit) k reaches 2^n and the dense statevector is faster.

Gates:
    permutations (x, cx, ccx, mcx, swap, cswap) move bits: k unchanged;
    diagonal gates (z, rz, p, cp) and y multiply amplitudes;
    branching gates (h, rx, ry) split every row in two, then rows equal
    after the gate are merged (their amplitudes added: interference) and
    amplitudes below EPS dropped.

Same gate conventions as the dense statevector: RX/RY/RZ(t) = exp(-i t/2 P),
P(l) = diag(1, e^{il}), CP(l) = phase e^{il} on |11>.
"""

import numpy as np

# Amplitudes whose modulus is below EPS are dropped after a branching gate
# (cancelled by interference).
EPS = 1e-12

_BRANCHING = {
    "h": lambda t: np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2),
    "rx": lambda t: np.array(
        [[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]]
    ),
    "ry": lambda t: np.array(
        [[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], dtype=np.complex128
    ),
}

# Gates that never increase the number of basis states.
NON_BRANCHING = frozenset(
    {"x", "y", "z", "rz", "p", "cx", "cp", "ccx", "mcx", "swap", "cswap", "measure", "barrier"}
)
BRANCHING = frozenset(_BRANCHING)


class SparseState:
    """Sparse statevector: basis-state rows and their amplitudes."""

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.rows = np.zeros((1, num_qubits), dtype=np.uint8)
        self.amps = np.ones(1, dtype=np.complex128)

    # ------------------------------------------------------------------
    # Gates
    # ------------------------------------------------------------------

    def _where(self, controls) -> np.ndarray:
        """Boolean mask of the rows where every control is 1."""
        if len(controls) == 1:
            return self.rows[:, controls[0]] == 1
        return np.all(self.rows[:, list(controls)] == 1, axis=1)

    def x(self, target, controls=()):
        """(Multi-)controlled X."""
        if controls:
            self.rows[:, target] ^= self._where(controls).astype(np.uint8)
        else:
            self.rows[:, target] ^= 1

    def swap(self, a, b, controls=()):
        """(Controlled) swap of two qubits."""
        sel = self._where(controls) if controls else slice(None)
        col_a = self.rows[sel, a].copy()
        self.rows[sel, a] = self.rows[sel, b]
        self.rows[sel, b] = col_a

    def phase(self, qubits, value: complex):
        """Multiply by value the rows where every qubit of `qubits` is 1."""
        self.amps[self._where(qubits)] *= value

    def z(self, q):
        self.phase([q], -1.0)

    def rz(self, theta, q):
        one = self.rows[:, q] == 1
        self.amps *= np.where(one, np.exp(0.5j * theta), np.exp(-0.5j * theta))

    def y(self, q):
        # Y|0> = i|1>, Y|1> = -i|0>
        one = self.rows[:, q] == 1
        self.amps *= np.where(one, -1j, 1j)
        self.rows[:, q] ^= 1

    def branch(self, gate: str, theta, q):
        """Apply a 2x2 gate that mixes |0> and |1> of qubit q (h, rx, ry)."""
        m = _BRANCHING[gate](theta)
        bit = self.rows[:, q]
        rows = np.concatenate([self.rows, self.rows])
        rows[: len(bit), q] = 0
        rows[len(bit) :, q] = 1
        # new amplitude = m[new_bit, old_bit] * amp
        amps = np.concatenate([m[0, bit] * self.amps, m[1, bit] * self.amps])
        self.rows, self.amps = rows, amps
        self._merge()

    def _merge(self):
        """Add the amplitudes of identical rows, drop the negligible ones."""
        keys = self.keys()
        uniq, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if len(uniq) < len(keys):
            amps = np.zeros(len(uniq), dtype=np.complex128)
            np.add.at(amps, inverse.ravel(), self.amps)
            self.rows, self.amps = self.rows[first], amps
        keep = np.abs(self.amps) > EPS
        if not keep.all():
            self.rows, self.amps = self.rows[keep], self.amps[keep]
        if len(self.amps) == 0:  # numerically impossible for a unitary circuit
            raise FloatingPointError("Sparse state lost every amplitude.")

    def keys(self, rows=None) -> np.ndarray:
        """One hashable/sortable key per row (packed bits, qubit 0 = MSB)."""
        rows = self.rows if rows is None else rows
        packed = np.packbits(rows, axis=1)
        return np.ascontiguousarray(packed).view(f"V{packed.shape[1]}").ravel()

    # ------------------------------------------------------------------
    # Readout
    # ------------------------------------------------------------------

    def probabilities(self) -> np.ndarray:
        p = np.abs(self.amps) ** 2
        return p / p.sum()

    def to_dense(self) -> np.ndarray:
        """Full statevector (qubit 0 = most significant bit). Small circuits only."""
        n = self.num_qubits
        weights = 1 << np.arange(n - 1, -1, -1, dtype=np.int64)
        state = np.zeros(2**n, dtype=np.complex128)
        np.add.at(state, self.rows.astype(np.int64) @ weights, self.amps)
        return state

    def expectation(self, pauli: str) -> float:
        """<psi|P|psi> for a Pauli string (character q acts on qubit q)."""
        flips = [q for q, c in enumerate(pauli) if c in "XY"]
        rows = self.rows.copy()
        factor = np.ones(len(rows), dtype=np.complex128)
        for q, c in enumerate(pauli):
            if c == "Z":
                factor *= np.where(rows[:, q] == 1, -1, 1)
            elif c == "Y":
                factor *= np.where(rows[:, q] == 1, -1j, 1j)
        for q in flips:
            rows[:, q] ^= 1
        image = factor * self.amps  # P|psi> = sum image[r] |rows[r]>
        if not flips:
            return float(np.real(np.vdot(self.amps, image)))
        keys = self.keys()
        order = np.argsort(keys)
        sorted_keys = keys[order]
        target = self.keys(rows)
        pos = np.searchsorted(sorted_keys, target).clip(max=len(keys) - 1)
        hit = sorted_keys[pos] == target
        overlap = np.vdot(self.amps[order[pos[hit]]], image[hit])
        return float(np.real(overlap))


def simulate(flat_circuit, resolve) -> SparseState:
    """
    Run a flat circuit from |0...0> on a SparseState.

    Args:
        flat_circuit: flattened QCircuit (measure and barrier are ignored).
        resolve:      callable(param) -> float for gate parameters.

    Raises:
        ValueError: on an unknown gate.
    """
    state = SparseState(flat_circuit.num_qubits)
    for inst in flat_circuit.instructions:
        g, qs = inst.gate, inst.qubits
        if g in ("measure", "barrier"):
            continue
        if g == "x":
            state.x(qs[0])
        elif g == "cx":
            state.x(qs[1], qs[:1])
        elif g == "ccx":
            state.x(qs[2], qs[:2])
        elif g == "mcx":
            k = int(float(inst.params[0]))
            state.x(qs[k], qs[:k])
        elif g == "swap":
            state.swap(qs[0], qs[1])
        elif g == "cswap":
            state.swap(qs[1], qs[2], qs[:1])
        elif g == "z":
            state.z(qs[0])
        elif g == "y":
            state.y(qs[0])
        elif g == "rz":
            state.rz(resolve(inst.params[0]), qs[0])
        elif g == "p":
            state.phase(qs[:1], np.exp(1j * resolve(inst.params[0])))
        elif g == "cp":
            state.phase(qs[:2], np.exp(1j * resolve(inst.params[0])))
        elif g in _BRANCHING:
            state.branch(g, resolve(inst.params[0]) if inst.params else None, qs[0])
        else:
            raise ValueError(f"NumpyFastRunner (sparse): unsupported gate {g!r}.")
    return state


def branching_qubits(flat_circuit) -> set[int]:
    """Qubits on which a branching gate (h, rx, ry) acts."""
    return {inst.qubits[0] for inst in flat_circuit.instructions if inst.gate in BRANCHING}
