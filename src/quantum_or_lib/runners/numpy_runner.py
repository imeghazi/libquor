"""
quantum_or_lib/runners/numpy_runner.py

NumpyFastRunner — bare-metal numpy simulator for small circuits.

Three simulation paths, chosen per circuit:
    product state  (no multi-qubit gate)   -> per-qubit amplitudes, all points at once
    sparse         (few branching qubits)  -> only the non-zero basis states (_sparse.py)
    dense          (otherwise)             -> full statevector, <= 31 qubits
"""

import numpy as np

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.runners import _sampling, _sparse
from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit, Counts
from quantum_or_lib.runners._hamiltonian import expectation_from_counts


class NumpyFastRunner(BaseRunner):
    """
    Bare-metal statevector simulator using numpy tensor contractions.
    Hyper-optimized for small parametric circuits (<15 qubits).
    """

    # Auto-detection of the sparse path: circuits wider than the dense limit,
    # or of at least SPARSE_MIN_QUBITS qubits with at least SPARSE_MARGIN
    # qubits never touched by a branching gate (h, rx, ry): the sparse state
    # then has (typically) <= 2^(n - SPARSE_MARGIN) rows instead of 2^n.
    DENSE_MAX_QUBITS = 31
    SPARSE_MIN_QUBITS = 16
    SPARSE_MARGIN = 8

    def __init__(self, legacy_sampling: bool = False, sparse: bool | None = None):
        """
        Args:
            legacy_sampling: draw the samples from the global np.random
                (MT19937), as before: reproduces earlier runs exactly.
                Default: numpy's Generator over SFC64, one stream per point
                seeded from np.random (runners/_sampling.py), ~2x faster;
                np.random.seed still makes runs reproducible.
            sparse: simulate entangling circuits on a sparse statevector
                (only the basis states with a non-zero amplitude, any number
                of qubits): True always, False never (dense, <= 31 qubits),
                None (default) when detected as worthwhile (use_sparse).
                Product-state circuits keep their own, faster path. Counts
                are keyed and sampled the same way on every path.
        """
        self.legacy_sampling = legacy_sampling
        self.sparse = sparse
        mode = {True: "sparse", False: "dense", None: "auto"}[sparse]
        print(
            f"Backend: NumpyFastRunner ({mode}"
            + (", legacy sampling)" if legacy_sampling else ")")
        )
        print("==================================")

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten the circuit and validate it for numpy simulation.

        Args:
            circuit: QCircuit (may contain symbolic parameters).

        Returns:
            CompiledCircuit whose native form is the flattened QCircuit.

        Raises:
            ValueError: if an entangling circuit simulated densely exceeds
                31 qubits.

        Symbolic parameters are kept and resolved at execute_compiled() time;
        a symbol missing from `params` raises TypeError there.
        """
        flat = self._prepare(circuit)
        if not self._is_product_state(flat) and not self.use_sparse(flat):
            self._check_qubit_limit(flat, max_qubits=self.DENSE_MAX_QUBITS)
        param_map = {p: p for p in circuit.parameters()}
        return CompiledCircuit(native=flat, param_map=param_map)

    def _execute_points(
        self, compiled: CompiledCircuit, params_list: list[dict[str, float]], shots: int
    ) -> list[Counts]:
        """
        Sample a compiled circuit at every point of params_list.

        Product-state circuits (no multi-qubit gate): all the points at once
        (_simulate_density). Others: the sparse or the full statevector,
        point by point. The outcomes, sampled on every qubit, are then keyed
        by classical bit (_to_clbits), as Aer / IBM key them.
        """
        flat = compiled.native
        if self._is_product_state(flat):
            sampled = self._simulate_density(flat, shots, params_list)
        elif self.use_sparse(flat):
            sampled = [
                self._sample_sparse(self._simulate_sparse(flat, params), shots)
                for params in params_list
            ]
        else:
            sampled = [
                Counts(self._sample(self._simulate_statevector(flat, params), flat, shots))
                for params in params_list
            ]
        sources = _clbit_sources(flat)
        if sources is None:
            return sampled
        return [_to_clbits(counts, sources) for counts in sampled]

    def _execute(self, compiled: CompiledCircuit, params: dict[str, float], shots: int) -> Counts:
        """One point: _execute_points with a single point."""
        return self._execute_points(compiled, [params], shots)[0]

    # ------------------------------------------------------------------
    # Core Engine Logic
    # ------------------------------------------------------------------

    def _simulate_statevector(self, flat_circuit: QCircuit, params: dict[str, float]):
        """
        Apply every gate to |0...0> as tensor contractions.

        Args:
            flat_circuit: flattened circuit.
            params:       symbolic parameter values.

        Returns:
            The statevector as a complex tensor of shape [2] * num_qubits.
        """
        num_qubits = flat_circuit.num_qubits
        state = np.zeros([2] * num_qubits, dtype=np.complex128)
        state.ravel()[0] = 1.0

        for inst in flat_circuit.instructions:
            if inst.gate == "measure" or inst.gate == "barrier":
                continue

            p_vals = [self._resolve_numeric_param(p, params) for p in inst.params]

            if inst.gate == "rx":
                theta = p_vals[0]
                matrix = np.array(
                    [
                        [np.cos(theta / 2), -1j * np.sin(theta / 2)],
                        [-1j * np.sin(theta / 2), np.cos(theta / 2)],
                    ]
                )
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "ry":
                theta = p_vals[0]
                matrix = np.array(
                    [
                        [np.cos(theta / 2), -np.sin(theta / 2)],
                        [np.sin(theta / 2), np.cos(theta / 2)],
                    ]
                )
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "rz":
                theta = p_vals[0]
                matrix = np.array(
                    [
                        [np.exp(-1j * (theta / 2)), 0],
                        [0, np.exp(1j * (theta / 2))],
                    ]
                )
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "p":
                theta = p_vals[0]
                matrix = np.exp(1j * (theta / 2)) * np.array(
                    [
                        [np.exp(-1j * (theta / 2)), 0],
                        [0, np.exp(1j * (theta / 2))],
                    ]
                )
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "h":
                matrix = (
                    1
                    / np.sqrt(2)
                    * np.array(
                        [
                            [1, 1],
                            [1, -1],
                        ]
                    )
                )
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "x":
                matrix = np.array([[0, 1], [1, 0]], dtype=np.complex128)
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "y":
                matrix = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "z":
                matrix = np.array([[1, 0], [0, -1]], dtype=np.complex128)
                state = self._apply_1q_tensor(matrix, inst.qubits[0], state, num_qubits)

            elif inst.gate == "cx":
                state = self._apply_multicontrolled_x(
                    [inst.qubits[0]], inst.qubits[1], state, num_qubits
                )

            elif inst.gate == "ccx":
                state = self._apply_multicontrolled_x(
                    [inst.qubits[0], inst.qubits[1]], inst.qubits[2], state, num_qubits
                )

            elif inst.gate == "mcx":
                controls, target = self._mcx_wires(inst)
                state = self._apply_multicontrolled_x(
                    controls,
                    target,
                    state,
                    num_qubits,
                )

            elif inst.gate == "cp":
                theta = p_vals[0]
                state = self._apply_cp(
                    inst.qubits[0], inst.qubits[1], theta, state, num_qubits
                )

            elif inst.gate == "swap":
                state = self._apply_swap(
                    inst.qubits[0], inst.qubits[1], state, num_qubits
                )

            elif inst.gate == "cswap":
                state = self._apply_cswap(
                    inst.qubits[0], inst.qubits[1], inst.qubits[2], state, num_qubits
                )

        return state.ravel()

    # ------------------------------------------------------------------
    # Sparse path
    # ------------------------------------------------------------------

    def use_sparse(self, flat_circuit: QCircuit) -> bool:
        """
        Whether an entangling circuit runs on the sparse statevector.

        sparse=True/False forces it; None (auto) chooses it for circuits wider
        than DENSE_MAX_QUBITS, or of >= SPARSE_MIN_QUBITS qubits where at least
        SPARSE_MARGIN qubits never see a branching gate (h, rx, ry), e.g.
        oracle ancillas.
        """
        if self.sparse is not None:
            return self.sparse
        n = flat_circuit.num_qubits
        if n > self.DENSE_MAX_QUBITS:
            return True
        return (
            n >= self.SPARSE_MIN_QUBITS
            and len(_sparse.branching_qubits(flat_circuit)) <= n - self.SPARSE_MARGIN
        )

    def _simulate_sparse(self, flat_circuit: QCircuit, params: dict[str, float]):
        """Run the circuit on a sparse statevector (_sparse.SparseState)."""
        return _sparse.simulate(flat_circuit, lambda p: self._resolve_numeric_param(p, params))

    def _sample_sparse(self, state, shots: int) -> Counts:
        """
        Sample a sparse state like _sample samples the dense one: same keys
        (every qubit, qubit 0 leftmost), outcomes in numeric order, same
        random streams. The rows are sorted in numeric order first, so the
        cumulative distribution is the dense one without its zeros: with the
        same seed, both paths draw the same outcomes.
        """
        order = np.argsort(state.keys(), kind="stable")
        rows = state.rows[order]
        probabilities = state.probabilities()[order]
        if self.legacy_sampling:
            drawn = np.random.choice(len(probabilities), size=shots, p=probabilities)
        else:
            drawn = _sampling.categorical(probabilities, shots, _sampling.point_seeds(1)[0])
        outcomes, occ = np.unique(drawn, return_counts=True)
        return Counts(bits=rows[outcomes], occ=occ.astype(np.int64))

    # Single-qubit gates as functions of their angle (an array, one value
    # per point) returning the 2x2 matrix entries.
    _PRODUCT_GATES = {
        "rx": lambda t: ((np.cos(t / 2), -1j * np.sin(t / 2)), (-1j * np.sin(t / 2), np.cos(t / 2))),
        "ry": lambda t: ((np.cos(t / 2), -np.sin(t / 2)), (np.sin(t / 2), np.cos(t / 2))),
        "rz": lambda t: ((np.exp(-1j * (t / 2)), 0), (0, np.exp(1j * (t / 2)))),
        "p": lambda t: (
            (np.exp(1j * (t / 2)) * np.exp(-1j * (t / 2)), np.exp(1j * (t / 2)) * 0),
            (np.exp(1j * (t / 2)) * 0, np.exp(1j * (t / 2)) * np.exp(1j * (t / 2))),
        ),
        "h": lambda t: ((1 / np.sqrt(2) * 1, 1 / np.sqrt(2) * 1), (1 / np.sqrt(2) * 1, 1 / np.sqrt(2) * -1)),
        "x": lambda t: ((0, 1), (1, 0)),
        "y": lambda t: ((0, -1j), (1j, 0)),
        "z": lambda t: ((1, 0), (0, -1)),
    }

    def _simulate_density(
        self, circuit: QCircuit, shots: int, params_list: list[dict[str, float]]
    ) -> list[Counts]:
        """
        Sample a product-state circuit at every point of params_list.

        Each qubit stays in its own state (a, b) = amplitudes of |0> and |1>,
        one value per point: every single-qubit gate is applied to all the
        points at once. Then the bits, u < p: by default one generator per
        point (_sampling.bernoulli_bits); with legacy_sampling, one draw
        np.random.random((B, shots, q)). Either way B points sample exactly
        what B one-point calls would. Each point's outcomes are listed in
        numeric order of the bitstring.

        Raises:
            ValueError: on a gate other than h, x, y, z, rx, ry, rz, p.
        """
        B, q = len(params_list), circuit.num_qubits
        columns = self._param_columns(params_list)
        a = np.ones((q, B), dtype=np.complex128)
        b = np.zeros((q, B), dtype=np.complex128)
        for inst in circuit.instructions:
            if inst.gate in ("measure", "barrier"):
                continue
            gate = self._PRODUCT_GATES.get(inst.gate)
            if gate is None:
                raise ValueError(f"NumpyFastRunner: unsupported single-qubit gate {inst.gate!r}.")
            t = self._param_values(inst.params[0], params_list, columns) if inst.params else None
            (m00, m01), (m10, m11) = gate(t)
            j = inst.qubits[0]
            a[j], b[j] = m00 * a[j] + m01 * b[j], m10 * a[j] + m11 * b[j]

        probabilities = np.abs(b.T) ** 2  # (B, q)
        if self.legacy_sampling:
            bits = (np.random.random((B, shots, q)) < probabilities[:, None, :]).astype(np.uint8)
        else:
            bits = _sampling.bernoulli_bits(probabilities, shots, _sampling.point_seeds(B))

        # Distinct outcomes of every point in one np.unique, on keys (point
        # index, packed bits): byte order = point first, then numeric order.
        packed = np.packbits(bits, axis=2)
        keys = np.empty((B, shots, 4 + packed.shape[2]), dtype=np.uint8)
        keys[:, :, :4] = np.arange(B, dtype=">u4").view(np.uint8).reshape(B, 1, 4)
        keys[:, :, 4:] = packed
        keys = keys.reshape(B * shots, -1).view(f"V{keys.shape[2]}").ravel()
        _, first, occ = np.unique(keys, return_index=True, return_counts=True)
        rows = bits.reshape(B * shots, q)[first]
        bounds = np.searchsorted(first // shots, np.arange(B + 1)).tolist()
        return [
            Counts(bits=rows[lo:hi], occ=occ[lo:hi]) for lo, hi in zip(bounds[:-1], bounds[1:])
        ]

    @staticmethod
    def _param_columns(params_list: list[dict[str, float]]) -> dict[str, np.ndarray]:
        """
        {name: (B,) values} when every point binds the same names (as
        algorithms do), read once; {} otherwise (_param_values then resolves
        each parameter point by point).
        """
        names = list(params_list[0])
        if any(params.keys() != params_list[0].keys() for params in params_list):
            return {}
        table = np.array([[params[name] for name in names] for params in params_list], dtype=float)
        return {name: table[:, i] for i, name in enumerate(names)}

    def _param_values(self, p, params_list: list[dict[str, float]], columns: dict) -> np.ndarray:
        """Value of one gate parameter at every point: (B,) floats."""
        name = getattr(getattr(p, "_node", None), "name", None)
        if name in columns:  # a bare symbol: its column
            return columns[name]
        return np.array([self._resolve_numeric_param(p, params) for params in params_list])

    def _sample(self, statevector, circuit, shots):
        """Samples the final statevector based on the measurement instructions."""
        probabilities = np.abs(statevector) ** 2

        probabilities /= np.sum(probabilities)

        if self.legacy_sampling:
            sampled_indices = np.random.choice(len(probabilities), size=shots, p=probabilities)
        else:
            sampled_indices = _sampling.categorical(probabilities, shots, _sampling.point_seeds(1)[0])

        outcomes, counts_arr = np.unique(sampled_indices, return_counts=True)
        return {
            format(out, f"0{circuit.num_qubits}b"): int(c)
            for out, c in zip(outcomes, counts_arr)
        }

    def expectation_value(self, circuit: QCircuit, hamiltonian: list) -> float:
        """Exact <psi|H|psi> for a concrete circuit (compiles then evaluates)."""
        compiled = self.compile(circuit)
        return self.expectation_value_compiled(compiled, {}, hamiltonian)

    def expectation_value_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], hamiltonian: list
    ) -> float:
        """
        <psi|H|psi> for a compiled circuit.

        Exact from the statevector; product-state circuits with a diagonal
        Hamiltonian are estimated from 8192 sampled shots instead.

        Args:
            compiled:    result of compile().
            params:      symbolic parameter values.
            hamiltonian: list of (coefficient, pauli_string).

        Returns:
            The expectation value.
        """
        num_qubits = compiled.native.num_qubits

        diagonal = all(set(p) <= {"I", "Z"} for _, p in hamiltonian)
        if diagonal and self._is_product_state(compiled.native):
            counts = self._simulate_density(compiled.native, 8192, [params])[0]
            return expectation_from_counts(counts, hamiltonian)

        if self.use_sparse(compiled.native):
            state = self._simulate_sparse(compiled.native, params)
            return float(sum(coef * state.expectation(p) for coef, p in hamiltonian))

        state = self._simulate_statevector(compiled.native, params)
        exp_val = 0.0

        X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)

        for coef, pauli_str in hamiltonian:
            temp_state = state.copy().reshape([2] * num_qubits)
            for q, char in enumerate(pauli_str):
                if char == "X":
                    temp_state = self._apply_1q_tensor(X, q, temp_state, num_qubits)
                elif char == "Y":
                    temp_state = self._apply_1q_tensor(Y, q, temp_state, num_qubits)
                elif char == "Z":
                    temp_state = self._apply_1q_tensor(Z, q, temp_state, num_qubits)

            overlap = np.vdot(state, temp_state.ravel())
            exp_val += coef * np.real(overlap)

        return exp_val

    def _is_product_state(self, flat_circuit: QCircuit):
        """True if the circuit has no multi-qubit instruction."""
        for inst in flat_circuit.instructions:
            if len(inst.qubits) > 1:
                return False
        return True

    # ------------------------------------------------------------------
    # Gate Logic
    # ------------------------------------------------------------------

    def _apply_1q_tensor(self, matrix, target, state, num_qubits):
        """Applies 2x2 matrix via tensordot"""
        new_state = np.tensordot(matrix, state, axes=([1], [target]))
        return np.moveaxis(new_state, 0, target)

    def _apply_multicontrolled_x(self, controls, target, state, num_qubits):
        """
        Universal X-flip logic for CX, CCX, and MCX.
        Controls is expected to be a list of indices.
        """
        slices_0 = [slice(None)] * num_qubits
        slices_1 = [slice(None)] * num_qubits

        for c in controls:
            slices_0[c] = 1
            slices_1[c] = 1

        slices_0[target] = 0
        slices_1[target] = 1

        idx_0 = tuple(slices_0)
        idx_1 = tuple(slices_1)

        temp = state[idx_0].copy()
        state[idx_0] = state[idx_1]
        state[idx_1] = temp

        return state

    def _apply_cp(self, control, target, theta, state, num_qubits):
        """Applies Controlled-Phase (CP) gate using in-place scalar multiplication"""
        slices = [slice(None)] * num_qubits
        slices[control] = 1
        slices[target] = 1

        state[tuple(slices)] *= np.exp(1j * theta)
        return state

    def _apply_swap(self, q0, q1, state, num_qubits):
        """Swap qubits q0 and q1 of the state tensor in place."""
        slices_01 = [slice(None)] * num_qubits
        slices_10 = [slice(None)] * num_qubits
        slices_01[q0], slices_01[q1] = 0, 1
        slices_10[q0], slices_10[q1] = 1, 0
        idx_01, idx_10 = tuple(slices_01), tuple(slices_10)
        temp = state[idx_01].copy()
        state[idx_01] = state[idx_10]
        state[idx_10] = temp
        return state

    def _apply_cswap(self, control, q0, q1, state, num_qubits):
        """Applies CSWAP (Fredkin) gate"""
        slices_ctrl_01 = [slice(None)] * num_qubits
        slices_ctrl_10 = [slice(None)] * num_qubits

        slices_ctrl_01[control] = 1
        slices_ctrl_01[q0] = 0
        slices_ctrl_01[q1] = 1

        slices_ctrl_10[control] = 1
        slices_ctrl_10[q0] = 1
        slices_ctrl_10[q1] = 0

        idx_A = tuple(slices_ctrl_01)
        idx_B = tuple(slices_ctrl_10)

        temp = state[idx_A].copy()
        state[idx_A] = state[idx_B]
        state[idx_B] = temp
        return state


def _clbit_sources(flat: QCircuit) -> np.ndarray | None:
    """
    The qubit measured into each classical bit (-1: none), or None when the
    outcomes sampled on every qubit are already the counts keys: nothing
    measured, or every qubit q measured into clbit q.
    """
    measures = [inst for inst in flat.instructions if inst.gate == "measure"]
    if not measures:
        return None
    sources = np.full(flat.num_clbits, -1, dtype=np.int64)
    for inst in measures:
        sources[inst.clbits[0]] = inst.qubits[0]
    if len(sources) == flat.num_qubits and (sources == np.arange(flat.num_qubits)).all():
        return None
    return sources


def _to_clbits(counts: Counts, sources: np.ndarray) -> Counts:
    """
    Counts of the outcomes sampled on every qubit, keyed by classical bit
    (clbit 0 leftmost; a clbit nothing is measured into reads 0). Outcomes
    that differ only on unmeasured qubits are merged, in numeric order.
    """
    full = counts.bits
    bits = np.zeros((len(full), len(sources)), dtype=np.uint8)
    measured = sources >= 0
    bits[:, measured] = full[:, sources[measured]]
    rows, inverse = np.unique(bits, axis=0, return_inverse=True)
    occ = np.bincount(inverse.ravel(), weights=counts.occ, minlength=len(rows)).astype(np.int64)
    return Counts(bits=rows, occ=occ)
