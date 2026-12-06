"""
quantum_or_lib/runners/numpy_runner.py

NumpyFastRunner — bare-metal numpy statevector simulator for small circuits.
"""

import numpy as np

from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.runners._hamiltonian import expectation_from_counts


class NumpyFastRunner(BaseRunner):
    """
    Bare-metal statevector simulator using numpy tensor contractions.
    Hyper-optimized for small parametric circuits (<15 qubits).
    """

    def __init__(self):
        """No configuration: the simulator is pure numpy."""
        print("Backend: NumpyFastRunner")
        print("==================================")

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        """
        Flatten the circuit and validate it for numpy simulation.

        Args:
            circuit: QCircuit (may contain symbolic parameters).

        Returns:
            CompiledCircuit whose native form is the flattened QCircuit.

        Raises:
            ValueError: if an entangling circuit exceeds 31 qubits.

        Symbolic parameters are kept and resolved at execute_compiled() time;
        a symbol missing from `params` raises TypeError there.
        """
        flat = self._prepare(circuit)
        if not self._is_product_state(flat):
            self._check_qubit_limit(flat, max_qubits=31)
        param_map = {p: p for p in circuit.parameters()}
        return CompiledCircuit(native=flat, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        """
        Sample a compiled circuit.

        Product-state circuits (no multi-qubit gate) are sampled qubit by qubit;
        others go through the full statevector.

        Args:
            compiled: result of compile().
            params:   values for the circuit's symbolic parameters.
            shots:    number of samples.

        Returns:
            Counts {bitstring: occurrences}.
        """
        if self._is_product_state(compiled.native):
            return self._simulate_density(compiled.native, shots, params)
        else:
            state = self._simulate_statevector(compiled.native, params)
            return self._sample(state, compiled.native, shots)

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

    def _simulate_density(
        self, circuit: QCircuit, shots: int, params: dict[str, float]
    ):
        """
        Simulate measurement histogram for a product-state circuit defined by angles theta.

        This implementation is vectorized with numpy and uses bit-packing to count outcomes
        more efficiently than sampling each shot and building strings in Python loops.
        """
        num_qubits = circuit.num_qubits

        state = np.zeros((num_qubits, 2), dtype=np.complex128)
        state[:, 0] = 1.0

        for inst in circuit.instructions:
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
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "ry":
                theta = p_vals[0]
                matrix = np.array(
                    [
                        [np.cos(theta / 2), -np.sin(theta / 2)],
                        [np.sin(theta / 2), np.cos(theta / 2)],
                    ]
                )
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "rz":
                theta = p_vals[0]
                matrix = np.array(
                    [
                        [np.exp(-1j * (theta / 2)), 0],
                        [0, np.exp(1j * (theta / 2))],
                    ]
                )
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "p":
                theta = p_vals[0]
                matrix = np.exp(1j * (theta / 2)) * np.array(
                    [
                        [np.exp(-1j * (theta / 2)), 0],
                        [0, np.exp(1j * (theta / 2))],
                    ]
                )
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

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
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "x":
                matrix = np.array([[0, 1], [1, 0]], dtype=np.complex128)
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "y":
                matrix = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

            elif inst.gate == "z":
                matrix = np.array([[1, 0], [0, -1]], dtype=np.complex128)
                state = self._apply_1q_product(
                    matrix, inst.qubits[0], state, num_qubits
                )

        probabilities = np.abs(state[:, 1]) ** 2
        bits = (np.random.random((shots, num_qubits)) < probabilities).astype(np.uint64)

        if num_qubits <= 63:
            weights = 1 << np.arange(num_qubits - 1, -1, -1, dtype=np.uint64)
            vals = bits @ weights
            outcomes, counts = np.unique(vals, return_counts=True)
            results = {
                format(int(o), f"0{num_qubits}b"): int(c)
                for o, c in zip(outcomes, counts)
            }
        else:
            # Too wide for a uint64: build the bitstrings themselves ('0'/'1'
            # bytes, one row per shot). Byte-wise sorting of equal-width
            # binary strings is numeric order, as above. (The previous
            # big-integer packing computed 256**k in int64, which overflowed
            # past 8 bytes: every qubit before the last 64 read as 0.)
            chars = np.ascontiguousarray(bits.astype(np.uint8) + ord("0"))
            rows = chars.view(f"S{num_qubits}").ravel()
            outcomes, counts = np.unique(rows, return_counts=True)
            results = {o.decode("ascii"): int(c) for o, c in zip(outcomes, counts)}

        return results

    def _sample(self, statevector, circuit, shots):
        """Samples the final statevector based on the measurement instructions."""
        probabilities = np.abs(statevector) ** 2

        probabilities /= np.sum(probabilities)

        sampled_indices = np.random.choice(
            len(probabilities), size=shots, p=probabilities
        )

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
            counts = self._simulate_density(compiled.native, shots=8192, params=params)
            return expectation_from_counts(counts, hamiltonian)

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

    def _apply_1q_product(self, matrix, target, state, num_qubits):
        """Applies 2x2 matrix via matrix product"""
        state[target] = matrix @ state[target]
        return state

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
