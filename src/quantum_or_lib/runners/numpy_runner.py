import numpy as np
from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit
from quantum_or_lib.core.circuit import QCircuit

class NumpyFastRunner(BaseRunner):
    """
    Bare-metal statevector simulator using numpy tensor contractions.
    Hyper-optimized for small parametric circuits (<15 qubits).
    """
    
    def _to_backend(self, circuit: QCircuit):
        # For numpy, the "backend circuit" is just the flattened IR
        # We don't need translation, just return it.
        return circuit.flatten()

    def execute(self, circuit: QCircuit, shots: int) -> dict[str, int]:
        flat_circuit = self._prepare(circuit)
        state = self._simulate_statevector(flat_circuit, {})
        return self._sample(state, flat_circuit, shots)

    def compile(self, circuit: QCircuit) -> CompiledCircuit:
        flat_circuit = circuit.flatten()
        # For numpy, param_map is just a list of the string names
        # found in the circuit so we can map them quickly later.
        param_map = {p: p for p in circuit.parameters()}
        return CompiledCircuit(native=flat_circuit, param_map=param_map)

    def execute_compiled(
        self, compiled: CompiledCircuit, params: dict[str, float], shots: int
    ) -> dict[str, int]:
        # Simulate statevector using the provided float dictionary
        state = self._simulate_statevector(compiled.native, params)
        return self._sample(state, compiled.native, shots)

    # ------------------------------------------------------------------
    # Core Engine Logic
    # ------------------------------------------------------------------

    def _simulate_statevector(self, flat_circuit: QCircuit, params: dict[str, float]):
        num_qubits = flat_circuit.num_qubits
        
        # Initialize |0...0> state as a tensor
        state = np.zeros([2] * num_qubits, dtype=np.complex128)
        state.ravel()[0] = 1.0

        for inst in flat_circuit.instructions:
            if inst.gate == "measure" or inst.gate == "barrier":
                continue

            # Resolve parameters (if it's a string, grab the float from params dict)
            p_vals = [params[p] if isinstance(p, str) else p for p in inst.params]

            # Build the gate matrix
            if inst.gate == "rx":
                theta = p_vals[0]
                matrix = np.array([
                    [np.cos(theta/2), -1j * np.sin(theta/2)],
                    [-1j * np.sin(theta/2), np.cos(theta/2)]
                ])
                state = self._apply_1q(matrix, inst.qubits[0], state, num_qubits)
                
            elif inst.gate == "ry":
                theta = p_vals[0]
                matrix = np.array([
                    [np.cos(theta/2), -np.sin(theta/2)],
                    [np.sin(theta/2), np.cos(theta/2)]
                ])
                state = self._apply_1q(matrix, inst.qubits[0], state, num_qubits)
            
            elif inst.gate == "rz":
                theta = p_vals[0]
                matrix = np.array([
                    [np.cos(theta/2), -np.sin(theta/2)],
                    [np.sin(theta/2), np.cos(theta/2)]
                ])
                state = self._apply_1q(matrix, inst.qubits[0], state, num_qubits)
                
            elif inst.gate == "cx":
                state = self._apply_cx(inst.qubits[0], inst.qubits[1], state, num_qubits)
                
            # ... (Add H, RZ, CCX here as needed) ...

        return state.ravel()

    def _apply_1q(self, matrix, target, state, num_qubits):
        """Applies 2x2 matrix via tensordot"""
        new_state = np.tensordot(matrix, state, axes=([1], [target]))
        return np.moveaxis(new_state, 0, target)

    def _apply_cx(self, control, target, state, num_qubits):
        """Applies CX using fast array slicing instead of matrix multiplication"""
        # Create a slice object that selects all amplitudes where the control qubit is |1>
        # (This avoids a 4x4 tensor contraction entirely!)
        slices_0 = [slice(None)] * num_qubits
        slices_1 = [slice(None)] * num_qubits
        
        slices_0[control] = 1
        slices_0[target] = 0
        
        slices_1[control] = 1
        slices_1[target] = 1
        
        # Swap the target |0> and |1> amplitudes where control is |1>
        temp = state[tuple(slices_0)].copy()
        state[tuple(slices_0)] = state[tuple(slices_1)]
        state[tuple(slices_1)] = temp
        
        return state

    def _sample(self, statevector, circuit, shots):
        """Samples the final statevector based on the measurement instructions."""
        probabilities = np.abs(statevector) ** 2
        
        # Ensure probabilities sum exactly to 1 (float precision issues)
        probabilities /= np.sum(probabilities) 
        
        # Draw all samples at once
        sampled_indices = np.random.choice(len(probabilities), size=shots, p=probabilities)
        
        # Format counts
        counts = {}
        for idx in sampled_indices:
            # Convert integer index to binary string
            bitstring = format(idx, f'0{circuit.num_qubits}b')
            # Assuming you only want to return the measured classical bits
            counts[bitstring] = counts.get(bitstring, 0) + 1
            
        return counts

    def expectation_value(self, circuit, hamiltonian):
        # To be implemented using similar statevector math
        pass
    
        
    def densitycircuit(theta: list, shots: int):
        """Simulate measurement histogram for a product-state circuit defined by angles theta.

        This implementation is vectorized with numpy and uses bit-packing to count outcomes
        more efficiently than sampling each shot and building strings in Python loops.
        """
        n = len(theta)
        if shots <= 0 or n == 0:
            return Counter()

        # Compute single-qubit measurement probabilities in vectorized form
        thetas = np.asarray(theta, dtype=float)
        probs = np.sin(thetas / 2.0) ** 2

        # Sample shots x n independent Bernoulli trials in a vectorized way
        bits = (np.random.rand(shots, n) < probs).astype(np.uint8)

        # Pack bits into bytes (big-endian inside each byte). This produces an array
        # of shape (shots, num_bytes) of dtype uint8.
        num_bytes = (n + 7) // 8
        packed = np.packbits(bits, axis=1, bitorder="big")

        # When n is not a multiple of 8, packbits pads the last byte on the right
        # (least significant bits). We must right-shift the integer values by the
        # number of padding bits to recover the original integer representation.
        padding = num_bytes * 8 - n

        # Convert each packed row to a Python integer, right-shift padding and count
        # unique outcomes. Using int.from_bytes handles arbitrarily large bitstrings.
        vals = [int.from_bytes(row.tobytes(), byteorder="big") >> padding for row in packed]

        unique, counts = np.unique(vals, return_counts=True)

        freq = Counter()
        for u, c in zip(unique, counts):
            # Convert back to binary string with leading zeros to length n
            bstr = format(int(u), f"0{n}b")
            freq[bstr] = int(c)

        return freq

