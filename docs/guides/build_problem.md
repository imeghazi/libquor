# Modeling a Problem

In **Quantum OR Lib**, the library does not contain the problems themselves, but provides all the base classes and quantum operators required to model them agnostically.

## The `QuantumOptimizationProblem` Class

To create a new problem, you must create a class that inherits from `QuantumOptimizationProblem`, along with the interfaces (Mixins) corresponding to the algorithms you wish to support.

* `QAOAMixin` or `VQEMixin`: For variational algorithms (requires defining a cost Hamiltonian).
* `GroverMixin`: For the Dürr-Hoyer algorithm (requires defining a dynamic Oracle).

## Example: Structure of a Variational Problem

Here is the typical skeleton for modeling a problem compatible with QAOA or VQE.

```python
from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.circuit import QCircuit

class MyCustomProblem(QuantumOptimizationProblem, QAOAMixin):
    
    def __init__(self, data):
        super().__init__(name="MyCustomProblem")
        self.data = data
        
    @property
    def num_qubits(self) -> int:
        return len(self.data) # For example, one qubit per variable
        
    def get_cost_hamiltonian(self) -> list[tuple[float, str]]:
        """
        Defines the energy of the system.
        Usually obtained by converting a PyQUBO model into a Pauli string.
        """
        # Example: 1.0 * Z_0 Z_1 - 0.5 * Z_1
        return [
            (1.0, "ZZI"), 
            (-0.5, "IZI")
        ]
        
    def get_state_preparation(self) -> QCircuit:
        """
        Initial state preparation (Often a uniform superposition).
        """
        qc = QCircuit(self.num_qubits)
        for i in range(self.num_qubits):
            qc.h(i)
        return qc
        
    def cost(self, bitstring: str) -> float:
        """Classical cost evaluation to verify results."""
        # Classical business logic calculation...
        return current_cost
```

!!! info "Generating Hamiltonians"
    Rather than writing the list manually, we strongly recommend using the **PyQUBO** library to formulate your mathematical constraints. You can then use our internal converters (`quantum_or_lib.converters.ising`) to translate the QUBO model into Pauli matrices.

## Costing samples: `costs` and `costs_from_bits`

VQE (with `estimation="sampling"`, the default) and its subclasses FVQE and CVaR-VQE compute costs classically from the measured samples, through two methods of `FVQEMixin`:

* `costs(bitstrings)`: cost of each bitstring, `cost(decode(b))`. Its default calls `cost` and `decode` once per bitstring; override it with a vectorized version if you can.
* `costs_from_bits(bits)`: the same costs, for samples given as a `(B, n_bits)` `uint8` bit array. This is how FVQE calls the problem, on the `bits` of the `Counts` returned by `execute_compiled` (see [Runners](runners.md)). Its default turns the rows back into bitstrings and calls `costs`, so a problem that only defines `costs` (or only `cost` and `decode`) works unchanged.

Override `costs_from_bits` when the problem can decode bit arrays directly; it must return the same values as `costs`. For example, `TSPProblem` in quantum-or-problems:

```python
def costs_from_bits(self, bits):
    tours = self.encoding.decode_batch(bits, self.n_cities)   # (B, n) tours, compiled
    if tours is None:                                         # no kernel (one-hot) or no numba
        return self.costs(<bits as strings>)
    return <tour lengths, summed edge by edge as in costs()>
```

Every TSP encoding except one-hot has a numba kernel (`quantum_or_problems/problems/travelling_salesman/kernels/`, one module per encoding, all with the same `decode(bits, n_cities, ...)` entry point). `TSPEncoding.decode_batch` is the one entry point: it checks the bits, then calls the encoding's `_decode_batch`, which calls its kernel; without numba it returns None, the same for every encoding. At 42 cities, Miller decodes in about 1.2 µs per sample instead of 30 µs in Python, which is most of the speed-up reported in [Runners](runners.md#before-and-after).

