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