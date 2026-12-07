# The IR (Intermediate Representation) Architecture

The biggest challenge in current quantum computing is vendor lock-in. If you write your Operations Research circuits directly in Qiskit, you cannot easily utilize PennyLane's optimizers or myQLM simulators.

**Quantum OR Lib solves this issue through the IR Architecture pattern.**

## The `QCircuit` Wrapper

At the core of the library lies the `QCircuit` class. It is a **pure intermediate representation (IR)**. 
When you call `qc.h(0)` or `qc.cx(0, 1)`, you do not interact with any external quantum framework. You are simply building a symbolic list of universal mathematical instructions.

```python
from quantum_or_lib.core.circuit import QCircuit

qc = QCircuit(num_qubits=2)
# No dependency on Qiskit or PennyLane is loaded here.
qc.h(0)
qc.cx(0, 1)
qc.rz(("gamma_0", 2.0), 1) # Supports native symbolic parameters
```

## The Role of Runners

The IR is translated at the exact moment of execution. The `Runner` objects in the library act as **just-in-time compilers**.

1. The algorithm passes the agnostic `QCircuit` to the `Runner`.
2. The `Runner` uses its `_to_backend()` method to read the IR from top to bottom and instantiate the native objects of its own framework (e.g., a `qiskit.QuantumCircuit` or a PennyLane `qml.QNode`).
3. The `Runner` handles symbolic parameters and simulation execution, then returns a standardized results dictionary (`{"101": 500}`).

`execute_compiled` also accepts a list of parameter dicts (several points of the same circuit, e.g. FVQE's parameter-shift points) and then returns one `Counts` per point, exactly as one call per point would. By default the points run one after the other; `NumpyFastRunner` samples them all at once for product-state circuits. See [Runners: executing one point or several](runners.md).

### Why this architecture?

* **Future-proofing:** If a framework drastically changes its API (such as the transition to Qiskit 1.0), the code for your problems (TSP, MaxCut...) is completely unaffected. Only the corresponding runner file requires an update.
* **Performance:** You can prototype a variational algorithm using `NumpyFastRunner` (fast local matrix computation), and then seamlessly switch to `IBMRunner` to execute the exact same code on a real quantum computer.
* **Extensibility:** Adding support for a new simulator simply requires creating a new class that inherits from `BaseRunner` and implementing the required translation methods.