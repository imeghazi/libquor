# quantum-or-lib

[![License: CeCILL-C](https://img.shields.io/badge/License-CeCILL--C-blue.svg)](https://cecill.info/licences/Licence_CeCILL-C_V1-en.html)

## A backend-agnostic Python library for modelling and solving Operations Research problems using quantum circuits.

## Architecture

```
quantum_or_lib/
├── ansatz/             # Reusable parameterised circuit templates
│   └── ry_brickwork.py # RY + brickwork CX ansatz
├── core/               # Base classes and backend abstraction
│   ├── circuit.py      # QCircuit — the pure IR (Intermediate Representation) wrapper
│   ├── problem.py      # QuantumOptimizationProblem — base class for all problems
│   ├── mixins/         # Algorithm interfaces (GroverMixin, QAOAMixin, VQEMixin, FVQEMixin)
    └── output.py       # Enum for output level
├── benchmarking/       # Large-scale execution and experiment configuration
├── arithmetic/         # Quantum arithmetic operations
│   ├── adders.py       # Ripple-carry adder (add, cadd)
│   ├── subtractors.py  # Subtractor (subs, csubs)
│   ├── comparators.py  # leq, eq, neq
│   ├── swaps.py        # swap, cswap, register variants
│   └── counting.py     # popcount (Hamming weight)
├── constraints/        # OR constraint oracles
│   └── alldiff.py      # All-different constraint
├── algorithms/         # Solving algorithms
│   ├── grover.py       # Quantum Minimum Finding (Durr-Hoyer)
│   ├── qaoa.py         # QAOA
│   ├── vqe.py          # VQE
│   └── fvqe.py         # Filtering VQE
├── converters/         # Translates generic mathematical formulations (QUBO/Ising) into Paulis
├── classical_solvers/  # Classical solvers for comparison purpose
├── primitives/         # Low-level gate operations
│   ├── encodings.py    # Classical → quantum register encoding
│   └── phase.py        # Phase rotation primitives (QAOA cost operator)
├── runners/            # Circuit execution backends (translates IR to native framework)
│   ├── _base.py        # Abstract contracts and param resolution routines
│   ├── numpy_runner.py # Bare-metal statevector simulator (fastest for <15 qubits)
│   ├── aer_runner.py   # Qiskit Aer local simulator
│   ├── ibm_runner.py   # IBM Quantum hardware
│   ├── matcha_runner.py # Quantum Matcha Tea (MPS/TTN tensor networks)
│   ├── myqlm_runner.py # Atos/Eviden myQLM simulator
│   └── pennylane_runner.py # Xanadu PennyLane framework
├── stats/
|   └── stats.py        # Managing stats output
└── utils/              # Classical utilities
    ├── bits.py         # bitfield, complement
    ├── results.py      # counts processing
    └── stats.py        # stats processing
```

---

## Core design principles

**True backend-agnosticism via IR.** Every circuit in the lib is expressed in a minimal universal gate set (`H`, `X`, `Y`, `Z`, `CX`, `CCX`, `RZ`, `RX`, `RY`, `P`, `CP`, `SWAP`, `CSWAP`) using the `QCircuit` class. `QCircuit` is a pure **Intermediate Representation (IR)**. It has absolutely no dependency on any external quantum framework. Translation to native frameworks (Qiskit, PennyLane, myQLM, etc.) happens strictly and automatically inside the `runners/`.

```python
qc = QCircuit(num_qubits=4)  # No backend specified here!
qc.h(0)
qc.cx(0, 1)
qc.rz(1.57, 2)
# Or with symbolic parameters:
qc.rz(("gamma_0", 2.0), 3) 
```

**Problem repos own the modelling.** The lib does not include problem implementations. Each problem lives in its own repo and inherits from `QuantumOptimizationProblem` plus the algorithm mixins it supports.

**Strategy pattern throughout.** Algorithms accept callables — state preparation, ansatz, optimizer, cost function — so the problem repo controls all problem-specific logic without modifying the lib.

---

## Supported Algorithms

The library features distinct families of quantum algorithms tailored for Operations Research, supporting both oracle-based and variational workflows:

* **Grover Minimization (Quantum Minimum Finding):** Based on the Dürr-Hoyer framework. It uses a problem-defined dynamic quantum oracle combined with low-level arithmetic operators (adders, comparators) to iteratively find the absolute minimum of an unstructured or structured classical cost function with quadratic speedup.
* **QAOA (Quantum Approximate Optimization Algorithm):** A variational ansatz designed for combinatorial optimization problems. It alternates layers of a cost Hamiltonian (compiled automatically from a PyQUBO mathematical model into Pauli string observables) and a mixer Hamiltonian to explore the solution space.
* **VQE (Variational Quantum Eigensolver):** A general-purpose variational algorithm that utilizes customizable, hardware-efficient or problem-inspired templates (such as the provided `ry_brickwork_ansatz`) to search for the ground state energy of problem Hamiltonians.
* **FVQE (Filtering Variational Quantum Eigensolver):** An advanced variant of VQE optimized for combinatorial optimization and highly constrained Operations Research problems, utilizing filtering operators to improve convergence performance.

---

## Installation

```bash
# Development (editable install from source)
pip install -e git+[https://gite.lirmm.fr/quantum/quantum-or-lib](https://gite.lirmm.fr/quantum/quantum-or-lib)

# Optional dependencies based on the runner you wish to use:
pip install .[qiskit]
pip install .[pennylane]
pip install .[myqlm]
```

---

## Building a problem

A problem repo inherits `QuantumOptimizationProblem` and the mixin(s) for the algorithm(s) it supports.

```python
from quantum_or_lib.core.problem import QuantumOptimizationProblem
from quantum_or_lib.core.mixins.grover import GroverMixin
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.circuit import QCircuit

class MyProblem(QuantumOptimizationProblem, GroverMixin, QAOAMixin):

    def __init__(self, data):
        super().__init__(name="MyProblem")
        self.data = data

    @property
    def num_qubits(self) -> int:
        # Total qubits including ancillas
        return ...

    @property
    def num_decision_qubits(self) -> int:
        # Only the solution variables — Grover diffuser acts on these
        return ...

    def get_ancillas(self) -> list:
        # Qubit indices available to borrow (must be |0⟩ after oracle)
        return ...

    def get_grover_oracle(self, threshold=None) -> QCircuit:
        qc = QCircuit(self.num_qubits, name="Oracle")
        # build oracle using lib primitives and arithmetic
        return qc

    def get_cost_hamiltonian(self) -> list:
        # list of (coefficient, pauli_string) tuples (Often generated via PyQUBO)
        return [(1.0, 'ZZI'), (-0.5, 'IZI')]

    def get_state_preparation(self) -> QCircuit:
        qc = QCircuit(self.num_qubits, num_clbits=self.num_decision_qubits, name="StatePrep")
        for i in range(self.num_decision_qubits):
            qc.h(i)
        return qc

    def cost(self, bitstring: str) -> float:
        # classical cost evaluation
        return ...

    def is_feasible(self, bitstring: str, threshold) -> bool:
        # classical feasibility check
        return ...
```

---

## Running an algorithm

```python
from quantum_or_lib.algorithms import Grover, QAOA, VQE
from quantum_or_lib.runners import AerRunner, PennyLaneRunner
from quantum_or_lib.ansatz.ry_brickwork import ry_brickwork_ansatz
from scipy.optimize import minimize

problem = MyProblem(data=my_data)

# You can swap runners without changing a single line of your problem
runner = AerRunner(method="statevector") 
# runner = PennyLaneRunner() 
# runner = NumpyFastRunner()

# Grover — quantum minimum finding
algorithm = Grover(
    problem=problem,
    runner=runner,
    cost_fn=problem.cost,
    feasibility_fn=problem.is_feasible,
)
result = algorithm.run(initial_threshold=100, num_shots=1024, verbose=True)

# QAOA
algorithm = QAOA(
    problem=problem,
    runner=runner,
    optimizer=lambda f, x0, maxiter=None: minimize(
        f, x0, method="COBYLA",
        options={"maxiter": maxiter} if maxiter else {}
    ),
)
result = algorithm.run(p=3, num_shots=1024, maxiter=200, verbose=True)

# VQE
algorithm = VQE(
    problem=problem,
    runner=runner,
    ansatz=ry_brickwork_ansatz,
    optimizer=lambda f, x0, maxiter=None: minimize(f, x0, method="COBYLA"),
)
result = algorithm.run(p=2, num_shots=1024)
```

---

## Results

Every algorithm returns the same `OptimizationResult`:

```python
result.best_bitstring   # str  — best solution found
result.best_cost        # float — cost of best solution
result.counts           # dict  — full measurement counts {bitstring: occurrences}
result.energy_history   # list  — cost/energy recorded at each iteration
result.optimal_params   # np.ndarray | None — final parameters (None for Grover)
```

---

## Benchmarking and Statistics

The library includes a robust, Polars-backed benchmarking framework (`quantum_or_lib.benchmarking`) to evaluate multiple algorithms or encodings simultaneously against the same exact problem instances. Classical solvers (like PuLP via `classical_solvers.pulp_solver`) can also be included to provide ground-truth baseline costs.

```python
from quantum_or_lib.benchmarking import Benchmark
from quantum_or_lib.benchmarking.config import AlgorithmConfig, MetricsConfig
from quantum_or_lib.stats import BenchmarkStats

# 1. Define the benchmark orchestration
benchmark = Benchmark(
    # problem_factory generates the instance once per seed to ensure fair comparison
    problem_factory=lambda seed: MyProblem.generate_instance(seed=seed),
    algorithms=[
        AlgorithmConfig(
            cls=FVQE,
            name="FVQE-ApproachA",
            problem_wrapper=lambda p: p.with_encoding("A"),
            init_kwargs=dict(ansatz=my_ansatz_a),
            run_kwargs=dict(p=1, num_iterations=100, num_shots=1024),
        ),
        AlgorithmConfig(
            cls=FVQE,
            name="FVQE-ApproachB",
            problem_wrapper=lambda p: p.with_encoding("B"),
            init_kwargs=dict(ansatz=my_ansatz_b),
            run_kwargs=dict(p=1, num_iterations=100, num_shots=1024),
        ),
    ],
    runner=runner,
    instance_params=[{"seed": i} for i in range(10)], # Run across 10 random seeds
    n_runs_per_instance=5,                            # Run 5 times per seed
    include_ilp=True,                                 # Solve exact using classical_solvers
    metrics=MetricsConfig(energy_history=True, best_cost_history=True, optimal_cost=True)
)

# 2. Execute the benchmark (returns a unified Polars DataFrame)
df = benchmark.run()

# 3. Compute and export statistics
stats = BenchmarkStats(df)
stats.compute_all(threshold=0.95)
stats.summary()

# Export aggregated metrics to CSV
stats.to_csv("results/stats.csv", aggregated=True)
```

---

## Using arithmetic and constraints

All arithmetic operations follow the same pattern — `apply_*` modifies an existing circuit in place, factory functions return a standalone subcircuit:

```python
from quantum_or_lib.arithmetic.adders import apply_add, add
from quantum_or_lib.arithmetic.comparators import apply_leq
from quantum_or_lib.arithmetic.counting import apply_popcount
from quantum_or_lib.constraints.alldiff import apply_all_diff

# In-place on an existing circuit
apply_add(qc, carry, a, b)         # b += a
apply_leq(qc, carry, a, b, res)    # res = (a <= b)
apply_popcount(qc, carry, a, b, anc)  # b = popcount(a)

# Standalone subcircuit (appendable as a gate)
adder_circuit = add(n=4)
```

---

## Runners

Because `QCircuit` is a pure IR, you can freely inject any of these runners into your algorithms without changing your problem definitions.

| Runner | Status | Notes |
| :--- | :--- | :--- |
| `NumpyFastRunner()` | working | Bare-metal numpy tensor contractions. Hyper-fast for small circuits (<15q) |
| `AerRunner()` | working | Qiskit Aer exact local simulator (fully supports V2 Primitives) |
| `PennyLaneRunner()` | working | Xanadu's Lightning framework. Creates QNodes on the fly |
| `MyQlmRunner()` | working | Atos/Eviden myQLM exact statevector simulator |
| `MatchaRunner()` | disable | Quantum Matcha Tea tensor network (Disabled due to upstream Qiskit 1.0 conflicts) |
| `IBMRunner(token=...)` | working | Submits to IBM Quantum hardware (Least busy backend by default) |

---

## Adding a new backend

To add a new backend, inherit from `BaseRunner` and implement the three core abstract methods. 
To support lightning-fast variational algorithms (QAOA, VQE), you should also optionally implement the `CompiledCircuit` parametric flow.

```python
from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit

class CustomRunner(BaseRunner):
    # --- 1. Core IR Translation ---
    def _to_backend(self, circuit):
        # Translate the flat QCircuit IR into the backend's native format
        ...
        return native_circuit

    # --- 2. Standard Execution ---
    def execute(self, circuit, shots) -> dict[str, int]:
        # Execute and return counts: {"010": 512}
        ...

    def expectation_value(self, circuit, hamiltonian: list) -> float:
        # Compute <psi|H|psi> analytically or via shots
        ...

    # --- 3. Parametric Execution (Optional but highly recommended) ---
    def compile(self, circuit) -> CompiledCircuit:
        # Pre-transpile the symbolic circuit ONCE
        ...
        return CompiledCircuit(native=native_circuit, param_map=...)
        
    def execute_compiled(self, compiled, params: dict, shots) -> dict[str, int]:
        # Bind parameters to the native circuit and run
        ...
        
    def expectation_value_compiled(self, compiled, params: dict, hamiltonian: list) -> float:
        # Evaluate energy without recompiling the circuit
        ...
```

---

## LICENSE

This project is licensed under CeCILL-C. This license is fully compatible with GNU LGPL, but is adapted to French Law.
For more details, see the `LICENSE`.