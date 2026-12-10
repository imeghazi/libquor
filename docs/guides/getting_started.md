# Quick Start

Welcome to **Quantum OR Lib**. This guide will show you how to launch your first quantum optimization in just a few lines of code.

!!! success "Complete Examples Available"
    This guide introduces the core concepts. To see complete implementations of classic Operations Research problems (TSP, Knapsack, MaxCut, etc.), please check our dedicated implementations repository:
    **[quantum-or-problems (GitLab LIRMM)](https://gite.lirmm.fr/quantum/quantum-or-problems)**

## The Core Concept

The architecture of the library relies on a strict triptych to guarantee framework independence:

1. **The Problem (`Problem`):** Defines *what* we are looking for (the cost function, the oracle, the encoding).
2. **The Execution Engine (`Runner`):** Defines *where* the circuit runs (Local Numpy simulator, Qiskit Aer, Real IBM hardware, PennyLane).
3. **The Algorithm (`Algorithm`):** The mathematical orchestrator (QAOA, VQE, Grover) that connects the Problem to the Runner.

## Your First Execution (VQE)

Here is a minimal example to solve a problem using the VQE (Variational Quantum Eigensolver) algorithm.

```python
from quantum_or_lib.algorithms import VQE
from quantum_or_lib.runners import NumpyFastRunner
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer

# 1. Problem instantiation (Assuming 'MyKnapsack' is defined in your code)
problem = MyKnapsack(items=[...], max_weight=15)

# 2. Choice of Runner (Numpy is extremely fast for small circuits)
runner = NumpyFastRunner()

# 3. Algorithm configuration: the energy is the mean sampled cost
#    (estimation="sampling", the default) or the exact expectation value of
#    problem.get_hamiltonian() (estimation="exact"). The ansatz is the
#    problem's (get_ansatz), or pass ansatz= to run().
algorithm = VQE(
    problem=problem,
    runner=runner,
    optimizer=ScipyOptimizer(method="COBYLA"),
    estimation="exact",
)

# 4. Execution (with depth p=2)
result = algorithm.run(p=2, max_eval=200, num_shots=1024)

print(f"Best solution found: {result.final_best_bitstring}")
print(f"Cost: {result.final_best_cost}")
```

!!! tip "Switching Backends"
    To run this exact same code on the IBM framework, simply replace the runner line with `runner = AerRunner()`. Absolutely no line of your problem or algorithm definition needs to be modified.