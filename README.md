# quantum-or-lib

[![License: CeCILL-C](https://img.shields.io/badge/License-CeCILL--C-blue.svg)](https://cecill.info/licences/Licence_CeCILL-C_V1-en.html)

## A backend-agnostic Python library for modelling and solving Operations Research problems using quantum circuits.

## Architecture

```
quantum_or_lib/
├── core/                 # Base classes and backend abstraction
│   ├── circuit.py        # QCircuit — the pure IR (Intermediate Representation)
│   ├── parameter.py      # Parameter — symbolic/numeric gate parameters (lazy expressions)
│   ├── problem.py        # QuantumOptimizationProblem — base class for all problems
│   ├── mixins/           # Algorithm interfaces (QMFMixin, QAOAMixin, VQEMixin, FVQEMixin, ILPMixin)
│   └── output.py         # OutputLevel enum (silent / compact / verbose / debug)
├── algorithms/           # Solving algorithms
│   ├── qmf.py            # Quantum Minimum Finding (Dürr-Hoyer, Grover-based)
│   ├── qaoa.py           # QAOA
│   ├── vqe.py            # VQE
│   ├── fvqe.py           # Filtering VQE
│   └── optimizers/       # Parameter optimizers (scipy, Bayesian, gradient descent,
│                         #   filtered natural gradient) and gradient estimators
├── ansatzes/             # Reusable parameterised circuit templates
│   └── ry_brickwork.py   # RY + brickwork CX ansatz
├── arithmetic/           # Reversible quantum arithmetic
│   ├── adders.py         # Ripple-carry adder (add, cadd)
│   ├── substractors.py   # Subtractor (subs, csubs)
│   ├── comparators.py    # leq, eq, neq
│   ├── swaps.py          # swap, cswap, register variants
│   └── counting.py       # popcount (Hamming weight)
├── constraints/          # OR constraint oracles
│   └── alldiff.py        # All-different constraint
├── converters/           # QUBO / Ising -> Pauli-string Hamiltonians
├── classical_solvers/    # Classical ILP solvers (Pyomo) for ground truth
├── primitives/           # Low-level gate operations
│   ├── encodings.py      # Classical -> quantum register encoding
│   └── phase.py          # Phase rotation primitives (QAOA cost operator)
├── runners/              # Circuit execution backends (translate the IR to a native framework)
│   ├── _base.py          # Abstract contracts and parameter resolution
│   ├── numpy_runner.py   # Bare-metal simulator: product-state, dense or sparse statevector
│   ├── _sparse.py        # Sparse statevector (non-zero basis states only: Grover/QMF oracles)
│   ├── aer_runner.py     # Qiskit Aer local simulator
│   ├── ibm_runner.py     # IBM Quantum hardware
│   ├── matcha_runner.py  # Quantum Matcha Tea (MPS/TTN, qiskit<2)
│   ├── myqlm_runner.py   # Eviden myQLM simulator
│   └── pennylane_runner.py # Xanadu PennyLane
├── experiments/          # Experiment orchestration (see "Experiments" below)
│   ├── experiment.py     # Experiment — runs algorithms x instances x runs, writes raw records
│   ├── config.py         # AlgorithmConfig, MetricsConfig
│   ├── sweep.py          # sweep() — AlgorithmConfigs from a cartesian product of axes
│   ├── sharding.py       # ShardContext + work-splitting strategies (SLURM arrays)
│   ├── computations.py   # Extra per-shard computations attached to an Experiment
│   ├── records.py        # Run-record schema + typed write/read/merge of run files
│   └── merge.py          # Folder-level merge of runs and computation outputs
├── io/                   # Generic file handling: naming, frame read/write, JSONL backup, shard merge
└── utils/                # Classical utilities
    ├── bits.py           # bitfield, complement
    ├── results.py        # counts processing
    └── stats.py          # moving average and other statistics helpers
```

---

## Core design principles

**True backend-agnosticism via IR.** Every circuit in the lib is expressed in a minimal universal gate set (`H`, `X`, `Y`, `Z`, `CX`, `CCX`, `RZ`, `RX`, `RY`, `P`, `CP`, `SWAP`, `CSWAP`) using the `QCircuit` class. `QCircuit` is a pure **Intermediate Representation (IR)**. It has absolutely no dependency on any external quantum framework. Translation to native frameworks (Qiskit, PennyLane, myQLM, etc.) happens strictly and automatically inside the `runners/`.

```python
qc = QCircuit(num_qubits=4)  # No backend specified here!
qc.h(0)
qc.cx(0, 1)
qc.rz(1.57, 2)
# Or with symbolic parameters, bound at execution time:
from quantum_or_lib.core.parameter import Parameter
qc.rz(Parameter("gamma_0") * 2.0, 3)
```

**Multi-controlled X is abstract.** `qc.mcx(controls, target)` stays one gate in the IR; each runner applies it with its own implementation (numpy: native flip, Aer/IBM/Matcha: Qiskit `MCXGate` and its transpiler synthesis, myQLM: `X.ctrl(n)`, PennyLane: `MultiControlledX`). Ancillas are never required: `qc.mcx(controls, target, ancillas=...)` only passes clean qubits as a hint a runner may use. `qc.inverse()` returns the inverse circuit, for compute / uncompute oracles.

**Problem repos own the modelling.** The lib does not include problem implementations. Each problem lives in its own repo and inherits from `QuantumOptimizationProblem` plus the algorithm mixins it supports.

**Strategy pattern throughout.** Algorithms accept callables — state preparation, ansatz, optimizer, cost function — so the problem repo controls all problem-specific logic without modifying the lib.

---

## Supported Algorithms

The library features distinct families of quantum algorithms tailored for Operations Research, supporting both oracle-based and variational workflows:

* **QMF (Quantum Minimum Finding):** Based on the Dürr-Hoyer framework. It uses a problem-defined dynamic quantum oracle combined with low-level arithmetic operators (adders, comparators) to iteratively find the absolute minimum of an unstructured or structured classical cost function with quadratic speedup.
* **QAOA (Quantum Approximate Optimization Algorithm):** A variational ansatz designed for combinatorial optimization problems. It alternates layers of a cost Hamiltonian (Pauli strings, e.g. obtained from a QUBO via `converters.ising`) and a mixer Hamiltonian to explore the solution space.
* **VQE (Variational Quantum Eigensolver):** A general-purpose variational algorithm that utilizes customizable, hardware-efficient or problem-inspired templates (such as the provided `ry_brickwork_ansatz`) to search for the ground state energy of problem Hamiltonians.
* **FVQE (Filtering Variational Quantum Eigensolver):** An advanced variant of VQE optimized for combinatorial optimization and highly constrained Operations Research problems, utilizing filtering operators to improve convergence performance.

---

## Installation

```bash
# From the repository (development, editable)
git clone https://gite.lirmm.fr/quantum/quantum-or-lib
pip install -e "./quantum-or-lib[qiskit]"

# Or as a dependency (e.g. in a problems repo's pyproject.toml)
pip install "quantum-or-lib @ git+https://gite.lirmm.fr/quantum/quantum-or-lib.git@dev"

# Optional extras, depending on the runners / solvers you need:
#   qiskit, pennylane, myqlm, ibm, matcha, ilp, scipy, bayesian, all-runners, all
pip install -e ".[qiskit,ilp,scipy]"

# Optional packages are imported lazily, at the point of use: the library always
# imports, and a feature whose extra is missing raises MissingDependencyError
# (an ImportError) naming the extra. New code should do the same:
#   pyo = require("pyomo.environ", "ilp", feature="MySolver")
# with `require` from quantum_or_lib.utils.optional.

# matcha needs qiskit<2 and conflicts with ibm (which needs qiskit>=2):
# use a separate environment for it. It is not part of all-runners.
pip install -e ".[matcha,qiskit]"
```

---

## Tests

```bash
uv run pytest                          # every runner whose extra is installed
uv run pytest --runners=numpy          # fast: whole library on the numpy runner
uv run --extra qiskit pytest -m runner --runners=aer,aer_mps,aer_shots
```

- `tests/unit`, `tests/integration`: the library itself (IR, primitives,
  arithmetic, optimizers, experiments, I/O), checked against an independent
  reference simulator in `tests/support/reference.py`.
- `tests/runners`, `tests/algorithms`: the same circuits and algorithms on every
  selected runner (`--runners=numpy,aer,aer_mps,aer_shots,myqlm,pennylane,ibm,matcha`).
  These tests carry the `runner` marker; an explicitly requested runner that is
  not installed is an error, not a skip. `ibm` uses a local fake device: no
  account or network.
- Known bugs are `xfail(strict=True)` with a `BUG ...` reason: fixing one makes
  its test fail until the marker is removed.

CI (`.github/workflows/ci.yml`) runs one job per backend, each in its own environment
built from `uv.lock`, so conflicting extras (matcha vs ibm) never meet. To
reproduce a job locally without touching `.venv`:

```bash
UV_PROJECT_ENVIRONMENT=.venv-matcha uv sync --locked --extra matcha --extra scipy
UV_PROJECT_ENVIRONMENT=.venv-matcha uv run --no-sync pytest -m runner --runners=matcha
```

---

## Building a problem

A problem repo inherits `QuantumOptimizationProblem` and the mixin(s) for the algorithm(s) it supports.

```python
from quantum_or_lib.core.circuit import QCircuit
from quantum_or_lib.core.mixins.qaoa import QAOAMixin
from quantum_or_lib.core.mixins.qmf import QMFMixin
from quantum_or_lib.core.problem import QuantumOptimizationProblem


class MyProblem(QuantumOptimizationProblem, QMFMixin, QAOAMixin):

    def __init__(self, data):
        super().__init__(name="MyProblem")
        self.data = data

    @property
    def num_qubits(self) -> int:
        # Total qubits including ancillas
        return ...

    @property
    def num_decision_qubits(self) -> int:
        # Only the solution variables — the Grover diffuser acts on these
        return ...

    @property
    def num_decision_variables(self) -> int:
        return ...

    def get_ancillas(self) -> list:
        # Optional (default []): clean qubits a runner may borrow to decompose MCX
        return ...

    def get_grover_oracle(self, threshold=None) -> QCircuit:       # QMFMixin
        qc = QCircuit(self.num_qubits, name="Oracle")
        # build the oracle with lib primitives and arithmetic
        return qc

    def get_cost_hamiltonian(self) -> list:                        # QAOAMixin
        # list of (coefficient, pauli_string)
        return [(1.0, "ZZI"), (-0.5, "IZI")]

    def decode(self, bitstring: str):
        return ...                       # bitstring -> problem solution

    def cost(self, solution) -> float:
        return ...                       # classical cost evaluation

    def is_feasible(self, bitstring: str, threshold) -> bool:
        return ...                       # classical feasibility check

    def solve_exactly(self) -> dict:
        return ...                       # brute force / exact reference

    def draw_solution(self, solution: str):
        ...
```

---

## Running an algorithm

```python
from quantum_or_lib.algorithms import QAOA, QMF, VQE
from quantum_or_lib.algorithms.optimizers.scipy_optimizer import ScipyOptimizer
from quantum_or_lib.ansatzes.ry_brickwork import ry_brickwork_ansatz
from quantum_or_lib.runners import AerRunner, NumpyFastRunner, PennyLaneRunner

problem = MyProblem(data=my_data)

# Swap runners without changing a single line of the problem
runner = NumpyFastRunner()
# runner = AerRunner(method="statevector")
# runner = PennyLaneRunner()

# QMF — quantum minimum finding
result = QMF(problem, runner, feasibility_fn=problem.is_feasible).run(
    initial_threshold=100, num_shots=1024
)

# QAOA
result = QAOA(problem, runner, optimizer=ScipyOptimizer(method="COBYLA")).run(
    p=3, num_shots=1024, max_eval=200
)

# VQE: sampled energy (default) or exact expectation value of get_hamiltonian()
result = VQE(problem, runner, estimation="exact").run(p=2, max_eval=200, num_shots=1024)
```

---

## Results

Every algorithm returns the same `OptimizationResult`:

```python
result.final_best_bitstring  # str   — best solution found
result.final_best_cost       # float — cost of the best solution
result.final_counts          # dict  — final measurement counts {bitstring: occurrences}
result.histories             # dict  — per-iteration lists: energy_history, best_cost_history,
                             #         counts_history, n_circuit_executions_history
result.final_params          # np.ndarray | None — final parameters (None for QMF)
result.extra                 # dict  — algorithm-specific data
```

---

## Experiments

`quantum_or_lib.experiments` runs several algorithms (or encodings) against the same problem instances and stores raw, per-run records with Polars. It is problem-agnostic: problem repos define the instances and algorithm configs. Classical solvers (Pyomo via `classical_solvers.pyomo_solver`) can provide ground-truth costs.

```python
from functools import partial
from quantum_or_lib.experiments import (
    Experiment, AlgorithmConfig, MetricsConfig, ShardContext, sharding, merge_experiment,
)
from quantum_or_lib.algorithms import FVQE

shard = ShardContext.from_env()            # SLURM_ARRAY_* vars + run tag, or 0/1 locally

experiment = Experiment(
    # problem_factory generates each instance once per seed -> fair comparison
    problem_factory=lambda seed: MyProblem.generate_instance(seed=seed),
    instance_params=[{"seed": i} for i in range(10)],
    algorithms=[
        # No names: each label is derived as "{class}-{tag values}" -> "FVQE-A", "FVQE-B"
        # (sweep() sets the tags for you from its axes).
        AlgorithmConfig(cls=FVQE, tags={"encoding": "A"}, problem_wrapper=lambda p: p.with_encoding("A"),
                        run_kwargs=dict(p=1, max_eval=100, num_shots=1024)),
        AlgorithmConfig(cls=FVQE, tags={"encoding": "B"}, problem_wrapper=lambda p: p.with_encoding("B"),
                        run_kwargs=dict(p=1, max_eval=100, num_shots=1024)),
    ],
    runner=runner,
    n_runs_per_instance=5,
    optimum="ilp",   # ground truth: "ilp", "exact" or None (default: nothing computed)
    metrics=MetricsConfig(energy_history=True, best_cost_history=True, optimal_cost=True),
    # Extra computations: any callable(ctx) run once per shard, result stored next to the runs
    computations={"my_analysis": partial(my_analysis, some_option=3)},
    output_dir="./results",
    experiment_name="my_experiment",        # readable prefix of the folder name
    name_params={"size": 8},                # what tells it apart from sibling experiments
    run_tag=shard.run_tag,                  # shared by every shard (and grid point) of a run
)
# -> ./results/<run_tag>/my_experiment_FVQE_size8/

# Single process: experiment.run(). Sharded (e.g. SLURM array task):
items = sharding.by_instance(experiment.all_work_items(), shard.shard_id, shard.n_shards)
df = experiment.run(work_items=items, shard_id=shard.shard_id, n_shards=shard.n_shards)

# Once every shard is done: merge runs + every tabular computation output
merge_experiment("./results/<run_tag>/my_experiment_FVQE_size8")
```

**Names are built from the experiment's parts, never written by hand:**

- *Algorithm labels* (the `algorithm` column): `{class}-{tag values}`, e.g. `FVQE-lehmer`, `IterativeFVQE-miller`. When several configs share a label, the kwargs that differ between them are appended (`FVQE-lehmer-num_shots=100` / `FVQE-lehmer-num_shots=500`). An explicit `name=` is kept as is. Each config (class, runner, tags, init/run kwargs) is stored in the manifest under its label.
- *Folder*: `{output_dir}/{run_tag}/{experiment_name}_{algorithm classes}_{key}{value}...` (`io.experiment_label`), e.g. `results/20261204-153012/tsp_ifvqe_FVQE+IterativeFVQE_size8/`. All experiments of one run sit side by side under `{output_dir}/{run_tag}/`; `sharding.new_run_tag()` makes a timestamp tag.

Everything of one experiment lives in that folder:

| File | Content |
| :--- | :--- |
| `{folder name}.yaml` | Reproducibility manifest (`manifest_path(exp_dir)`): lib version/commit, `algorithms` keyed by label (class, runner, kwargs: shots, max_eval...), runner, metrics, computations, `extra` (e.g. the resolved spec) |
| `runs-{i}_of_{n}.parquet` | Run records of shard i, one row per run with only per-run columns, keyed by (`algorithm`, `instance_id`, `run_index`), plus `problem_size` and `optimal_cost` for analysis; schema in `experiments/records.py` (`runs-merged.parquet` after merging) |
| `{name}-{i}_of_{n}.parquet` | Output of computation `name` when it returns a `pl.DataFrame` / `list[dict]` (mergeable) |
| `{name}-{i}_of_{n}.result.json` | Output of computation `name` when it returns any other value |
| `{name}-{i}_of_{n}.error.txt` | Traceback when computation `name` raised (the experiment keeps going) |

A computation receives a `ComputationContext` (`work_items`, `instances`, `exp_dir`, `run_tag`, `experiment_name`, `shard_id`, `n_shards`, `output_format`, `optimal_costs`, and `ctx.path(name, ext)` for its own files). Returning `None` writes nothing, which is useful when the callable writes its own files.

Reading results back:

```python
from quantum_or_lib.experiments import read_merged, read_runs

exp = "./results/<run_tag>/my_experiment_FVQE_size8"
runs = read_merged(exp)                                  # runs-merged.*
extra = read_merged(exp, "my_analysis")                  # a computation
shard = read_runs(f"{exp}/runs-1_of_4.parquet")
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
| `NumpyFastRunner()` | working | Bare-metal numpy tensor contractions. Hyper-fast for small circuits |
| `AerRunner()` | working | Qiskit Aer exact local simulator (fully supports V2 Primitives) |
| `PennyLaneRunner()` | working | Xanadu's Lightning framework. Creates QNodes on the fly |
| `MyQlmRunner()` | working | Atos/Eviden myQLM exact statevector simulator |
| `MatchaRunner()` | working | Quantum Matcha Tea MPS/TTN tensor network (`ansatz`, `max_bond_dimension`, `device`). Needs qiskit<2, so a separate environment from `ibm` |
| `IBMRunner(token=...)` | working | Submits to IBM Quantum hardware (Least busy backend by default) |

---

## Adding a new backend

Inherit from `BaseRunner` and implement its three abstract methods. They all work on a `CompiledCircuit`: the circuit is translated once and then re-executed with new parameter values, which is what variational algorithms need. `execute()` and `expectation_value()` are provided by the base class on top of them.

```python
from quantum_or_lib.runners._base import BaseRunner, CompiledCircuit


class CustomRunner(BaseRunner):
    def compile(self, circuit) -> CompiledCircuit:
        flat = self._prepare(circuit)          # flatten boxes, validate
        native = ...                           # translate the IR ONCE (symbols kept)
        return CompiledCircuit(native=native, param_map=...)

    def execute_compiled(self, compiled, params: dict, shots: int) -> dict[str, int]:
        # bind params ({"theta_0": 0.3, ...}) and sample -> {"010": 512, ...}
        ...

    def expectation_value_compiled(self, compiled, params: dict, hamiltonian: list) -> float:
        # <psi|H|psi>, hamiltonian = [(coeff, "ZZI"), ...]
        ...
```

Helpers available on `BaseRunner`: `_prepare`, `_check_qubit_limit`, `_check_concrete`, `_resolve_numeric_param`.

---

## LICENSE

This project is licensed under CeCILL-C. This license is fully compatible with GNU LGPL, but is adapted to French Law.
For more details, see the `LICENSE`.