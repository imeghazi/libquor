# Runners: executing one point or several

A runner executes the backend-agnostic `QCircuit` on one backend (numpy, Qiskit Aer, IBM hardware, MyQLM, PennyLane, Matcha). Algorithms only talk to runners through the contract below, so the same algorithm runs on any of them and gives the same results. Only the speed changes.

## The contract

| Method | Who implements it | Role |
|---|---|---|
| `compile(circuit)` | each runner | Flatten and translate the circuit into the backend's format, once per run. Symbolic parameters stay symbolic. |
| `execute_compiled(compiled, params, shots)` | `BaseRunner` (final) | Sample at **one point** (`params`: a dict) or at **several points** (`params`: a list of dicts). |
| `_execute(compiled, params, shots)` | each runner | Sample at one point and return a counts dict. |
| `_execute_points(compiled, params_list, shots)` | `BaseRunner`; overridable | Sample at several points. By default, `_execute` once per point. |
| `expectation_value_compiled(compiled, params, hamiltonian)` | each runner | ⟨ψ\|H\|ψ⟩ at one point. |

A new runner implements `compile`, `_execute` and `expectation_value_compiled`, and nothing more: `execute_compiled` with a list of points works for it as is, one point after the other.

## `execute_compiled`: one point or several

```python
counts      = runner.execute_compiled(compiled, {"t0": 0.3, "t1": 1.2}, shots)   # -> Counts
counts_list = runner.execute_compiled(compiled, [params_1, params_2], shots)     # -> list[Counts]
```

**The guarantee:**

> A list of points gives **exactly** what one call per point would give, in order: the same samples, each `Counts` with its keys in the same order.

Whether the points run one after the other or together is the runner's choice, made in `_execute_points`; the result does not depend on it. A list therefore does **not** mean a batched execution: by default it is a loop.

The conformance tests (`tests/runners/test_conformance.py`) check it on every backend:
- for each point, the distribution against the reference simulator;
- for the numpy runner, the exact identity with one call per point under the same `np.random` seed (with either sampler).

`execute_compiled` also checks `shots > 0` for every runner.

### `Counts`

Each runner produces its outcomes in its own form: Aer, IBM, MyQLM, PennyLane and Matcha give a `{bitstring: occurrences}` dict, while `NumpyFastRunner` samples bits. `Counts` keeps that **native form** and gives the other form on demand, built on first access and then cached. Both forms list the outcomes in the same order.

| View | Gives | Built from the other form when needed |
|---|---|---|
| `counts["0101"]`, `keys()`, `items()`, `len`, `==` | read-only `Mapping[str, int]` | strings from the bits |
| `counts.bits` | `(len(counts), n_bits)` `uint8`, `bits[u, j]` = character `j` of the u-th bitstring | bits from the strings |
| `counts.occ` | `(len(counts),)` `int64`, occurrences of each outcome | from the dict values |
| `counts.to_dict()` | a plain `dict` (for JSON) | |

The views are the same for every runner, so consumers read them without knowing the runner:
- **A runner** builds `Counts(dict)` or `Counts(bits=..., occ=...)` from what it has. Runners that only implement `_execute` return a dict, and the base wraps it.
- **FVQE** reads only `.bits` and `.occ`. With `NumpyFastRunner`, no string is ever built for the parameter-shift points.
- **A problem** can decode `.bits` directly, without parsing strings (see [Modeling a Problem](build_problem.md#costing-samples-costs-and-costs_from_bits)).
- **Results** (`OptimizationResult.final_counts`, `counts_history`) store plain dicts, converted when the result is built, so they serialize to JSON as before.

`Counts` is not a `dict` subclass: `isinstance(counts, dict)` is false, it is read-only, and `json.dumps` needs `counts.to_dict()`. `==` against a plain dict works.

### Running several points together: `NumpyFastRunner`

A runner that can run several points faster than one by one overrides `_execute_points`, keeping the guarantee. `NumpyFastRunner` does it for **product-state circuits** (no multi-qubit gates, such as FVQE's p = 1 RY ansatz). Both of its paths go through the same function, `_simulate_density`:

- one point: `_simulate_density(circuit, shots, [params])`;
- several points: `_simulate_density(circuit, shots, params_list)`.

`_simulate_density` keeps each qubit in its own state, with one value per point:
1. each single-qubit gate is applied to all the points at once;
2. it draws the bits, `u < p` for a uniform `u` (see [Sampling](#sampling-in-numpyfastrunner) below), so that B points sample what B single-point calls would;
3. it lists each point's distinct outcomes in numeric order of the bitstring, with a single `np.unique`.

One point and several points share one implementation, so the guarantee holds by construction. Entangling circuits go through the statevector, one point after the other.

A future override could, for instance, send all the parameter bindings of a list to Aer in a single job. The algorithms would not change.

### The sparse statevector of `NumpyFastRunner`

Entangling circuits run on a full statevector (at most 31 qubits) or on a **sparse statevector** that keeps only the basis states with a non-zero amplitude (`runners/_sparse.py`): a matrix of bit rows and their amplitudes. Permutation gates (`x`, `cx`, `ccx`, `mcx`, `swap`, `cswap`) move bits, diagonal gates (`z`, `rz`, `p`, `cp`) and `y` multiply amplitudes, and only `h`, `rx`, `ry` split rows, which are then merged (interference) and pruned below 1e-12. The cost per gate is O(rows), whatever the number of qubits.

It is made for Grover / QMF with reversible oracles: the state never holds more than 2^(decision qubits + 1) rows, however many ancillas the oracle uses. A CVRP-TW QMF run on 83 qubits takes under a second (Aer MPS: more than 15 minutes per Grover iteration). On a dense state (rotations on every qubit) it is slower than the full statevector.

| `NumpyFastRunner(sparse=...)` | entangling circuits run on |
|---|---|
| `None` (default) | the sparse state if the circuit has more than 31 qubits, or at least 16 qubits of which 8 or more never see `h`/`rx`/`ry`; else the full statevector |
| `True` | always the sparse state |
| `False` | always the full statevector (at most 31 qubits) |

Product-state circuits keep their own path. Counts are keyed the same way on every path, and the sparse rows are sampled in numeric order, so for the same seed both paths draw the **same outcomes**. In an experiment spec: `runner: {name: numpy, sparse: true}`.

### Sampling in `NumpyFastRunner`

The runner only uses numpy's own, well-tested random generators: nothing in its sampling has to be reviewed to trust a result.

| | Default | `NumpyFastRunner(legacy_sampling=True)` |
|---|---|---|
| Generator | `numpy.random.Generator` over `SFC64`, one per point | the global `np.random` (MT19937) |
| Seeding | each point's seed is drawn from `np.random` | `np.random` itself |
| Product state | `Generator.random((shots, q)) < p` per point | `np.random.random((B, shots, q)) < p` |
| Statevector | `Generator.choice(2**q, shots, p=...)` | `np.random.choice(2**q, shots, p=...)` |
| Use | every new run | reproducing runs made before the change, bit for bit |

`SFC64` is one of the bit generators shipped with numpy (it passes the TestU01 and PractRand batteries) and the fastest of them here; numpy's default `PCG64` is ~10% slower. In both modes:
- `np.random.seed(s)` makes a run reproducible;
- a list of points gives exactly what one call per point gives: the default draws the B seeds in order from `np.random`, and B seeds drawn at once are the B seeds of B single draws.

The two modes give different (statistically equivalent) samples. In an experiment spec: `runner: {name: numpy, legacy_sampling: true}`.

| Sampling, 187 points × 200 shots × 93 qubits (one m = 29 FVQE iteration) | time |
|---|---|
| legacy (`np.random.random` + compare) | 16–25 ms |
| default (SFC64 per point + compare) | 8.6 ms |

The end-to-end references of `quantum-or-problems` (`tests/test_e2e_regression.py`) are checked with both: `e2e_golden.json.gz` (legacy, unchanged since before the switch) and `e2e_golden_sfc64.json.gz` (default).

## The same pattern for algorithms: `evaluate`

`VariationalAlgorithm.evaluate` follows the same rule:

```python
result  = algo.evaluate(theta)            # one point  -> EvalResult
results = algo.evaluate([θ1, θ2, …])      # several    -> list[EvalResult], in order
```

- Each algorithm implements `_evaluate(thetas)` for a `(B, n_params)` array.
  - **FVQE and CVaR-VQE:** one `execute_compiled` with the list of points, then one `problem.costs_from_bits` on the `bits` of all the `Counts`, then each point's objective (`_result`; CVaR-VQE only redefines `_result`).
  - **QAOA and VQE:** they optimize on expectation values, not samples, and compute them one point after the other.
- **`_optimize`** counts one circuit execution per point, so `n_circuit_executions_history` is unchanged.
- **`ParameterShift`** builds its 2n shifted points in the order (+0, −0, +1, −1, …) and passes them to the evaluator in a single call.

FVQE's sums add the terms in the order of the keys (`np.cumsum` is sequential), so the values are the same floats as a loop over the counts.

### Before and after

One FVQE iteration with q parameters evaluates 2q + 1 points:

```text
before                                       after
──────                                       ─────
evaluate(θ)                                  evaluate(θ)                       1 execute_compiled
for i in range(q):                           ParameterShift → evaluate(2q pts)   1 execute_compiled
    evaluate(θ + π/2 eᵢ)  ┐ 2q calls to          │ (list of points)
    evaluate(θ − π/2 eᵢ)  ┘ execute_compiled     ▼
        │                                    list[Counts] (.bits, .occ)
        ▼                                        │
    counts → problem.costs(strings)              ▼
    (decode each string)                     problem.costs_from_bits(bits)
                                             (one vectorized decode)
```

The results are identical; with `NumpyFastRunner`:

| TSP, Miller encoding, 200 shots, per FVQE iteration | before | after | speed-up |
|---|---|---|---|
| m = 14 (31 qubits) | 0.192 s | 0.016 s | ×12.2 |
| m = 24 (70 qubits) | 0.802 s | 0.058 s | ×13.8 |
| m = 29 (93 qubits) | 1.38 s | 0.096 s | ×14.4 |
| m = 42 (151 qubits) | 3.70 s | 0.256 s | ×14.4 |

These timings include the problem side: in `quantum-or-problems`, `TSPProblem.costs_from_bits` decodes and sums the tour lengths with numba kernels (`fast` extra; Miller in these timings, every encoding except one-hot has one). With a runner that runs the points one by one, only the problem side speeds things up.
